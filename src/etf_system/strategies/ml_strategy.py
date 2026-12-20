"""Walk-forward ML strategy (LightGBM classifier/regressor, optional numpy MLP).

Every prediction for bar ``t`` comes from a model trained only on labels fully
realized before the fold's test window (purged + embargoed), using causal
features (technical, order-book, time-of-day, legacy vote, fundamentals
context, pair z-scores, market regime).  Models are retrained every
``retrain_every_bars`` bars; artifacts and metrics are persisted to
``reports/ml_models`` and the ``ml_models`` SQL table when a warehouse is
available through ``context["warehouse"]``.

Trading state machine per symbol:

* Classification: enter long when ``p >= entry_prob_threshold``; exit long
  when ``p <= exit_prob_threshold``.  With shorting enabled, enter short when
  ``p <= 1 - entry_prob_threshold`` and cover when ``p >= 1 - exit_prob_threshold``.
* Regression: model output is the expected net forward return; enter long when
  it exceeds ``entry_return_bps`` and exit when it falls to ``exit_return_bps``
  (mirrored for shorts when allowed).
* Entry also requires a known quoted spread within ``max_spread_bps`` and an
  open entry time window.  Positions exit after ``max_hold_bars`` or in the
  session flatten window.

Targets are sized ``max_position_shares``; the independent risk layer remains
the final authority on every order.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from ..ml.pipeline import resolve_ml_config, run_ml_walk_forward
from ._common import (
    allow_short_from_config,
    entry_window_ok,
    row_clock,
    session_flatten_now,
    sorted_work,
    spread_column,
    unsort,
)
from .base import Strategy


class MLStrategy(Strategy):
    name = "ml"
    horizon_bars = 15

    @classmethod
    def defaults(cls) -> dict[str, Any]:
        return {
            "horizon_bars": 15,
            "label_cost_buffer_bps": 1.0,
            "entry_prob_threshold": 0.58,
            "exit_prob_threshold": 0.45,
            "entry_return_bps": 0.0,
            "exit_return_bps": 0.0,
            "max_position_shares": 100.0,
            "max_hold_bars": 60,
            "max_spread_bps": 8.0,
            "open_skip_minutes": 15.0,
            "close_skip_minutes": 10.0,
            "flatten_at_session_end": True,
            "allow_short": None,
            "persist": True,
        }

    def generate(self, features: pd.DataFrame, *, context: Mapping[str, Any] | None = None) -> pd.DataFrame:
        p = self.params
        ctx = dict(context or {})
        cfg = self.cfg or {}
        # effective ML pipeline config (defaults < ml.yaml < explicit run params)
        eff_ml = resolve_ml_config(cfg, self.explicit_params)
        task = str(eff_ml.get("task", "classification")).lower()
        is_reg = task.startswith("reg")

        work, order = sorted_work(features)
        n = len(work)
        out = self._scaffold(features)
        horizon = int(p.get("horizon_bars", 15))
        out["horizon_bars"] = horizon

        allow_short = allow_short_from_config(cfg, p)
        max_qty = float(np.floor(max(float(p.get("max_position_shares", 100.0)), 0.0)))
        entry_prob = float(p.get("entry_prob_threshold", 0.58))
        exit_prob = float(p.get("exit_prob_threshold", 0.45))
        entry_ret = float(p.get("entry_return_bps", 0.0)) / 1e4
        exit_ret = float(p.get("exit_return_bps", 0.0)) / 1e4
        max_spread = float(p.get("max_spread_bps", 8.0))
        open_skip, close_skip = float(p.get("open_skip_minutes", 15.0)), float(p.get("close_skip_minutes", 10.0))
        max_hold = max(1, int(p.get("max_hold_bars", 60)))
        flatten_eod = bool(p.get("flatten_at_session_end", True))

        # ---- walk-forward OOS predictions (never uses future information) ---
        # Only explicitly supplied per-run parameters override ml.yaml; the
        # duplicated trading knobs under strategies.ml stay strategy fallbacks.
        run = run_ml_walk_forward(
            features, cfg if cfg else None, self.explicit_params,
            warehouse=ctx.get("warehouse"),
            persist=bool(p.get("persist", True)) and bool(ctx.get("persist_ml", True)),
            reports_dir=ctx.get("reports_dir"),
        )
        horizon = int(((run.params.get("ml") or {}).get("horizon_bars")) or horizon)
        out["horizon_bars"] = horizon
        self.models_ = run.models
        self.importance_ = run.importance
        self.permutation_importance_ = run.permutation_importance
        self.folds_ = run.folds
        self.feature_names_ = run.feature_names
        self.ml_report_path_ = run.report_path

        pred_key = run.predictions.set_index(["symbol", "ts_utc"])["pred"]
        fold_key = run.predictions.set_index(["symbol", "ts_utc"])["fold"]
        keys = pd.MultiIndex.from_arrays(
            [work["symbol"].to_numpy(), pd.to_datetime(work["ts_utc"], utc=True)]
        )
        pred_work = pred_key.reindex(keys).to_numpy(dtype=float)
        fold_work = fold_key.reindex(keys).fillna(-1).to_numpy(dtype=int)

        mins, slen = row_clock(work)
        spreads = spread_column(work)
        target_s = np.zeros(n, dtype=float)
        action_s = np.full(n, "HOLD", dtype=object)
        strength_s = np.zeros(n, dtype=float)
        reason_s = np.full(n, "", dtype=object)
        state_s = np.full(n, "inactive", dtype=object)
        prob_s = np.full(n, np.nan, dtype=float)

        entries = exits = 0
        for sym in pd.unique(work["symbol"].to_numpy()):
            pos = np.flatnonzero(work["symbol"].to_numpy() == sym)
            g_m, g_s, g_sp = mins[pos], slen[pos], spreads[pos]
            time_ok = entry_window_ok(g_m, g_s, open_skip, close_skip)
            eod_now = (session_flatten_now(g_m, g_s, close_skip) if flatten_eod
                       else np.zeros(len(pos), dtype=bool))
            cur = 0.0
            entry_dir = 0
            entry_i = -1
            for k, row in enumerate(pos):
                pv = pred_work[row]
                fold = int(fold_work[row])
                prob_s[row] = pv if not is_reg else np.nan
                if cur == 0.0:
                    entry_dir = 0
                    if max_qty < 1.0 or not np.isfinite(pv):
                        state_s[row] = "warmup_no_model" if fold < 0 else "no_signal"
                        continue
                    if is_reg:
                        # exclusive direction: long wins if thresholds overlap
                        raw_long = pv >= entry_ret
                        raw_short = (not raw_long) and pv <= -entry_ret
                    else:
                        raw_long = pv >= entry_prob
                        raw_short = (not raw_long) and pv <= 1.0 - entry_prob
                    if not (raw_long or raw_short):
                        state_s[row] = "no_signal"
                        continue
                    blockers: list[str] = []
                    sp = g_sp[k]
                    if not np.isfinite(sp):
                        blockers.append("no_quote")
                    elif sp > max_spread:
                        blockers.append(f"spread={sp:.1f}>{max_spread:g}bps")
                    if not time_ok[k]:
                        blockers.append("time_window")
                    if raw_short and not allow_short:
                        blockers.append("short_disabled")
                    if blockers:
                        state_s[row] = "blocked:" + ",".join(blockers)
                        reason_s[row] = f"blocked pred={pv:.4f} " + " ".join(blockers)
                        continue
                    d = 1 if raw_long else -1
                    cur = d * max_qty
                    entry_dir, entry_i = d, k
                    entries += 1
                    tag = "enter_long" if d > 0 else "enter_short"
                    target_s[row] = cur
                    action_s[row] = "BUY" if d > 0 else "SELL"
                    if is_reg:
                        strength_s[row] = float(np.clip(abs(pv) * 1e4 / 25.0, 0.0, 1.0))
                        score_txt = f"exp_ret={pv * 1e4:+.2f}bps"
                    else:
                        strength_s[row] = float(np.clip(abs(pv - 0.5) * 2.0, 0.0, 1.0))
                        score_txt = f"p={pv:.3f}"
                    reason_s[row] = f"{tag} {score_txt} qty={abs(cur):.0f} fold={fold}"
                    state_s[row] = tag
                else:
                    held = k - entry_i
                    exit_tag = None
                    if eod_now[k]:
                        exit_tag = "exit_session_close"
                    elif not np.isfinite(pv):
                        exit_tag = "exit_no_data"
                    elif is_reg:
                        if entry_dir > 0 and pv <= exit_ret:
                            exit_tag = "exit_signal"
                        elif entry_dir < 0 and pv >= -exit_ret:
                            exit_tag = "exit_signal"
                    else:
                        if entry_dir > 0 and pv <= exit_prob:
                            exit_tag = "exit_signal"
                        elif entry_dir < 0 and pv >= 1.0 - exit_prob:
                            exit_tag = "exit_signal"
                    if exit_tag is None and held >= max_hold:
                        exit_tag = "exit_max_hold"
                    if exit_tag is not None:
                        target_s[row] = 0.0
                        action_s[row] = "SELL" if entry_dir > 0 else "BUY"
                        strength_s[row] = 0.0
                        score_txt = (f"exp_ret={pv * 1e4:+.2f}bps" if is_reg else f"p={pv:.3f}") if np.isfinite(pv) else "pred=nan"
                        reason_s[row] = f"{exit_tag} {score_txt} held={held}"
                        state_s[row] = exit_tag
                        exits += 1
                        cur = 0.0
                        entry_dir, entry_i = 0, -1
                    else:
                        target_s[row] = cur
                        strength_s[row] = float(np.clip(abs(pv) * 1e4 / 25.0, 0.0, 1.0)) if is_reg else float(np.clip(abs(pv - 0.5) * 2.0, 0.0, 1.0))
                        state_s[row] = "hold"

        out["target_qty"] = unsort(target_s, order)
        out["action"] = unsort(action_s, order)
        out["strength"] = unsort(strength_s, order)
        out["reason"] = unsort(reason_s, order)
        out["_pred"] = unsort(pred_work, order)
        out["_prob"] = unsort(prob_s, order)
        out["_fold"] = unsort(fold_work, order)
        out["_state"] = unsort(state_s, order)
        self.last_diagnostics_ = {
            "task": task,
            "allow_short": allow_short,
            "entries": entries,
            "exits": exits,
            "n_models": len(run.models),
            "n_features": len(run.feature_names),
            "report_path": run.report_path,
            "top_features": list(run.importance.items())[:10],
        }
        return out


__all__ = ["MLStrategy"]
