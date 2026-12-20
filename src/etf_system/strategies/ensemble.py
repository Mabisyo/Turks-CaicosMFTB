"""Performance-weighted ensemble / capital allocator across strategy modules.

For each member strategy (default: legacy, mean_reversion, stat_arb,
stochastic_control, ml) the ensemble obtains causal per-bar signals and builds
a trailing performance stream from the member's mark-to-market target P&L
(``target[t-1] * (close[t] - close[t-1])`` normalised by starting cash).  At
every ``rebalance_bars`` (and at the first bar of a session after a flatten):

1. **Weights** – each member with at least ``min_oos_bars`` of history since
   its first signal gets a recency-weighted score over ``lookback_bars`` using
   exponential decay ``decay ** age``.  With ``use_sharpe`` the score is the
   annualised weighted Sharpe of the performance stream, otherwise the
   weighted mean bar return.  Scores are mapped to weights by a softmax with
   ``temperature``, non-eligible members get zero, weights are clipped to
   ``[min_weight, max_weight]`` and renormalised.  Before any member is
   eligible the ensemble falls back to equal weights across members.
2. **Combination** – each member's signed target notional is expressed as a
   fraction of account equity and averaged with the member weights.  The
   resulting direction/magnitude profile is scaled to the ``risk_budget_total``
   gross fraction (symbols capped at ``max_symbol_weight`` via water-filling)
   and converted to integer shares.
3. **Tolerance** – changes smaller than ``rebalance_tolerance_shares`` or
   ``min_order_notional`` are ignored (except closes to flat).  Positions are
   flattened in the session flatten window and targets are held between
   rebalances.

All decisions use only data up to and including the current bar.  The risk
layer independently checks every resulting order.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from ._common import (
    entry_window_ok,  # noqa: F401  (re-exported helper parity)
    row_clock,
    session_flatten_now,
    sorted_work,
    starting_cash,
    unsort,
)
from .base import Strategy
from .registry import build_strategy

DEFAULT_MEMBERS = ["legacy", "mean_reversion", "stat_arb", "stochastic_control", "ml"]


def softmax_weights(scores: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    s = np.asarray(scores, dtype=float)
    if s.size == 0:
        return s
    t = max(float(temperature), 1e-9)
    finite = np.isfinite(s)
    if not finite.any():
        return np.full(s.size, 1.0 / s.size)
    z = np.full(s.size, -np.inf)
    z[finite] = (s[finite] - np.max(s[finite])) / t
    w = np.zeros(s.size, dtype=float)
    w[finite] = np.exp(np.clip(z[finite], -745.0, 0.0))
    total = w.sum()
    return w / total if total > 0 else np.full(s.size, 1.0 / s.size)


def cap_weights(weights: np.ndarray, *, max_weight: float = 0.5, min_weight: float = 0.0) -> np.ndarray:
    """Clip weights to [min_weight, max_weight] (over positive entries) and renormalise."""
    w = np.asarray(weights, dtype=float).copy()
    total = w.sum()
    if total <= 0:
        return w
    w = w / total
    mx = max(float(max_weight), 0.0)
    mn = max(float(min_weight), 0.0)
    for _ in range(20):
        over = w > mx + 1e-12
        if not over.any():
            break
        excess = float((w[over] - mx).sum())
        w[over] = mx
        free = (~over) & (w > 0)
        if not free.any():
            break
        w[free] += excess * w[free] / w[free].sum()
    if mn > 0.0:
        pos = w > 0
        if pos.any() and mn * pos.sum() < 1.0:
            for _ in range(20):
                under = pos & (w < mn - 1e-12)
                if not under.any():
                    break
                deficit = float((mn - w[under]).sum())
                w[under] = mn
                over = pos & (~under) & (w > mn)
                if not over.any():
                    break
                pool = float(w[over].sum())
                if pool <= deficit:
                    break
                w[over] -= deficit * w[over] / pool
    total = w.sum()
    return w / total if total > 0 else w


def waterfill(profile: np.ndarray, total: float, cap: float) -> np.ndarray:
    """Allocate ``total`` across positive entries of ``profile`` proportional to it, each <= cap."""
    p = np.maximum(np.asarray(profile, dtype=float), 0.0).copy()
    alloc = np.zeros_like(p)
    remaining = max(float(total), 0.0)
    active = p > 0
    if not active.any() or remaining <= 0:
        return alloc
    cap = max(float(cap), 0.0)
    for _ in range(len(p) + 2):
        if remaining <= 1e-15 or not active.any():
            break
        shares = remaining * p[active] / p[active].sum()
        capped = shares > cap + 1e-15
        if not capped.any():
            alloc[active] += shares
            remaining = 0.0
            break
        idx = np.flatnonzero(active)
        cap_idx = idx[capped]
        alloc[cap_idx] = cap
        active[cap_idx] = False
        remaining -= cap * len(cap_idx)
    return alloc


class EnsembleStrategy(Strategy):
    name = "ensemble"
    horizon_bars = 1

    @classmethod
    def defaults(cls) -> dict[str, Any]:
        return {
            "members": None,             # None -> DEFAULT_MEMBERS (enabled in cfg) / strategy universe
            "member_params": None,       # optional {name: {override params}}
            "rebalance_bars": 390,
            "lookback_bars": 3900,
            "min_oos_bars": 500,
            "temperature": 1.0,
            "max_weight": 0.5,
            "min_weight": 0.0,
            "decay": 0.995,
            "risk_budget_total": 0.9,
            "max_symbol_weight": 0.35,
            "use_sharpe": True,
            "allow_negative_weight": False,
            "order_round_lots": 1.0,
            "min_order_notional": 0.0,
            "rebalance_tolerance_shares": 0.0,
            "rebalance_on_session_open": True,
            "flatten_at_session_end": True,
            "starting_cash": None,
            "horizon_bars": 1,
        }

    # ------------------------------------------------------------------ members
    def _member_names(self) -> list[str]:
        p = self.params
        cfg = self.cfg or {}
        if p.get("members") is not None:
            names = [str(m).strip().lower() for m in p["members"] if str(m).strip()]
            return [n for n in names if n != self.name]
        names: list[str] = []
        strat_cfg = cfg.get("strategies") or {}
        for m in DEFAULT_MEMBERS:
            node = strat_cfg.get(m)
            if isinstance(node, Mapping) and node.get("enabled") is False:
                continue
            names.append(m)
        return names

    # ---------------------------------------------------------------- generate
    def generate(self, features: pd.DataFrame, *, context: Mapping[str, Any] | None = None) -> pd.DataFrame:
        p = self.params
        work, order = sorted_work(features)
        n = len(work)
        out = self._scaffold(features)
        horizon = int(p.get("horizon_bars", 1))
        out["horizon_bars"] = horizon
        ctx = dict(context or {})

        sym_u = list(pd.unique(work["symbol"].to_numpy()))
        ts_u = pd.DatetimeIndex(sorted(pd.unique(pd.to_datetime(work["ts_utc"], utc=True))))
        T, S = len(ts_u), len(sym_u)
        ts_idx = ts_u.get_indexer(pd.DatetimeIndex(pd.to_datetime(work["ts_utc"], utc=True)))
        sym_idx = pd.Index(sym_u).get_indexer(work["symbol"].to_numpy())

        def pivot_vals(col: str) -> np.ndarray:
            mat = np.full((T, S), np.nan, dtype=float)
            if col in work.columns:
                vals = pd.to_numeric(work[col], errors="coerce").to_numpy(dtype=float)
                mat[ts_idx, sym_idx] = vals
            return mat

        px_close = pivot_vals("close")
        px_exec = pivot_vals("raw_close") if "raw_close" in work.columns else px_close.copy()
        px_exec = np.where(np.isfinite(px_exec) & (px_exec > 0), px_exec, px_close)
        for arr in (px_close, px_exec):
            bad = ~np.isfinite(arr) | (arr <= 0)
            if bad.any():
                # forward-fill within each symbol causally if a price is missing
                for s in range(S):
                    last = np.nan
                    for t in range(T):
                        if np.isfinite(arr[t, s]) and arr[t, s] > 0:
                            last = arr[t, s]
                        elif np.isfinite(last):
                            arr[t, s] = last
        dpx = np.zeros((T, S), dtype=float)
        if T > 1:
            diff = np.diff(px_close, axis=0)
            diff[~np.isfinite(diff)] = 0.0
            dpx[1:] = diff

        cash0 = starting_cash(self.cfg, p)
        members = self._member_names()
        member_params = dict(p.get("member_params") or {})
        target_mats: list[np.ndarray] = []
        member_ok: list[str] = []
        returns_frac: list[np.ndarray] = []
        active_names: list[str] = []
        first_active: list[int | None] = []
        member_errors: dict[str, str] = {}

        for name in members:
            try:
                overrides = member_params.get(name) or {}
                strat = build_strategy(name, self.cfg, params=dict(overrides) if overrides else None)
                sig = strat.generate(features, context=ctx)
            except Exception as exc:  # member failure is isolated and reported
                member_errors[name] = f"{type(exc).__name__}: {exc}"
                continue
            if "target_qty" not in sig.columns or len(sig) != len(features):
                member_errors[name] = "invalid signal frame"
                continue
            skey = pd.MultiIndex.from_arrays([
                sig["symbol"].astype(str).str.upper().to_numpy(),
                pd.to_datetime(sig["ts_utc"], utc=True),
            ])
            wkey = pd.MultiIndex.from_arrays([work["symbol"].to_numpy(), pd.to_datetime(work["ts_utc"], utc=True)])
            vals = pd.Series(pd.to_numeric(sig["target_qty"], errors="coerce").to_numpy(dtype=float), index=skey)
            vals = vals[~vals.index.duplicated(keep="last")]
            aligned = vals.reindex(wkey).fillna(0.0).to_numpy(dtype=float)
            mat = np.zeros((T, S), dtype=float)
            mat[ts_idx, sym_idx] = aligned
            # mark-to-market member performance stream (causal)
            pnl = np.zeros(T, dtype=float)
            if T > 1:
                pnl[1:] = np.nansum(mat[:-1] * dpx[1:], axis=1)
            r = pnl / max(cash0, 1e-9)
            r[~np.isfinite(r)] = 0.0
            nz = np.flatnonzero(np.any(np.abs(mat) > 0.5, axis=1))
            target_mats.append(mat)
            returns_frac.append(r)
            active_names.append(name)
            member_ok.append(name)
            first_active.append(int(nz[0]) if nz.size else None)

        K = len(active_names)
        rebalance_bars = max(1, int(p.get("rebalance_bars", 390)))
        lookback = max(2, int(p.get("lookback_bars", 3900)))
        min_oos = max(1, int(p.get("min_oos_bars", 500)))
        temperature = float(p.get("temperature", 1.0))
        max_w = float(p.get("max_weight", 0.5))
        min_w = float(p.get("min_weight", 0.0))
        decay = float(np.clip(p.get("decay", 0.995), 1e-6, 1.0))
        risk_budget = max(float(p.get("risk_budget_total", 0.9)), 0.0)
        max_sym_w = max(float(p.get("max_symbol_weight", 0.35)), 0.0)
        use_sharpe = bool(p.get("use_sharpe", True))
        allow_neg = bool(p.get("allow_negative_weight", False))
        lot = max(float(p.get("order_round_lots", 1.0)), 1e-9)
        tol_shares = float(p.get("rebalance_tolerance_shares", 0.0) or 0.0)
        min_notional = float(p.get("min_order_notional", 0.0) or 0.0)
        rebal_open = bool(p.get("rebalance_on_session_open", True))
        flatten_eod = bool(p.get("flatten_at_session_end", True))
        ann = np.sqrt(252.0 * 390.0)

        # timeline session clock
        tl = work[["ts_utc", "session_date"]].drop_duplicates("ts_utc", keep="first")
        tl = tl.copy()
        tl["ts_utc"] = pd.to_datetime(tl["ts_utc"], utc=True)
        tl = tl.set_index("ts_utc").reindex(ts_u).reset_index()
        for col in ("minutes_since_open", "time_of_day"):
            if col in work.columns:
                firsts = work.drop_duplicates("ts_utc", keep="first").set_index("ts_utc")[col]
                tl[col] = pd.to_numeric(firsts.reindex(ts_u).to_numpy(), errors="coerce")
        mins_t, slen_t = row_clock(tl)
        # session flatten uses the same default 10-minute window as other strategies
        eod_now = (session_flatten_now(mins_t, slen_t, 10.0) if flatten_eod
                   else np.zeros(T, dtype=bool))

        # row lookup back into sorted positions
        row_pos = np.full((T, S), -1, dtype=int)
        row_pos[ts_idx, sym_idx] = np.arange(n, dtype=int)

        # ---------------- outputs in sorted order ------------------------------
        target_s = np.zeros(n, dtype=float)
        action_s = np.full(n, "HOLD", dtype=object)
        strength_s = np.zeros(n, dtype=float)
        reason_s = np.full(n, "", dtype=object)
        equity_diag = np.full(n, np.nan, dtype=float)
        gross_diag = np.zeros(n, dtype=float)
        rebal_diag = np.zeros(n, dtype=np.int8)
        weight_diag = {name: np.zeros(n, dtype=float) for name in active_names}
        weight_n = {name: np.full(n, np.nan, dtype=float) for name in active_names}

        cur_targets = np.zeros(S, dtype=float)
        weights = np.full(K, 1.0 / K) if K else np.zeros(0)
        equity = cash0
        equity_curve = np.full(T, cash0, dtype=float)
        last_rebal = -10**9
        flat_prev = False
        weight_history: list[dict[str, Any]] = []
        rebalances = flatten_events = 0

        def compute_weights(t: int) -> np.ndarray:
            if K == 0:
                return np.zeros(0)
            scores = np.full(K, np.nan, dtype=float)
            eligible = np.zeros(K, dtype=bool)
            lo = max(0, t - lookback + 1)
            idx = np.arange(lo, t + 1)
            age = (t - idx).astype(float)
            w_decay = decay ** age
            w_sum = float(w_decay.sum())
            for k in range(K):
                fa = first_active[k]
                if fa is None or t - fa + 1 < min_oos:
                    continue
                r = returns_frac[k][idx]
                if len(r) < 2 or w_sum <= 0:
                    continue
                mean = float(np.sum(w_decay * r) / w_sum)
                var = float(np.sum(w_decay * (r - mean) ** 2) / w_sum)
                std = float(np.sqrt(max(var, 0.0)))
                if use_sharpe:
                    score = (mean / std * ann) if std > 1e-15 else 0.0
                else:
                    score = mean
                scores[k] = score
                eligible[k] = True
            if not eligible.any():
                # warmup fallback: equal weights across every member
                return np.full(K, 1.0 / K)
            s = np.where(eligible, np.where(np.isfinite(scores), scores, 0.0), np.nan)
            raw = softmax_weights(np.where(eligible, s, np.nan), temperature)
            if not allow_neg:
                raw = np.where(eligible, raw, 0.0)
            else:
                raw = np.where(eligible, raw, 0.0)
            w = np.where(eligible, raw, 0.0)
            if w.sum() <= 0:
                w = np.where(eligible, 1.0 / eligible.sum(), 0.0)
            # clip and renormalise only among eligible entries
            w_sub = cap_weights(w[eligible], max_weight=max_w, min_weight=min_w)
            w = np.zeros(K, dtype=float)
            w[eligible] = w_sub
            return w

        def allocate(t: int, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            """Return (signed share targets, raw fractional profile per symbol)."""
            raw_frac = np.zeros(S, dtype=float)
            px = px_exec[t]
            if K == 0 or w.sum() <= 0:
                return np.zeros(S, dtype=float), raw_frac
            for k in range(K):
                if w[k] == 0.0:
                    continue
                notional = target_mats[k][t] * px
                with np.errstate(divide="ignore", invalid="ignore"):
                    frac = np.where(np.isfinite(notional) & np.isfinite(px) & (px > 0),
                                    notional / max(cash0, 1e-9), 0.0)
                raw_frac += w[k] * frac
            gross_raw = float(np.sum(np.abs(raw_frac)))
            if gross_raw <= 1e-12:
                return np.zeros(S, dtype=float), raw_frac
            alloc = waterfill(np.abs(raw_frac) / gross_raw, risk_budget, max_sym_w)
            signed_dollars = np.sign(raw_frac) * alloc * max(equity, 0.0)
            with np.errstate(divide="ignore", invalid="ignore"):
                shares = np.where(np.isfinite(px) & (px > 0), signed_dollars / px, 0.0)
            shares = np.trunc(shares / lot) * lot
            shares[~np.isfinite(shares)] = 0.0
            # tolerance: ignore small increases/changes, always apply closes/flattens
            new_t = shares.copy()
            for s in range(S):
                prev = cur_targets[s]
                cand = new_t[s]
                if abs(cand - prev) < 1e-12:
                    continue
                if cand == 0.0:
                    continue  # always allow closes
                price = px[s]
                if tol_shares > 0 and abs(cand - prev) < tol_shares:
                    new_t[s] = prev
                    continue
                if min_notional > 0 and abs(cand - prev) * price < min_notional:
                    new_t[s] = prev
            return new_t, raw_frac

        for t in range(T):
            if t > 0:
                equity += float(np.nansum(cur_targets * dpx[t]))
            equity_curve[t] = equity
            rebal_now = False
            do_flatten = bool(eod_now[t])
            reason_txt = ""
            action_strength = 0.0
            if do_flatten:
                new_targets = np.zeros(S, dtype=float)
                if np.any(np.abs(cur_targets) > 1e-12):
                    flatten_events += 1
                    reason_txt = "flatten_session_close"
                do_rebal = False
                flat_prev = True
            else:
                due = (t == 0) or (t - last_rebal >= rebalance_bars) or (
                    rebal_open and flat_prev and t > 0 and not (t - last_rebal < 1)
                )
                if due:
                    weights = compute_weights(t)
                    new_targets, raw_frac = allocate(t, weights)
                    last_rebal = t
                    rebal_now = True
                    flat_prev = False
                    rebalances += 1
                    wstr = " ".join(f"{nm}={wv:.3f}" for nm, wv in zip(active_names, weights) if wv > 0)
                    eff = float(np.sum(np.abs(new_targets * px_exec[t]))) / max(equity, 1e-9)
                    reason_txt = f"rebalance w=[{wstr}] gross_target={risk_budget:.2f} eq={equity:.0f} eff={eff:.2f}"
                    weight_history.append({
                        "t": t, "ts_utc": str(ts_u[t]), "weights": {nm: float(wv) for nm, wv in zip(active_names, weights)},
                        "equity": float(equity),
                    })
                    action_strength = 1.0
                else:
                    new_targets = cur_targets.copy()
            # apply targets and record action per symbol
            gfrac_t = float(np.sum(np.abs(new_targets * px_exec[t]))) / max(equity, 1e-9)
            for s in range(S):
                r = row_pos[t, s]
                if r < 0:
                    continue
                prev = cur_targets[s]
                cand = new_targets[s]
                target_s[r] = cand
                if abs(cand - prev) > 1e-9:
                    action_s[r] = "BUY" if cand > prev else "SELL"
                    if do_flatten:
                        strength_s[r] = 0.0
                        reason_s[r] = reason_txt or "flatten_session_close"
                    else:
                        strength_s[r] = action_strength
                        reason_s[r] = reason_txt
                equity_diag[r] = equity
                gross_diag[r] = gfrac_t
                rebal_diag[r] = 1 if rebal_now else 0
                for k, nm in enumerate(active_names):
                    weight_diag[nm][r] = weights[k] if K else 0.0
                    weight_n[nm][r] = weights[k] if K else 0.0
            cur_targets = new_targets

        out["target_qty"] = unsort(target_s, order)
        out["action"] = unsort(action_s, order)
        out["strength"] = unsort(strength_s, order)
        out["reason"] = unsort(reason_s, order)
        out["_equity"] = unsort(equity_diag, order)
        out["_gross_frac"] = unsort(gross_diag, order)
        out["_rebalanced"] = unsort(rebal_diag, order)
        for nm in active_names:
            key = f"_w_{nm}"
            # avoid clobbering scaffold columns on collision (none expected)
            out[key] = unsort(weight_diag[nm], order)
        self.weights_ = {nm: float(wv) for nm, wv in zip(active_names, weights)}
        self.weight_history_ = weight_history
        self.member_errors_ = member_errors
        summary = {}
        for k, nm in enumerate(active_names):
            r = returns_frac[k]
            summary[nm] = {
                "first_active_bar": first_active[k],
                "total_proxy_pnl": float(np.sum(r) * cash0),
                "bars_active": int(np.count_nonzero(np.abs(target_mats[k]) > 0.5)),
            }
        self.member_summary_ = summary
        self.last_diagnostics_ = {
            "members": active_names,
            "member_errors": member_errors,
            "weights": self.weights_,
            "rebalances": rebalances,
            "flatten_events": flatten_events,
            "n_target_mats": len(target_mats),
            "final_equity_proxy": float(equity_curve[-1]) if T else cash0,
        }
        return out

    def report(self) -> dict[str, Any]:
        return {
            "strategy": self.name,
            "weights": dict(getattr(self, "weights_", {})),
            "members": dict(getattr(self, "member_summary_", {})),
            "rebalances": len(getattr(self, "weight_history_", [])),
            "member_errors": dict(getattr(self, "member_errors_", {})),
        }


__all__ = ["EnsembleStrategy", "softmax_weights", "cap_weights", "waterfill"]
