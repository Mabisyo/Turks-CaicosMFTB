"""Intraday statistical arbitrage on cointegrated ETF pairs.

Each pair ``(y, x)`` from ``universe.pairs`` is modelled as a rolling hedge:

* ``hedge: ols_rolling`` -> C++ ``rolling_ols_slope`` over ``lookback_bars``
  plus the matching rolling-mean intercept; spread ``= y - alpha - beta*x``.
* ``hedge: kalman`` -> C++ ``kalman_hedge_ratio`` (online state-space filter).

The spread z-score uses C++ ``rolling_zscore`` over ``zscore_window`` bars. At
session starts (and every ``gate_eval_interval_bars`` bars) the trailing
``lookback_bars`` window is tested with the C++ Engle-Granger proxy
(``cointegration_test``: ADF statistic on the residual + AR(1) half-life). A
pair may only open when

* the ADF statistic is below the pair's critical value proxy and the half-life
  lies in ``[min_half_life_bars, max_half_life_bars]``;
* ``|z| >= entry_z`` (and ``>= min_abs_z``) and the close inside the entry /
  close-skip windows;
* both legs have a known quote no wider than ``max_spread_bps``;
* the expected convergence move ``( |z| - exit_z ) * sigma_spread`` on the
  y-leg notional exceeds the modelled round-trip cost (commission, spread on
  both legs, slippage) by ``min_cost_edge_mult``;
* fewer than ``max_pairs_open`` pairs are already open.

Open pairs exit on convergence (``|z| <= exit_z``), stop (``|z| >= stop_z``),
max holding time, cointegration-gate failure, missing data or the session
flatten window.

Leg sizing: ``capital_per_pair`` is split across the y leg and ``|beta|`` x
leg shares; target quantities are emitted for both symbols. Targets produced
by several pairs sharing a symbol are netted. The strategy only emits desired
targets – the independent risk layer remains the authority on short-sale,
borrow, exposure and buying-power checks.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from .. import core_bridge as cb
from ._common import (
    base_slippage_bps,
    commission_per_share,
    entry_window_ok,
    floor_to_lot,
    row_clock,
    session_flatten_now,
    sorted_work,
    unsort,
)
from .base import Strategy


def pair_cost_bps(
    price_y: np.ndarray, price_x: np.ndarray, beta: np.ndarray, spread_y_bps: np.ndarray, spread_x_bps: np.ndarray,
    cfg: Mapping[str, Any] | None,
) -> np.ndarray:
    """Round-trip cost of one y unit hedged with ``beta`` x units, in bps of the y leg.

    Components (each side of the round trip counted on both legs):
    commission per share, half the quoted spread, and fixed slippage in bps.
    Impact is excluded here (order sizes are small versus ADV and the
    execution cost model charges it explicitly at fill time).
    """
    comm = commission_per_share(cfg)
    slip = base_slippage_bps(cfg)
    py = np.asarray(price_y, dtype=float)
    px = np.asarray(price_x, dtype=float)
    b = np.asarray(beta, dtype=float)
    spy = np.asarray(spread_y_bps, dtype=float)
    spx = np.asarray(spread_x_bps, dtype=float)
    absb = np.abs(b)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = absb * px / py
        commission_bps = 2.0 * comm * (1.0 + absb) / py * 1e4
        slippage_bps = 2.0 * slip * (1.0 + ratio)
        spread_bps = spy + ratio * spx        # 2 * half-spread on each leg
        out = commission_bps + slippage_bps + spread_bps
    bad = (~np.isfinite(py)) | (py <= 0.0) | (~np.isfinite(px)) | (px <= 0.0) | (~np.isfinite(spy)) | (~np.isfinite(spx))
    out = np.where(bad, np.nan, out)
    return out


class StatArbStrategy(Strategy):
    name = "stat_arb"
    horizon_bars = 120

    @classmethod
    def defaults(cls) -> dict[str, Any]:
        return {
            "hedge": "ols_rolling",
            "zscore_window": 60,
            "exit_z": 0.5,
            "max_hold_bars": 120,
            "max_spread_bps": 12.0,
            "open_skip_minutes": 15.0,
            "close_skip_minutes": 10.0,
            "capital_per_pair": 25_000.0,
            "max_pairs_open": 3,
            "min_cost_edge_mult": 2.0,
            "gate_eval_interval_bars": 30,
            "min_abs_beta": 0.05,
            "max_leg_shares": 1000.0,
            "min_gate_bars": 60,
            "flatten_at_session_end": True,
            "kalman_delta": 1e-4,
            "kalman_ve": 1e-3,
            "kalman_initial_beta": 1.0,
            "horizon_bars": 120,
            "pairs": None,                 # None -> universe.pairs from config
        }

    # ------------------------------------------------------------------ helpers
    def _pairs(self) -> list[dict[str, Any]]:
        pairs = self.params.get("pairs")
        if pairs is None:
            pairs = ((self.cfg.get("universe") or {}).get("pairs") or [])
        return [dict(p) for p in pairs if isinstance(p, Mapping) and p.get("y") and p.get("x")]

    @staticmethod
    def _scatter(vals: np.ndarray, ti: np.ndarray, total: int, *, dtype=float, fill=np.nan) -> np.ndarray:
        out = np.full(total, fill, dtype=dtype)
        if len(ti):
            out[ti] = vals.astype(dtype, copy=False)
        return out

    def generate(self, features: pd.DataFrame, *, context: Mapping[str, Any] | None = None) -> pd.DataFrame:
        p = self.params
        work, order = sorted_work(features)
        n = len(work)
        out = self._scaffold(features)
        out["horizon_bars"] = int(p.get("horizon_bars", p["max_hold_bars"]))

        pairs = self._pairs()
        sym_arr = work["symbol"].to_numpy()
        ts_arr = pd.DatetimeIndex(work["ts_utc"])
        symbols_present = set(pd.unique(sym_arr))
        ts_list = pd.DatetimeIndex(sorted(pd.unique(ts_arr)))
        T = len(ts_list)

        # global session clock per timeline timestamp
        first_rows = work.drop_duplicates("ts_utc", keep="first")
        first_rows = first_rows.set_index("ts_utc").reindex(ts_list)
        mins_t, slen_t = row_clock(first_rows.reset_index())
        # row lookup
        row_of: dict[tuple[str, pd.Timestamp], int] = {}
        sym_rows: dict[str, pd.Series] = {}
        for sym in symbols_present:
            pos = np.flatnonzero(sym_arr == sym)
            idx_ts = ts_arr[pos]
            row_of.update({(sym, t): int(r) for t, r in zip(idx_ts, pos)})
            sym_rows[sym] = pd.Series(pos, index=idx_ts)
        session_t = pd.DatetimeIndex(ts_list).tz_convert("America/New_York").date if T else []
        session_t = list(session_t)

        by_symbol: dict[str, pd.DataFrame] = {}
        for sym in symbols_present:
            g = work[sym_arr == sym].set_index("ts_utc").sort_index()
            by_symbol[sym] = g

        summary: list[dict[str, Any]] = []
        pair_data: dict[str, dict[str, Any]] = {}
        used_ids: set[str] = set()

        # ---------------------------------------------------------- pass A: pairs
        for pair_cfg in pairs:
            y = str(pair_cfg["y"]).upper()
            x = str(pair_cfg["x"]).upper()
            pid = str(pair_cfg.get("id") or f"{y}_{x}")
            while pid in used_ids:
                pid += "_"
            used_ids.add(pid)
            info: dict[str, Any] = {"id": pid, "y": y, "x": x, "status": "ok", "entries": 0, "exits": 0,
                                    "gate_evals": 0, "gate_pass": 0, "half_life_last": None, "adf_last": None}
            summary.append(info)
            if y not in by_symbol or x not in by_symbol:
                info["status"] = "skipped_missing_symbol"
                continue
            fy, fx = by_symbol[y], by_symbol[x]
            common = fy.index.intersection(fx.index).sort_values()
            lb = int(pair_cfg.get("lookback_bars", 120))
            zw = int(p.get("zscore_window", 60))
            if len(common) < max(lb, zw, int(p.get("min_gate_bars", 60))) + 2:
                info["status"] = "skipped_insufficient_bars"
                continue

            y_px = pd.to_numeric(fy.loc[common, "close"], errors="coerce").to_numpy(dtype=float)
            x_px = pd.to_numeric(fx.loc[common, "close"], errors="coerce").to_numpy(dtype=float)
            spy = (pd.to_numeric(fy.loc[common, "spread_bps"], errors="coerce").to_numpy(dtype=float)
                   if "spread_bps" in fy.columns else np.full(len(common), np.nan))
            spx = (pd.to_numeric(fx.loc[common, "spread_bps"], errors="coerce").to_numpy(dtype=float)
                   if "spread_bps" in fx.columns else np.full(len(common), np.nan))
            m = len(common)

            # --- hedge ratio, spread, z-score (all causal C++ routines) ------
            hedge = str(pair_cfg.get("hedge", p.get("hedge", "ols_rolling"))).lower()
            if hedge == "kalman":
                kf = cb.kalman_hedge_ratio(
                    y_px.tolist(), x_px.tolist(), float(pair_cfg.get("kalman_delta", p["kalman_delta"])),
                    float(pair_cfg.get("kalman_ve", p["kalman_ve"])),
                    float(pair_cfg.get("kalman_initial_beta", p["kalman_initial_beta"])),
                )
                beta = np.asarray(kf["beta"], dtype=float)
                spread = np.asarray(kf["spread"], dtype=float)
            elif hedge == "ols_rolling":
                beta = cb.rolling_ols_slope(y_px, x_px, lb)
                my = cb.rolling_mean(y_px, lb)
                mx = cb.rolling_mean(x_px, lb)
                alpha = my - beta * mx
                spread = y_px - alpha - beta * x_px
            else:
                info["status"] = f"skipped_unknown_hedge:{hedge}"
                continue
            z = cb.rolling_zscore(spread, max(2, zw), 0)
            sigma = cb.rolling_std(spread, max(2, zw), 0)

            # --- cointegration / half-life gate ------------------------------
            proxy = float(pair_cfg.get("cointegration_pvalue_proxy", -3.34))
            min_hl = float(pair_cfg.get("min_half_life_bars", 2))
            max_hl = float(pair_cfg.get("max_half_life_bars", 120))
            gate_iv = int(pair_cfg.get("gate_eval_interval_bars", p["gate_eval_interval_bars"]))
            sd_pair = pd.Series(common).dt.tz_convert("America/New_York").dt.date.to_numpy()
            new_session = np.ones(m, dtype=bool)
            new_session[1:] = sd_pair[1:] != sd_pair[:-1]
            gate = np.zeros(m, dtype=bool)
            hl_arr = np.full(m, np.nan)
            adf_arr = np.full(m, np.nan)
            cur_gate, cur_hl, cur_adf = False, np.nan, np.nan
            last_eval = -10**9
            for i in range(m):
                due = (i >= lb - 1) and (
                    i == lb - 1 or new_session[i] or (gate_iv > 0 and i - last_eval >= gate_iv)
                )
                if due:
                    win = slice(i - lb + 1, i + 1)
                    co = cb.cointegration_test(y_px[win].tolist(), x_px[win].tolist())
                    cur_adf = float(co.adf_stat)
                    cur_hl = float(co.half_life)
                    cur_gate = bool(
                        np.isfinite(cur_adf) and cur_adf <= proxy
                        and np.isfinite(cur_hl) and min_hl <= cur_hl <= max_hl
                    )
                    last_eval = i
                    info["gate_evals"] += 1
                    if cur_gate:
                        info["gate_pass"] += 1
                    info["adf_last"] = cur_adf
                    info["half_life_last"] = cur_hl
                gate[i] = cur_gate
                hl_arr[i] = cur_hl
                adf_arr[i] = cur_adf

            # --- cost / edge --------------------------------------------------
            entry_z = float(pair_cfg.get("entry_z", 2.0))
            exit_z = float(pair_cfg.get("exit_z", p["exit_z"]))
            stop_z = float(pair_cfg.get("stop_z", 4.0))
            min_abs_z = float(pair_cfg.get("min_abs_z", 0.0))
            max_spread = float(p["max_spread_bps"])
            cost_bps = pair_cost_bps(y_px, x_px, beta, spy, spx, self.cfg)
            with np.errstate(invalid="ignore"):
                expected_bps = np.maximum(np.abs(z) - exit_z, 0.0) * sigma / y_px * 1e4
            mult = float(p["min_cost_edge_mult"])
            edge_ok = np.isfinite(expected_bps) & np.isfinite(cost_bps) & (expected_bps >= mult * cost_bps)
            min_abs_beta = float(p["min_abs_beta"])
            with np.errstate(invalid="ignore"):
                base_ok = (np.isfinite(z) & np.isfinite(beta) & (np.abs(beta) >= min_abs_beta)
                           & gate & (y_px > 0.0) & (x_px > 0.0)
                           & np.isfinite(spy) & np.isfinite(spx) & (spy <= max_spread) & (spx <= max_spread)
                           & edge_ok)
            mag_ok = np.abs(z) >= max(entry_z, min_abs_z)
            entry_dir = np.where(base_ok & mag_ok & (z <= -entry_z), 1,
                                 np.where(base_ok & mag_ok & (z >= entry_z), -1, 0)).astype(np.int8)

            ti = ts_list.get_indexer(pd.DatetimeIndex(common))
            z_t = self._scatter(z, ti, T)
            beta_t = self._scatter(beta, ti, T)
            py_t = self._scatter(y_px, ti, T)
            px_t = self._scatter(x_px, ti, T)
            gate_t = self._scatter(gate, ti, T, dtype=bool, fill=False)
            sigma_t = self._scatter(sigma, ti, T)
            entry_t = self._scatter(entry_dir, ti, T, dtype=np.int8, fill=0)
            open_t = np.zeros(T, dtype=np.int8)
            pair_data[pid] = {
                "info": info, "cfg": pair_cfg, "y": y, "x": x, "z": z_t, "beta": beta_t, "py": py_t, "px": px_t,
                "gate": gate_t, "sigma": sigma_t, "entry_dir": entry_t, "open": open_t,
                "edge_bps": self._scatter(expected_bps, ti, T), "cost_bps": self._scatter(cost_bps, ti, T),
                "entry_z": entry_z, "exit_z": exit_z, "stop_z": stop_z, "max_hold": int(p["max_hold_bars"]),
                "ti": ti, "common": common,
            }

        # --------------------------------------------------- pass B: portfolio loop
        target_s = np.zeros(n, dtype=float)
        action_s = np.full(n, "HOLD", dtype=object)
        strength_s = np.zeros(n, dtype=float)
        reason_s = np.full(n, "", dtype=object)
        states: dict[str, dict[str, Any]] = {
            pid: {"open": False, "dir": 0, "entry_t": -1, "y_leg": 0.0, "x_leg": 0.0, "session": None}
            for pid in pair_data
        }
        sym_prev: dict[str, float] = {}
        open_skip, close_skip = float(p["open_skip_minutes"]), float(p["close_skip_minutes"])
        window_ok = entry_window_ok(mins_t, slen_t, open_skip, close_skip)
        eod_now = session_flatten_now(mins_t, slen_t, close_skip) if p.get("flatten_at_session_end", True) else np.zeros(T, bool)
        max_pairs = max(1, int(p["max_pairs_open"]))
        capital = float(p["capital_per_pair"])
        max_leg = float(p["max_leg_shares"])

        for t in range(T):
            ts = ts_list[t]
            exited_now: set[str] = set()
            events: dict[str, list[str]] = {}
            strength_ev: dict[str, float] = {}

            # 1) exits for open pairs
            for pid, d in pair_data.items():
                st = states[pid]
                if not st["open"]:
                    continue
                zj = d["z"][t]
                held = t - st["entry_t"]
                exit_tag = None
                if not np.isfinite(zj):
                    exit_tag = "exit_no_data"
                elif not d["gate"][t]:
                    exit_tag = "exit_gate_off"
                elif abs(zj) >= d["stop_z"]:
                    exit_tag = "exit_stop"
                elif abs(zj) <= d["exit_z"]:
                    exit_tag = "exit_converged"
                elif held >= d["max_hold"]:
                    exit_tag = "exit_max_hold"
                elif eod_now[t] or (st["session"] is not None and session_t[t] != st["session"]):
                    exit_tag = "exit_session_close"
                if exit_tag is not None:
                    msg = f"{pid}: {exit_tag} z={zj:+.2f} held={held}"
                    events.setdefault(d["y"], []).append(msg)
                    events.setdefault(d["x"], []).append(msg)
                    if np.isfinite(zj):
                        strength_ev[d["y"]] = max(strength_ev.get(d["y"], 0.0), float(np.clip(abs(zj) / max(d["stop_z"], 1e-9), 0.0, 1.0)))
                        strength_ev[d["x"]] = max(strength_ev.get(d["x"], 0.0), float(np.clip(abs(zj) / max(d["stop_z"], 1e-9), 0.0, 1.0)))
                    st.update(open=False, dir=0, entry_t=-1, y_leg=0.0, x_leg=0.0, session=None)
                    d["info"]["exits"] += 1
                    exited_now.add(pid)

            # 2) entries for flat pairs while capacity remains
            open_count = sum(1 for st in states.values() if st["open"])
            if window_ok[t] and open_count < max_pairs:
                for pid, d in pair_data.items():
                    st = states[pid]
                    if st["open"] or pid in exited_now:
                        continue
                    if open_count >= max_pairs:
                        break
                    d_dir = int(d["entry_dir"][t])
                    if d_dir == 0:
                        continue
                    beta = float(d["beta"][t])
                    py = float(d["py"][t])
                    px = float(d["px"][t])
                    denom = py + abs(beta) * px
                    if not (np.isfinite(denom) and denom > 0.0):
                        continue
                    qty_y = floor_to_lot(capital / denom, 1.0)
                    qty_y = min(qty_y, max_leg)
                    if abs(beta) > 0.0:
                        qty_y = min(qty_y, floor_to_lot(max_leg / abs(beta), 1.0))
                    if qty_y < 1.0:
                        continue
                    x_leg = float(np.round(-d_dir * beta * qty_y))
                    if abs(x_leg) < 1.0 or abs(x_leg) > max_leg + 0.5:
                        continue
                    y_leg = float(d_dir * qty_y)
                    st.update(open=True, dir=d_dir, entry_t=t, y_leg=y_leg, x_leg=x_leg, session=session_t[t])
                    open_count += 1
                    d["info"]["entries"] += 1
                    tag = "enter_long_spread" if d_dir > 0 else "enter_short_spread"
                    msg = (f"{pid}: {tag} z={float(d['z'][t]):+.2f} y={y_leg:+.0f} x={x_leg:+.0f} "
                           f"beta={beta:+.3f} edge={float(d['edge_bps'][t]):.1f}bps cost={float(d['cost_bps'][t]):.1f}bps")
                    events.setdefault(d["y"], []).append(msg)
                    events.setdefault(d["x"], []).append(msg)
                    sv = float(np.clip(abs(float(d["z"][t])) / max(d["stop_z"], 1e-9), 0.0, 1.0))
                    strength_ev[d["y"]] = max(strength_ev.get(d["y"], 0.0), sv)
                    strength_ev[d["x"]] = max(strength_ev.get(d["x"], 0.0), sv)

            # 3) aggregate open legs into symbol targets
            sym_targets: dict[str, float] = {}
            for pid, d in pair_data.items():
                st = states[pid]
                if not st["open"]:
                    continue
                d["open"][t] = 1
                sym_targets[d["y"]] = sym_targets.get(d["y"], 0.0) + st["y_leg"]
                sym_targets[d["x"]] = sym_targets.get(d["x"], 0.0) + st["x_leg"]

            for sym in set(sym_targets) | set(sym_prev) | set(events):
                new_total = float(sym_targets.get(sym, 0.0))
                if abs(new_total) < 0.5:
                    new_total = 0.0
                prev_total = float(sym_prev.get(sym, 0.0))
                row = row_of.get((sym, ts))
                if row is None:
                    continue
                if new_total > prev_total + 1e-9:
                    act = "BUY"
                elif new_total < prev_total - 1e-9:
                    act = "SELL"
                else:
                    act = "HOLD"
                target_s[row] = new_total
                action_s[row] = act
                evs = events.get(sym)
                if evs:
                    reason_s[row] = "; ".join(evs)
                    strength_s[row] = strength_ev.get(sym, 0.0)
                sym_prev[sym] = new_total

        out["target_qty"] = unsort(target_s, order)
        out["action"] = unsort(action_s, order)
        out["strength"] = unsort(strength_s, order)
        out["reason"] = unsort(reason_s, order)

        # per-pair diagnostics on the y-symbol rows (compact dtypes)
        for pid, d in pair_data.items():
            y = d["y"]
            rows_y = sym_rows[y].reindex(d["common"]).to_numpy()
            ok = np.isfinite(rows_y)
            rows_y = rows_y[ok].astype(int)
            col_z = np.full(n, np.nan, dtype=np.float32)
            col_b = np.full(n, np.nan, dtype=np.float32)
            col_g = np.zeros(n, dtype=np.int8)
            col_o = np.zeros(n, dtype=np.int8)
            ti = d["ti"][ok]
            col_z[rows_y] = d["z"][ti].astype(np.float32)
            col_b[rows_y] = d["beta"][ti].astype(np.float32)
            col_g[rows_y] = d["gate"][ti].astype(np.int8)
            col_o[rows_y] = d["open"][ti].astype(np.int8)
            out[f"z_{pid}"] = unsort(col_z, order)
            out[f"beta_{pid}"] = unsort(col_b, order)
            out[f"gate_{pid}"] = unsort(col_g, order)
            out[f"open_{pid}"] = unsort(col_o, order)

        self.pair_summary_ = summary
        self.last_diagnostics_ = {"pairs": summary, "max_pairs_open": max_pairs}
        return out

    def report(self) -> dict[str, Any]:
        return {"strategy": self.name, "pairs": list(getattr(self, "pair_summary_", []))}


__all__ = ["StatArbStrategy", "pair_cost_bps"]
