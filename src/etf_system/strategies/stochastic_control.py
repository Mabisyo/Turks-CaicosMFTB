"""Stochastic-control strategy: OU optimal entry/exit with HJB inventory sizing.

Per target symbol the mean-reverting state is the log-price deviation from its
rolling mean over ``ou_window`` bars::

    dev = log(close) - rolling_mean(log(close), ou_window)

The trailing ``ou_window`` observations of ``dev`` are calibrated to an
Ornstein-Uhlenbeck process with the C++ ``calibrate_ou`` (theta, stationary
variance ``sigma_eq``).  At a session start (or every
``threshold_eval_interval_bars``) the round-trip cost in z-units is

    cost_z = (spread_bps + 2*slippage + 2*commission_bps)/1e4 * cost_multiplier / sigma_eq

and the C++ semi-analytic solver ``ou_optimal_thresholds`` returns the
expected-payoff/time maximising entry, take-profit and stop thresholds in
z-units.  Threshold optimisation is relatively expensive (~0.3 s per call),
so it is only evaluated on that cadence and memoised by ``(theta, cost_z)``;
between evaluations the last gate/thresholds stay in force.

State machine (per symbol, z = dev / sigma_eq):

* flat: enter long when ``z <= -entry`` (or short when ``z >= +entry`` and
  shorting is permitted) provided the OU gate is valid (theta >= ``min_theta``
  and the half-life lies in ``[min_half_life_bars, max_half_life_bars]``),
  the quote spread is known and within ``max_spread_bps`` and the entry time
  window is open.
* long: exit when ``z >= -take_profit`` (reverted toward the mean), when
  ``z <= -stop_loss``, on gate failure / missing data, after ``max_hold_bars``
  or in the session flatten window.  Symmetric conditions for shorts.

Sizing:

* ``hjb_sizing: true`` converts the raw directional target into an
  inventory-aware share target with the C++ ``hjb_inventory_target`` every
  ``hjb_rebalance_interval_bars`` bars while a position is held (never on
  every bar).
* ``hjb_sizing: false`` uses the fixed ``max_position_shares`` size.

The strategy only emits desired targets.  Short-sale, borrow, exposure and
buying-power rules remain enforced by the independent risk layer.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .. import core_bridge as cb
from ._common import (
    allow_short_from_config,
    base_slippage_bps,
    commission_per_share,
    entry_window_ok,
    fallback_spread_bps,
    row_clock,
    session_flatten_now,
    sorted_work,
    spread_column,
    unsort,
)
from .base import Strategy

# (theta, cost_z, max_entry, min_entry, stop_width) -> plain dict of thresholds
_OU_CACHE: dict[tuple[float, float, float, float, float], dict[str, Any]] = {}


def _cached_thresholds(theta: float, cost_z: float, max_entry: float, min_entry: float,
                       stop_width: float) -> dict[str, Any]:
    key = (round(float(theta), 5), round(float(cost_z), 5), round(max_entry, 4), round(min_entry, 4),
           round(stop_width, 4))
    hit = _OU_CACHE.get(key)
    if hit is not None:
        return hit
    r = cb.ou_optimal_thresholds(theta, cost_z, max_entry, min_entry, stop_width)
    out = {
        "valid": bool(r.valid),
        "entry": float(r.entry),
        "take_profit": float(r.take_profit),
        "stop_loss": float(r.stop_loss),
        "win_prob": float(r.win_prob),
        "expected_time": float(r.expected_time),
        "expected_payoff": float(r.expected_payoff),
        "expected_rate": float(r.expected_rate),
    }
    if len(_OU_CACHE) > 512:
        _OU_CACHE.clear()
    _OU_CACHE[key] = out
    return out


class StochasticControlStrategy(Strategy):
    name = "stochastic_control"
    horizon_bars = 30

    @classmethod
    def defaults(cls) -> dict[str, Any]:
        return {
            "gamma": 0.1,
            "kappa": 1.5,
            "A": 1.0,
            "horizon_bars": 30,
            "q_max": 200,
            "ou_window": 90,
            "min_theta": 0.005,
            "min_half_life_bars": 2.0,
            "max_half_life_bars": 120.0,
            "z_entry_floor": 1.5,
            "cost_multiplier": 1.25,
            "max_position_shares": 150.0,
            "hjb_sizing": True,
            "hjb_rebalance_interval_bars": 10,
            "max_spread_bps": 8.0,
            "target_symbols": None,       # None -> universe.strategy_universe.stochastic_control / all
            "max_entry": 2.0,
            "min_entry": 0.25,
            "stop_width": 1.5,
            "min_exit_z": 0.25,
            "threshold_eval_interval_bars": 390,
            "max_hold_bars": 60,
            "open_skip_minutes": 20.0,
            "close_skip_minutes": 10.0,
            "flatten_at_session_end": True,
            "allow_short": None,
            "horizon_bars": 30,
        }

    def _target_symbols(self, present: set[str]) -> set[str]:
        p = self.params
        wanted = p.get("target_symbols")
        if wanted is None:
            uni = ((self.cfg.get("universe") or {}).get("strategy_universe") or {})
            wanted = uni.get(self.name)
        if wanted is None:
            return set(present)
        if isinstance(wanted, str):
            wanted = [s.strip() for s in wanted.split(",")]
        return {str(s).upper() for s in wanted} & present

    def generate(self, features: pd.DataFrame, *, context: Mapping[str, Any] | None = None) -> pd.DataFrame:
        p = self.params
        work, order = sorted_work(features)
        n = len(work)
        out = self._scaffold(features)
        horizon = int(p.get("horizon_bars", 30))
        out["horizon_bars"] = horizon

        allow_short = allow_short_from_config(self.cfg, p)
        target_syms = self._target_symbols(set(pd.unique(work["symbol"].to_numpy())))
        if not target_syms:  # configured universe has no overlap with data -> all present
            target_syms = set(pd.unique(work["symbol"].to_numpy()))

        mins, slen = row_clock(work)
        spreads = spread_column(work)
        ou_window = max(20, int(p["ou_window"]))
        min_theta = float(p["min_theta"])
        min_hl = float(p["min_half_life_bars"])
        max_hl = float(p["max_half_life_bars"])
        max_entry = float(p["max_entry"])
        min_entry = float(p["min_entry"])
        stop_width = float(p["stop_width"])
        entry_floor = float(p["z_entry_floor"])
        min_exit = float(p["min_exit_z"])
        cost_mult = float(p["cost_multiplier"])
        th_interval = max(1, int(p["threshold_eval_interval_bars"]))
        max_qty = float(np.floor(max(float(p["max_position_shares"]), 0.0)))
        max_hold = max(1, int(p["max_hold_bars"]))
        open_skip, close_skip = float(p["open_skip_minutes"]), float(p["close_skip_minutes"])
        max_spread = float(p["max_spread_bps"])
        hjb_on = bool(p["hjb_sizing"])
        hjb_interval = max(1, int(p["hjb_rebalance_interval_bars"]))
        gamma = float(p["gamma"])
        kappa = float(p["kappa"])
        A = float(p["A"])
        q_max = int(p["q_max"])
        flatten_eod = bool(p.get("flatten_at_session_end", True))

        fallback_spread = fallback_spread_bps(self.cfg)
        slip = base_slippage_bps(self.cfg)
        comm_ps = commission_per_share(self.cfg)

        target_s = np.zeros(n, dtype=float)
        action_s = np.full(n, "HOLD", dtype=object)
        strength_s = np.zeros(n, dtype=float)
        reason_s = np.full(n, "", dtype=object)
        diag_state = np.full(n, "inactive", dtype=object)

        z_all = np.full(n, np.nan, dtype=float)
        theta_all = np.full(n, np.nan, dtype=float)
        hl_all = np.full(n, np.nan, dtype=float)
        gate_all = np.zeros(n, dtype=bool)
        entry_all = np.full(n, np.nan, dtype=float)
        tp_all = np.full(n, np.nan, dtype=float)
        stop_all = np.full(n, np.nan, dtype=float)

        ou_evals = 0
        hjb_calls = 0
        total_entries = 0
        total_exits = 0

        for sym in pd.unique(work["symbol"].to_numpy()):
            pos = np.flatnonzero(work["symbol"].to_numpy() == sym)
            m = len(pos)
            if sym not in target_syms or max_qty < 1.0 or m < 2:
                continue
            g = work.iloc[pos]
            c = pd.to_numeric(g["close"], errors="coerce").to_numpy(dtype=float)
            m_g, s_g, sp_g = mins[pos], slen[pos], spreads[pos]
            time_ok = entry_window_ok(m_g, s_g, open_skip, close_skip)
            eod_now = (session_flatten_now(m_g, s_g, close_skip) if flatten_eod
                       else np.zeros(m, dtype=bool))
            ts_g = pd.to_datetime(g["ts_utc"], utc=True)
            sd_g = ts_g.dt.tz_convert("America/New_York").dt.date.to_numpy()
            new_session = np.ones(m, dtype=bool)
            new_session[1:] = sd_g[1:] != sd_g[:-1]

            # --- mean-reverting state: log deviation from rolling mean --------
            with np.errstate(divide="ignore", invalid="ignore"):
                logc = np.where(c > 0.0, np.log(c), np.nan)
            rolling_mu = cb.rolling_mean(logc, ou_window)
            dev = logc - rolling_mu
            first_valid = 2 * ou_window - 2     # need a full window of valid dev

            # gate / thresholds carried between evaluations
            cur_gate = False
            cur_entry = cur_tp = cur_stop = np.nan
            cur_theta = np.nan
            cur_hl = np.nan
            cur_sigma1 = np.nan
            last_eval = -10**9
            evaluated_once = False

            cur = 0.0
            entry_i = -1
            entry_dir = 0
            last_size_i = -1
            z_prev = np.nan

            for j in range(m):
                # ---------------- gate evaluation (cadence-bound) -------------
                due = (j >= first_valid and (
                    not evaluated_once or new_session[j] or (j - last_eval >= th_interval)
                ))
                if due:
                    win = dev[j - ou_window + 1: j + 1]
                    if np.isfinite(win).all() and np.all(win > -np.inf):
                        ou = cb.calibrate_ou(win.tolist(), 1.0)
                        cur_theta = float(ou.theta) if ou.valid else np.nan
                        cur_hl = float(ou.half_life) if ou.valid else np.nan
                        sig_eq = float(ou.sigma_eq) if ou.valid else np.nan
                        cur_gate = False
                        cur_entry = cur_tp = cur_stop = np.nan
                        cur_sigma1 = np.nan
                        if (ou.valid and np.isfinite(cur_theta) and cur_theta >= min_theta
                                and np.isfinite(cur_hl) and min_hl <= cur_hl <= max_hl
                                and np.isfinite(sig_eq) and sig_eq > 0.0):
                            sp = sp_g[j] if np.isfinite(sp_g[j]) else fallback_spread
                            with np.errstate(divide="ignore", invalid="ignore"):
                                comm_bps = 2.0 * comm_ps / c[j] * 1e4 if c[j] > 0.0 else np.inf
                            cost_bps = (max(sp, 0.0) + 2.0 * slip + comm_bps) * cost_mult
                            cost_z = (cost_bps / 1e4) / sig_eq if np.isfinite(cost_bps) else np.nan
                            if np.isfinite(cost_z) and cost_z >= 0.0:
                                th = _cached_thresholds(cur_theta, cost_z, max_entry, min_entry, stop_width)
                                if th["valid"]:
                                    cur_gate = True
                                    cur_entry = max(th["entry"], entry_floor)
                                    cur_tp = max(th["take_profit"], min_exit)
                                    cur_stop = max(th["stop_loss"], cur_entry + 0.25)
                                    cur_sigma1 = math.sqrt(2.0 * cur_theta) * sig_eq  # per-bar log vol
                    else:
                        cur_gate = False
                        cur_entry = cur_tp = cur_stop = np.nan
                        cur_theta = cur_hl = cur_sigma1 = np.nan
                    last_eval = j
                    evaluated_once = True
                    ou_evals += 1

                gate_all[pos[j]] = cur_gate
                entry_all[pos[j]] = cur_entry
                tp_all[pos[j]] = cur_tp
                stop_all[pos[j]] = cur_stop
                theta_all[pos[j]] = cur_theta
                hl_all[pos[j]] = cur_hl

                # ---------------- z-state --------------------------------------
                if (cur_gate and np.isfinite(cur_sigma1) and cur_sigma1 > 0.0
                        and np.isfinite(dev[j])):
                    # scale uses the sigma_eq implied by sigma1 (sqrt(2 theta)*sigma_eq)
                    sig_eq_now = cur_sigma1 / math.sqrt(2.0 * max(cur_theta, 1e-12))
                    zj = float(dev[j] / sig_eq_now) if sig_eq_now > 0.0 else np.nan
                else:
                    zj = np.nan
                z_all[pos[j]] = zj

                # ---------------- state machine --------------------------------
                if cur == 0.0:
                    entry_dir = 0
                    if not cur_gate or not np.isfinite(zj):
                        diag_state[pos[j]] = "gate_off" if not cur_gate else "warmup"
                        z_prev = zj
                        continue
                    raw_long = zj <= -cur_entry
                    raw_short = zj >= cur_entry
                    if not (raw_long or raw_short):
                        diag_state[pos[j]] = "no_signal"
                        z_prev = zj
                        continue
                    blockers: list[str] = []
                    spj = sp_g[j]
                    if not np.isfinite(spj):
                        blockers.append("no_quote")
                    elif spj > max_spread:
                        blockers.append(f"spread={spj:.1f}>{max_spread:g}bps")
                    if not time_ok[j]:
                        blockers.append("time_window")
                    if raw_short and not allow_short:
                        blockers.append("short_disabled")
                    if blockers:
                        diag_state[pos[j]] = "blocked:" + ",".join(blockers)
                        reason_s[pos[j]] = f"blocked z={zj:+.2f} " + " ".join(blockers)
                        z_prev = zj
                        continue
                    d = 1 if raw_long else -1
                    qty = max_qty
                    used_hjb = False
                    if hjb_on:
                        # The HJB scheme is formulated in dimensionless (return)
                        # volatility units; feeding dollar volatility makes the
                        # explicit grid stiffness explode (hours per solve).
                        sigma_norm = cur_sigma1
                        if np.isfinite(sigma_norm) and sigma_norm > 0.0 and max_qty > 0.0:
                            try:
                                q_grid = max(1, min(q_max, int(max_qty)))
                                h = cb.hjb_inventory_target(
                                    float(d), 0.0, max_qty, gamma, sigma_norm, float(horizon),
                                    A, kappa, q_grid,
                                )
                                hjb_calls += 1
                                qty = float(np.floor(abs(h) + 0.5))
                                used_hjb = True
                            except Exception:  # pragma: no cover - invalid HJB params fall back
                                qty = max_qty
                                used_hjb = False
                    qty = min(max(qty, 0.0), max_qty)
                    if qty < 1.0:
                        diag_state[pos[j]] = "blocked:hjb_size0"
                        reason_s[pos[j]] = f"blocked hjb target <1 share z={zj:+.2f}"
                        z_prev = zj
                        continue
                    cur = d * qty
                    entry_i, entry_dir, last_size_i = j, d, j
                    total_entries += 1
                    tag = "enter_long" if d > 0 else "enter_short"
                    target_s[pos[j]] = cur
                    action_s[pos[j]] = "BUY" if d > 0 else "SELL"
                    strength_s[pos[j]] = float(np.clip(abs(zj) / max(cur_stop, 1e-9), 0.0, 1.0))
                    reason_s[pos[j]] = (
                        f"{tag} z={zj:+.2f} entry={cur_entry:.2f} tp={cur_tp:.2f} stop={cur_stop:.2f} "
                        f"theta={cur_theta:.4f} hl={cur_hl:.1f} qty={qty:.0f}"
                        + (" hjb" if used_hjb else "")
                    )
                    diag_state[pos[j]] = tag
                else:
                    held = j - entry_i
                    exit_tag = None
                    if eod_now[j]:
                        exit_tag = "exit_session_close"
                    elif not cur_gate:
                        exit_tag = "exit_gate_off"
                    elif not np.isfinite(zj):
                        exit_tag = "exit_no_data"
                    elif entry_dir > 0:
                        if zj <= -cur_stop:
                            exit_tag = "exit_stop"
                        elif zj >= -cur_tp:
                            exit_tag = "exit_take_profit"
                    else:
                        if zj >= cur_stop:
                            exit_tag = "exit_stop"
                        elif zj <= cur_tp:
                            exit_tag = "exit_take_profit"
                    if exit_tag is None and held >= max_hold:
                        exit_tag = "exit_max_hold"

                    if exit_tag is not None:
                        action_s[pos[j]] = "SELL" if entry_dir > 0 else "BUY"
                        target_s[pos[j]] = 0.0
                        strength_s[pos[j]] = 0.0
                        reason_s[pos[j]] = f"{exit_tag} z={zj:+.2f} held={held}"
                        diag_state[pos[j]] = exit_tag
                        total_exits += 1
                        cur = 0.0
                        entry_i, entry_dir, last_size_i = -1, 0, -1
                    else:
                        # inventory-aware resize on the HJB cadence only
                        resized_tag = None
                        if hjb_on and (j - last_size_i >= hjb_interval):
                            sigma_norm = cur_sigma1
                            if np.isfinite(sigma_norm) and sigma_norm > 0.0:
                                try:
                                    q_grid = max(1, min(q_max, int(max_qty)))
                                    h = cb.hjb_inventory_target(
                                        float(entry_dir), float(cur), max_qty, gamma, sigma_norm,
                                        float(horizon), A, kappa, q_grid,
                                    )
                                    hjb_calls += 1
                                    last_size_i = j
                                    new_qty = float(np.floor(abs(h) + 0.5)) * entry_dir
                                    if abs(new_qty) < 1.0:
                                        old = cur
                                        target_s[pos[j]] = 0.0
                                        action_s[pos[j]] = "SELL" if old > 0 else "BUY"
                                        reason_s[pos[j]] = f"exit_hjb_flat z={zj:+.2f} held={held}"
                                        strength_s[pos[j]] = 0.0
                                        diag_state[pos[j]] = "exit_hjb_flat"
                                        total_exits += 1
                                        cur = 0.0
                                        entry_i, entry_dir, last_size_i = -1, 0, -1
                                        z_prev = zj
                                        continue
                                    if abs(new_qty - cur) >= 1.0:
                                        old = cur
                                        cur = new_qty
                                        resized_tag = f"resize_hjb {old:+.0f}->{cur:+.0f} z={zj:+.2f}"
                                except Exception:  # pragma: no cover - keep prior size on solver failure
                                    last_size_i = j
                        target_s[pos[j]] = cur
                        strength_s[pos[j]] = float(np.clip(abs(zj) / max(cur_stop, 1e-9), 0.0, 1.0))
                        if resized_tag is not None:
                            action_s[pos[j]] = "BUY" if cur > 0 else "SELL"
                            reason_s[pos[j]] = resized_tag
                            diag_state[pos[j]] = "resize"
                        elif action_s[pos[j]] == "HOLD":
                            diag_state[pos[j]] = "hold"
                z_prev = zj

        out["target_qty"] = unsort(target_s, order)
        out["action"] = unsort(action_s, order)
        out["strength"] = unsort(strength_s, order)
        out["reason"] = unsort(reason_s, order)
        out["_z"] = unsort(z_all, order)
        out["_theta"] = unsort(theta_all, order)
        out["_half_life"] = unsort(hl_all, order)
        out["_gate"] = unsort(gate_all, order)
        out["_entry_thr"] = unsort(entry_all, order)
        out["_tp_thr"] = unsort(tp_all, order)
        out["_stop_thr"] = unsort(stop_all, order)
        out["_state"] = unsort(diag_state, order)
        self.last_diagnostics_ = {
            "allow_short": allow_short,
            "target_symbols": sorted(target_syms),
            "ou_evals": ou_evals,
            "hjb_calls": hjb_calls,
            "entries": total_entries,
            "exits": total_exits,
            "hjb_sizing": hjb_on,
        }
        return out


__all__ = ["StochasticControlStrategy"]
