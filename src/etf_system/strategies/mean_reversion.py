"""Intraday mean reversion: VWAP deviation z-score + Bollinger confirmation.

Signal construction (per symbol, per 1-minute bar, strictly causal):

* rolling VWAP over ``lookback_vwap`` bars (C++ ``rolling_vwap``);
* ``dev = close / vwap - 1`` and its rolling z-score over ``lookback_vol``
  bars (C++ ``rolling_zscore``) -> ``z``;
* Bollinger bands ``(bb_window, band_k)`` -> ``z_bb = (close - mid) / sigma``;
* optional confirmation ``require_close_beyond_band``: a long needs the close
  at/below the lower band (``z_bb <= -band_k``) and a short needs the close
  at/above the upper band;
* volatility regime filter: annualised 30-bar realised vol must lie inside
  ``[vol_min, vol_max]``;
* quote filter: quoted spread must be known and <= ``max_spread_bps``;
* trend filter: fading is blocked when ``|SMA_fast / SMA_slow - 1|`` exceeds
  ``trend_filter_pct`` (no fading a strong trend);
* time-of-day filter: no new entries in the first ``open_skip_minutes`` or the
  last ``close_skip_minutes`` of the session.

State machine per symbol: flat -> enter long when ``z <= -entry_z`` (or short
when ``z >= +entry_z`` and shorting is permitted); exit when ``z`` has
reverted to within ``exit_z`` of its mean, the stop ``stop_z`` is breached, the
``max_hold_bars`` limit is reached or the session flatten window arrives.
Sizing is ``min(base_order_shares, max_position_shares)`` shares.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from .. import core_bridge as cb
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


class MeanReversionStrategy(Strategy):
    name = "mean_reversion"
    horizon_bars = 30

    @classmethod
    def defaults(cls) -> dict[str, Any]:
        return {
            "lookback_vwap": 30,
            "lookback_vol": 20,
            "entry_z": 2.0,
            "exit_z": 0.3,
            "stop_z": 4.0,
            "max_hold_bars": 30,
            "vol_min": 0.02,
            "vol_max": 0.80,
            "max_spread_bps": 8.0,
            "trend_filter_pct": 0.004,
            "open_skip_minutes": 20.0,
            "close_skip_minutes": 10.0,
            "base_order_shares": 50.0,
            "max_position_shares": 150.0,
            "require_close_beyond_band": True,
            "band_k": 2.0,
            "bb_window": 20,
            "vol_window": 30,
            "sma_fast": 20,
            "sma_slow": 50,
            "allow_short": None,          # None -> inherit account/backtest policy
            "flatten_at_session_end": True,
            "horizon_bars": 30,
        }

    def generate(self, features: pd.DataFrame, *, context: Mapping[str, Any] | None = None) -> pd.DataFrame:
        p = self.params
        allow_short = allow_short_from_config(self.cfg, p)
        base_qty = float(min(float(p["base_order_shares"]), float(p["max_position_shares"])))
        base_qty = float(np.floor(max(base_qty, 0.0)))
        entry_z = float(p["entry_z"])
        exit_z = float(p["exit_z"])
        stop_z = float(p["stop_z"])
        max_hold = max(1, int(p["max_hold_bars"]))
        vol_min, vol_max = float(p["vol_min"]), float(p["vol_max"])
        max_spread = float(p["max_spread_bps"])
        trend_pct = float(p["trend_filter_pct"])
        open_skip, close_skip = float(p["open_skip_minutes"]), float(p["close_skip_minutes"])
        require_band = bool(p["require_close_beyond_band"])
        band_k = float(p["band_k"])
        bb_window = int(p["bb_window"])
        vol_window = int(p["vol_window"])
        lb_vwap = int(p["lookback_vwap"])
        lb_vol = int(p["lookback_vol"])
        flatten_eod = bool(p.get("flatten_at_session_end", True))
        horizon = int(p.get("horizon_bars", max_hold))

        work, order = sorted_work(features)
        n = len(work)
        mins, slen = row_clock(work)
        spreads = spread_column(work)
        out = self._scaffold(features)
        out["horizon_bars"] = horizon

        target_s = np.zeros(n, dtype=float)
        action_s = np.full(n, "HOLD", dtype=object)
        strength_s = np.zeros(n, dtype=float)
        reason_s = np.full(n, "", dtype=object)

        z_all = np.full(n, np.nan, dtype=float)
        zbb_all = np.full(n, np.nan, dtype=float)
        rvol_all = np.full(n, np.nan, dtype=float)
        zdiag = ["nan"] * n

        for sym in pd.unique(work["symbol"].to_numpy()):
            pos = np.flatnonzero(work["symbol"].to_numpy() == sym)
            g = work.iloc[pos]
            c = pd.to_numeric(g["close"], errors="coerce").to_numpy(dtype=float)
            v = pd.to_numeric(g["volume"], errors="coerce").to_numpy(dtype=float) if "volume" in g.columns else np.ones(len(g))
            if base_qty < 1.0 or len(g) < 3:
                continue

            # -- indicators (C++ core) ---------------------------------------
            if lb_vwap > 1:
                vwap = cb.rolling_vwap(c, v, lb_vwap)
            elif "vwap_session" in g.columns:
                vwap = pd.to_numeric(g["vwap_session"], errors="coerce").to_numpy(dtype=float)
            else:
                vwap = np.full(len(c), np.nan)
            with np.errstate(divide="ignore", invalid="ignore"):
                dev = c / vwap - 1.0
            z = cb.rolling_zscore(dev, max(2, lb_vol), 0)
            bb_mid, bb_up, bb_lo, _pctb, _bw = cb.bollinger(c, max(2, bb_window), band_k)
            with np.errstate(divide="ignore", invalid="ignore"):
                sigma_bb = (bb_up - bb_lo) / (2.0 * band_k)
                z_bb = np.where(np.isfinite(sigma_bb) & (sigma_bb > 0.0), (c - bb_mid) / sigma_bb, np.nan)
            rvol = cb.realized_vol(cb.log_returns(c), max(2, vol_window), 252.0 * 390.0, 1)
            sma_f = cb.sma(c, int(p["sma_fast"]))
            sma_s = cb.sma(c, int(p["sma_slow"]))
            with np.errstate(divide="ignore", invalid="ignore"):
                trend_ok = (np.isfinite(sma_f) & np.isfinite(sma_s) & (sma_s > 0.0)
                            & (np.abs(sma_f / sma_s - 1.0) <= trend_pct))

            m_g, s_g, sp_g = mins[pos], slen[pos], spreads[pos]
            time_ok = entry_window_ok(m_g, s_g, open_skip, close_skip)
            eod_now = session_flatten_now(m_g, s_g, close_skip) if flatten_eod else np.zeros(len(g), dtype=bool)

            z_all[pos] = z
            zbb_all[pos] = z_bb
            rvol_all[pos] = rvol

            # -- state machine ------------------------------------------------
            cur = 0.0
            entry_i = -1
            entry_dir = 0
            for j in range(len(g)):
                zj = z[j]
                zbbj = z_bb[j]
                rj = rvol[j]
                spj = sp_g[j]
                if cur == 0.0:
                    reason = ""
                    if not (np.isfinite(zj) and np.isfinite(zbbj)):
                        zdiag[pos[j]] = "warmup"
                        reason_s[pos[j]] = ""
                        continue
                    raw_long = zj <= -entry_z
                    raw_short = zj >= entry_z
                    if not (raw_long or raw_short) or base_qty < 1.0:
                        zdiag[pos[j]] = "no_signal"
                        continue
                    blockers: list[str] = []
                    if not np.isfinite(spj):
                        blockers.append("no_quote")
                    elif spj > max_spread:
                        blockers.append(f"spread={spj:.1f}>{max_spread:g}bps")
                    if not np.isfinite(rj):
                        blockers.append("vol_warmup")
                    elif rj < vol_min:
                        blockers.append(f"rvol={rj:.3f}<{vol_min:g}")
                    elif rj > vol_max:
                        blockers.append(f"rvol={rj:.3f}>{vol_max:g}")
                    if not trend_ok[j]:
                        blockers.append("trend" if np.isfinite(sma_s[j]) else "trend_warmup")
                    if not time_ok[j]:
                        blockers.append("time_window")
                    if require_band and raw_long and not (zbbj <= -band_k):
                        blockers.append(f"band(z_bb={zbbj:.2f})")
                    if require_band and raw_short and not (zbbj >= band_k):
                        blockers.append(f"band(z_bb={zbbj:.2f})")
                    if raw_short and not allow_short:
                        blockers.append("short_disabled")
                    if blockers:
                        zdiag[pos[j]] = "blocked:" + ",".join(blockers)
                        reason_s[pos[j]] = f"blocked z={zj:+.2f} " + " ".join(blockers)
                        continue
                    if raw_long:
                        cur, action, tag = base_qty, "BUY", "enter_long"
                    else:
                        cur, action, tag = -base_qty, "SELL", "enter_short"
                    entry_i, entry_dir = j, (1 if cur > 0 else -1)
                    target_s[pos[j]] = cur
                    action_s[pos[j]] = action
                    strength_s[pos[j]] = float(np.clip(abs(zj) / stop_z, 0.0, 1.0))
                    reason_s[pos[j]] = (
                        f"{tag} z={zj:+.2f} z_bb={zbbj:+.2f} rvol={rj:.3f} spread={spj:.2f}bps qty={abs(cur):.0f}"
                    )
                    zdiag[pos[j]] = tag
                else:
                    held = j - entry_i
                    if entry_dir > 0:
                        mean_rev = zj >= -exit_z
                        stop = zj <= -stop_z
                    else:
                        mean_rev = zj <= exit_z
                        stop = zj >= stop_z
                    exit_tag = ""
                    if eod_now[j]:
                        exit_tag = "exit_session_close"
                    elif not np.isfinite(zj):
                        exit_tag = "exit_no_data"
                    elif stop:
                        exit_tag = "exit_stop"
                    elif mean_rev:
                        exit_tag = "exit_meanrev"
                    elif held >= max_hold:
                        exit_tag = "exit_max_hold"
                    if exit_tag:
                        action_s[pos[j]] = "SELL" if entry_dir > 0 else "BUY"
                        target_s[pos[j]] = 0.0
                        strength_s[pos[j]] = 0.0
                        reason_s[pos[j]] = f"{exit_tag} z={zj:+.2f} held={held}"
                        zdiag[pos[j]] = exit_tag
                        cur = 0.0
                        entry_i, entry_dir = -1, 0
                    else:
                        target_s[pos[j]] = cur
                        strength_s[pos[j]] = float(np.clip(abs(zj) / stop_z, 0.0, 1.0))
                        reason_s[pos[j]] = ""
                        zdiag[pos[j]] = "hold"
                    if cur == 0.0 and not np.isfinite(zj):
                        reason_s[pos[j]] = f"{exit_tag} z=nan held={held}"

        out["target_qty"] = unsort(target_s, order)
        out["action"] = unsort(action_s, order)
        out["strength"] = unsort(strength_s, order)
        out["reason"] = unsort(reason_s, order)
        out["_z"] = unsort(z_all, order)
        out["_z_bb"] = unsort(zbb_all, order)
        out["_realized_vol"] = unsort(rvol_all, order)
        out["_state"] = unsort(np.asarray(zdiag, dtype=object), order)
        self.last_diagnostics_ = {
            "allow_short": allow_short,
            "base_qty": base_qty,
            "entries": int(np.sum((action_s == "BUY") | (action_s == "SELL"))),
        }
        return out


__all__ = ["MeanReversionStrategy"]
