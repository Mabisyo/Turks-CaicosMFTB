"""Legacy rule-vote baseline (BUY / SELL / HOLD).

The original legacy script was not present in the workspace, so this module
reproduces the rules described in the specification as an explicit, testable
vote:

+1 / -1 votes
  * trend       close vs fast SMA (20)
  * cross       fast SMA (20) vs slow SMA (50)
  * macd        MACD line vs signal line
  * rsi         *contrarian*: RSI < oversold -> +1, RSI > overbought -> -1
  * volume       high-volume candle (volume ratio > threshold): +1 if close>open,
                 -1 if close<open, 0 otherwise
  * vwap        close vs session VWAP

The votes are summed; ``BUY`` when sum >= ``buy_threshold`` (2), ``SELL`` when
sum <= ``sell_threshold`` (-2), otherwise ``HOLD``. A ``BUY`` establishes the
long target (``order_shares`` shares, capped at ``max_position_shares``); a
``SELL`` exits to flat; ``HOLD`` keeps the current target. Shorts are disabled
by default (``allow_short: false``) and, when enabled, still pass through the
risk layer's short-sale checks.

All indicators are computed on split/dividend-adjusted bars through the C++
core so this baseline uses the same math as every other strategy.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from .. import core_bridge as cb
from .base import Strategy

_VOTE_LABELS = ("trend", "cross", "macd", "rsi", "vol", "vwap")


class LegacyVoteStrategy(Strategy):
    name = "legacy"
    horizon_bars = 5

    @classmethod
    def defaults(cls) -> dict[str, Any]:
        return {
            "sma_fast": 20,
            "sma_slow": 50,
            "rsi_period": 14,
            "rsi_oversold": 30.0,
            "rsi_overbought": 70.0,
            "macd_fast": 12,
            "macd_slow": 26,
            "macd_signal": 9,
            "volume_ratio_confirm": 1.5,
            "volume_lookback": 20,
            "buy_threshold": 2,
            "sell_threshold": -2,
            "order_shares": 20.0,
            "max_position_shares": 20.0,
            "allow_short": False,
            "horizon_bars": 5,
        }

    def generate(self, features: pd.DataFrame, *, context: Mapping[str, Any] | None = None) -> pd.DataFrame:
        p = self.params
        out = self._scaffold(features)
        out["horizon_bars"] = int(p["horizon_bars"])

        close_all = features["close"].to_numpy(dtype=float)
        open_all = features["open"].to_numpy(dtype=float)
        volume_all = features["volume"].to_numpy(dtype=float)
        vwap_all = features["vwap_session"].to_numpy(dtype=float) if "vwap_session" in features.columns else np.full(len(features), np.nan)
        sym_all = features["symbol"].astype(str).to_numpy()

        n = len(features)
        score_all = np.full(n, np.nan)
        votes_all = np.zeros((n, len(_VOTE_LABELS)), dtype=np.int8)
        sma_fast_all = np.full(n, np.nan)
        sma_slow_all = np.full(n, np.nan)
        rsi_all = np.full(n, np.nan)
        macd_hist_all = np.full(n, np.nan)
        vol_ratio_all = np.full(n, np.nan)

        fast_n = int(p["sma_fast"])
        slow_n = int(p["sma_slow"])
        rsi_n = int(p["rsi_period"])
        confirm = float(p["volume_ratio_confirm"])

        for sym in pd.unique(sym_all):
            idx = np.flatnonzero(sym_all == sym)  # rows stay in time order inside a symbol
            c = close_all[idx]
            o = open_all[idx]
            v = volume_all[idx]
            vw = vwap_all[idx]
            fast = cb.sma(c, fast_n)
            slow = cb.sma(c, slow_n)
            rsi_ = cb.rsi(c, rsi_n)
            macd_l, macd_s, _ = cb.macd(c, int(p["macd_fast"]), int(p["macd_slow"]), int(p["macd_signal"]))
            with np.errstate(divide="ignore", invalid="ignore"):
                vr = cb.volume_ratio(v, int(p["volume_lookback"]))

            votes = np.zeros((len(idx), len(_VOTE_LABELS)), dtype=np.int8)
            with np.errstate(invalid="ignore"):
                votes[:, 0] = np.where(c > fast, 1, np.where(c < fast, -1, 0))
                votes[:, 1] = np.where(fast > slow, 1, np.where(fast < slow, -1, 0))
                votes[:, 2] = np.where(macd_l > macd_s, 1, np.where(macd_l < macd_s, -1, 0))
                votes[:, 3] = np.where(rsi_ < float(p["rsi_oversold"]), 1,
                                       np.where(rsi_ > float(p["rsi_overbought"]), -1, 0))
                high_vol = vr > confirm
                votes[:, 4] = np.where(high_vol & (c > o), 1, np.where(high_vol & (c < o), -1, 0))
                votes[:, 5] = np.where(c > vw, 1, np.where(c < vw, -1, 0))
            # Any NaN indicator makes the vote for that bar unusable -> HOLD.
            valid = (np.isfinite(fast) & np.isfinite(slow) & np.isfinite(rsi_) & np.isfinite(macd_l)
                     & np.isfinite(macd_s) & np.isfinite(vr) & np.isfinite(vw))
            votes[~valid, :] = 0
            score = votes.sum(axis=1).astype(float)
            score[~valid] = np.nan

            votes_all[idx] = votes
            score_all[idx] = score
            sma_fast_all[idx] = fast
            sma_slow_all[idx] = slow
            rsi_all[idx] = rsi_
            macd_hist_all[idx] = macd_l - macd_s
            vol_ratio_all[idx] = vr

        buy_thr = float(p["buy_threshold"])
        sell_thr = float(p["sell_threshold"])
        order_shares = float(p["order_shares"])
        max_shares = float(p["max_position_shares"]) if p.get("max_position_shares") else order_shares
        order_shares = min(order_shares, max_shares)
        allow_short = bool(p.get("allow_short", False))

        action = np.where(
            ~np.isfinite(score_all), "HOLD",
            np.where(score_all >= buy_thr, "BUY", np.where(score_all <= sell_thr, "SELL", "HOLD")),
        )
        # State machine per symbol: a BUY sets the long target, a SELL flattens
        # (or, with allow_short, opens the short target), HOLD keeps the state.
        target_all = np.zeros(n, dtype=float)
        for sym in pd.unique(sym_all):
            idx = np.flatnonzero(sym_all == sym)
            cur = 0.0
            for j in idx:
                a = action[j]
                if a == "BUY":
                    cur = order_shares
                elif a == "SELL":
                    # Long/flat baseline exits to flat; with allow_short enabled a
                    # SELL vote establishes (or keeps) the short target. Repeated
                    # SELL signals must not flip the book back and forth.
                    cur = -order_shares if allow_short else 0.0
                target_all[j] = cur

        out["target_qty"] = target_all
        out["action"] = action
        out["strength"] = np.where(np.isfinite(score_all), np.nan_to_num(score_all) / len(_VOTE_LABELS), 0.0)
        # Compact human-readable explanation of the vote for logs / signals.
        reasons = []
        for i in range(n):
            if not np.isfinite(score_all[i]):
                reasons.append("warmup/insufficient data")
                continue
            parts = " ".join(f"{lab}{int(v):+d}" if v != 0 else f"{lab}0" for lab, v in zip(_VOTE_LABELS, votes_all[i]))
            reasons.append(f"score={int(score_all[i]):+d}/{len(_VOTE_LABELS)} {parts}")
        out["reason"] = reasons
        out["_score"] = score_all
        out["_sma_fast"] = sma_fast_all
        out["_sma_slow"] = sma_slow_all
        out["_rsi"] = rsi_all
        out["_macd_hist"] = macd_hist_all
        out["_vol_ratio"] = vol_ratio_all
        return out


def legacy_vote_frame(features: pd.DataFrame, params: Mapping[str, Any] | None = None) -> pd.DataFrame:
    """Convenience: run the legacy strategy and return the signal frame + vote diagnostics."""
    return LegacyVoteStrategy(params).generate(features)
