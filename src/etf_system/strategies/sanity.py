"""Sanity / validation strategies for the backtester.

These are deliberately simple, well-understood strategies used to validate the
engine (see ``tests/test_backtest.py``):

* ``buy_and_hold``: equal-notional long allocation in every selected ETF at the
  first valid bar, held to the end. The equity curve must track the ETFs'
  (adjusted) total return minus entry costs; run it with ``flatten_at_close``
  disabled since it is an overnight / multi-day research benchmark.
* ``sma_cross``: long when the fast SMA is above the slow SMA, flat otherwise.
  Produces many trades and respects the session flatten rule.

Neither is expected to be a profitable production strategy; they are controls.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from .. import core_bridge as cb
from .base import Strategy


class BuyAndHoldStrategy(Strategy):
    name = "buy_and_hold"
    horizon_bars = 390

    @classmethod
    def defaults(cls) -> dict[str, Any]:
        return {
            "allocation_pct": 0.95,   # fraction of starting cash invested across symbols
            "symbols": None,          # None -> every symbol present in features
            "starting_cash": None,    # None -> strategies.capital.starting_cash
            "horizon_bars": 390,
        }

    def generate(self, features: pd.DataFrame, *, context: Mapping[str, Any] | None = None) -> pd.DataFrame:
        p = self.params
        out = self._scaffold(features)
        out["horizon_bars"] = int(p.get("horizon_bars", self.horizon_bars))
        symbols = p.get("symbols")
        cash = p.get("starting_cash")
        if cash is None:
            cash = (self.cfg.get("strategies", {}).get("capital", {}) or {}).get("starting_cash", 100_000.0)
        cash = float(cash)
        alloc = float(p.get("allocation_pct", 0.95))

        sym_all = features["symbol"].astype(str).to_numpy()
        close_all = features["raw_close"].to_numpy(dtype=float) if "raw_close" in features.columns else features["close"].to_numpy(dtype=float)
        present = [s for s in pd.unique(sym_all) if (symbols is None or s in set(symbols))]
        per_symbol = cash * alloc / max(len(present), 1)

        target_all = np.zeros(len(features), dtype=float)
        action_all = np.full(len(features), "HOLD", dtype=object)
        reason_all = np.full(len(features), "", dtype=object)
        for sym in present:
            idx = np.flatnonzero(sym_all == sym)
            px = close_all[idx]
            valid = np.flatnonzero(np.isfinite(px) & (px > 0.0))
            if len(valid) == 0:
                continue
            first = valid[0]
            qty = float(np.floor(per_symbol / px[first]))
            target_all[idx[first:]] = qty
            action_all[idx[first]] = "BUY"
            reason_all[idx[first]] = f"buy_and_hold {qty:.0f} sh ~${per_symbol:,.0f} @ {px[first]:.2f}"
        out["target_qty"] = target_all
        out["action"] = action_all
        out["strength"] = np.where(action_all == "BUY", 1.0, 0.0)
        out["reason"] = reason_all
        return out


class SmaCrossStrategy(Strategy):
    name = "sma_cross"
    horizon_bars = 1

    @classmethod
    def defaults(cls) -> dict[str, Any]:
        return {
            "sma_fast": 20,
            "sma_slow": 50,
            "order_shares": 20.0,
            "max_position_shares": 20.0,
            "horizon_bars": 1,
        }

    def generate(self, features: pd.DataFrame, *, context: Mapping[str, Any] | None = None) -> pd.DataFrame:
        p = self.params
        out = self._scaffold(features)
        out["horizon_bars"] = int(p.get("horizon_bars", 1))
        fast_n, slow_n = int(p["sma_fast"]), int(p["sma_slow"])
        qty = float(min(float(p["order_shares"]), float(p.get("max_position_shares", p["order_shares"]))))

        sym_all = features["symbol"].astype(str).to_numpy()
        close_all = features["close"].to_numpy(dtype=float)
        target_all = np.zeros(len(features), dtype=float)
        action_all = np.full(len(features), "HOLD", dtype=object)
        reason_all = np.full(len(features), "", dtype=object)
        strength_all = np.zeros(len(features), dtype=float)

        for sym in pd.unique(sym_all):
            idx = np.flatnonzero(sym_all == sym)
            c = close_all[idx]
            fast = cb.sma(c, fast_n)
            slow = cb.sma(c, slow_n)
            valid = np.isfinite(fast) & np.isfinite(slow)
            want_long = valid & (fast > slow)
            target = np.where(want_long, qty, 0.0)
            prev = np.concatenate([[0.0], target[:-1]])
            up = (target > prev) & valid
            dn = (target < prev) & valid
            target_all[idx] = target
            action_all[idx[up]] = "BUY"
            action_all[idx[dn]] = "SELL"
            for j in np.flatnonzero(up):
                reason_all[idx[j]] = f"sma{fast_n}>sma{slow_n} by {fast[j] - slow[j]:+.3f}"
            for j in np.flatnonzero(dn):
                reason_all[idx[j]] = f"sma{fast_n}<=sma{slow_n} (flat)"
            with np.errstate(invalid="ignore", divide="ignore"):
                strength_all[idx] = np.where(valid, np.clip((fast - slow) / slow * 100.0, -1.0, 1.0), 0.0)
        out["target_qty"] = target_all
        out["action"] = action_all
        out["strength"] = strength_all
        out["reason"] = reason_all
        return out
