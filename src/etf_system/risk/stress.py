"""Stress protection monitor (vol spike, gap, spread widening, circuit breaker).

All inputs are causal: each update only uses the bar/quote supplied at that
moment and a bounded history of earlier observations.  The monitor produces a
``StressState``; ``apply_to_limits`` writes the entry-size throttle and entry
block flags into the shared C++ ``RiskLimits`` so the risk engine (not the
strategy) enforces them on every order.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Mapping

import numpy as np

from ..timeutils import UTC

TRADING_DAYS = 252.0


@dataclass
class StressState:
    vol_ratio: float = 0.0
    short_vol: float = 0.0
    long_vol: float = 0.0
    vol_spike: bool = False
    gap_pct: float = 0.0
    gap_breach: bool = False
    spread_bps: float | None = None
    spread_median_bps: float | None = None
    spread_widening: bool = False
    extreme_vol: bool = False
    circuit_breaker: bool = False
    halted: bool = False
    size_factor: float = 1.0
    reasons: list[str] = field(default_factory=list)

    @property
    def stressed(self) -> bool:
        return bool(self.vol_spike or self.gap_breach or self.spread_widening or self.extreme_vol
                    or self.circuit_breaker)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["stressed"] = self.stressed
        return out


class StressMonitor:
    """Per-symbol volatility/gap/spread monitor plus market circuit breaker."""

    def __init__(self, cfg: Mapping[str, Any], *, calendar=None):
        self.cfg = cfg
        st = dict((cfg.get("risk", {}) or {}).get("stress", {}) or {})
        self.vol_spike_ratio = float(st.get("vol_spike_ratio", 2.5))
        self.vol_short_bars = max(2, int(st.get("vol_short_bars", 10)))
        self.vol_long_bars = max(self.vol_short_bars, int(st.get("vol_long_bars", 120)))
        self.gap_pct = float(st.get("gap_pct", 0.02))
        self.spread_mult = float(st.get("spread_widening_mult", 3.0))
        self.spread_window = max(2, int(st.get("spread_median_window", 60)))
        self.extreme_vol = float(st.get("extreme_vol_annualized", 0.60))
        self.size_reduction = float(st.get("size_reduction_factor", 0.5))
        self.min_size_factor = float(st.get("min_size_factor", 0.25))
        self.halt_new_entries_cfg = bool(st.get("halt_new_entries", False))
        self.circuit_breaker_pct = float(st.get("market_circuit_breaker_pct", 0.07))
        self.proxy = str(st.get("market_proxy", (cfg.get("backtest", {}) or {}).get("benchmark", "SPY"))).upper()

        self._closes: dict[str, deque[float]] = {}
        self._spreads: dict[str, deque[float]] = {}
        self._prev_close: dict[str, float] = {}
        self._session: dict[str, Any] = {}
        self._proxy_prior_close: float | None = None
        self._proxy_last: float | None = None
        self.state = StressState()

    # ------------------------------------------------------------------ inputs
    def start_session(self, session_date: Any) -> None:
        """Roll prior close per symbol at a new exchange session."""
        for sym, last in list(self._proxy_last_by_symbol().items()):
            if last is not None and np.isfinite(last) and last > 0:
                self._prev_close[sym] = float(last)
        if self._session.get("date") != session_date:
            d = self._session
            if d.get("last_closes"):
                for sym, px in d["last_closes"].items():
                    self._prev_close[sym] = float(px)
            self._session = {"date": session_date, "last_closes": {}}
            if self.proxy in self._prev_close:
                self._proxy_prior_close = self._prev_close[self.proxy]
            self._proxy_last = None
        # Rolling windows are intraday-volatility windows; keep them across
        # sessions (like a rolling bar window in research) but reset the
        # spread median window at the new session.
        for sym in list(self._spreads):
            self._spreads[sym].clear()

    def _proxy_last_by_symbol(self) -> dict[str, float]:
        return dict(self._session.get("last_closes") or {})

    def update(self, symbol: str, *, close: float, open: float | None = None, spread_bps: float | None = None,
               ts: datetime | None = None) -> StressState:
        """Add one bar observation and recompute the stress state."""
        sym = str(symbol).upper()
        if close is None or not np.isfinite(close) or close <= 0:
            return self.state
        closes = self._closes.setdefault(sym, deque(maxlen=self.vol_long_bars))
        closes.append(float(close))
        if len(closes) >= 2:
            arr = np.asarray(closes, dtype=float)
            rets = np.diff(np.log(arr))
            short = rets[-self.vol_short_bars:]
            long_ = rets
            short_std = float(np.std(short, ddof=0)) if len(short) >= 2 else 0.0
            long_std = float(np.std(long_, ddof=0)) if len(long_) >= 2 else 0.0
            # per-bar vol annualised assuming 1-minute bars (390/session)
            ann = math.sqrt(TRADING_DAYS * 390.0)
            short_vol = short_std * ann
            long_vol = long_std * ann
        else:
            short_vol = long_vol = 0.0

        if spread_bps is not None and np.isfinite(spread_bps) and spread_bps >= 0:
            sp = self._spreads.setdefault(sym, deque(maxlen=self.spread_window))
            sp.append(float(spread_bps))
            cur_spread = float(spread_bps)
            med_spread = float(np.median(sp)) if len(sp) >= 2 else None
        else:
            cur_spread, med_spread = None, None

        prev = self._prev_close.get(sym)
        gap = 0.0
        if open is not None and prev is not None and prev > 0 and np.isfinite(open):
            gap = abs(float(open) / float(prev) - 1.0)

        self._session.setdefault("last_closes", {})[sym] = float(close)
        if sym == self.proxy:
            self._proxy_last = float(close)

        reasons: list[str] = []
        vol_ratio = (short_vol / long_vol) if long_vol > 1e-12 else 0.0
        vol_spike = bool(short_vol > 0 and vol_ratio >= self.vol_spike_ratio)
        if vol_spike:
            reasons.append(f"VOL_SPIKE ratio={vol_ratio:.2f} >= {self.vol_spike_ratio:.2f}")
        gap_breach = bool(gap >= self.gap_pct and gap > 0)
        if gap_breach:
            reasons.append(f"GAP {gap:.2%} >= {self.gap_pct:.2%}")
        spread_widening = bool(
            cur_spread is not None and med_spread is not None and med_spread > 1e-9
            and cur_spread >= self.spread_mult * med_spread
        )
        if spread_widening:
            reasons.append(f"SPREAD_WIDENING {cur_spread:.2f}bps >= {self.spread_mult:.1f}x {med_spread:.2f}bps")
        extreme = bool(short_vol >= self.extreme_vol)
        if extreme:
            reasons.append(f"EXTREME_VOL {short_vol:.2%} >= {self.extreme_vol:.2%}")
        cb = False
        if self.proxy and self._proxy_last is not None and self._proxy_prior_close:
            decline = 1.0 - self._proxy_last / self._proxy_prior_close
            if decline >= self.circuit_breaker_pct:
                cb = True
                reasons.append(f"MARKET_CIRCUIT_BREAKER {self.proxy} {decline:.2%} >= {self.circuit_breaker_pct:.2%}")

        stressed = bool(vol_spike or gap_breach or spread_widening or extreme or cb)
        if stressed:
            factor = max(self.min_size_factor, min(1.0, self.size_reduction))
        else:
            factor = 1.0
        halted = bool(cb or self.halt_new_entries_cfg and stressed)
        # Preserve any prior symbol stress? State is latest-observation driven;
        # the risk layer also latches kill-switch conditions separately.
        self.state = StressState(
            vol_ratio=vol_ratio, short_vol=short_vol, long_vol=long_vol, vol_spike=vol_spike,
            gap_pct=gap, gap_breach=gap_breach, spread_bps=cur_spread, spread_median_bps=med_spread,
            spread_widening=spread_widening, extreme_vol=extreme, circuit_breaker=cb,
            halted=halted, size_factor=factor, reasons=reasons,
        )
        return self.state

    # ------------------------------------------------------------------ engine
    def apply_to_limits(self, limits) -> StressState:
        """Write throttle / entry-block into C++ ``RiskLimits`` (if provided)."""
        st = self.state
        if limits is not None:
            limits.stress_size_factor = float(st.size_factor)
            limits.new_entries_allowed = not bool(st.halted)
        return st
