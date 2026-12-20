"""Transaction-cost model: commissions, regulatory fees, spread, slippage and
square-root market impact.

The same model is used by the research/backtest engine and (with real quotes
and account data) by the paper/live pre-trade cost estimates. It is
deterministic: a given order, quote and liquidity context produces one cost
breakdown, which keeps backtests reproducible and makes cost attribution
explicit in reports.

All monetary values are in account currency (USD). Slippage / impact are
expressed as fractions of price unless a function name ends in ``_bps``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import floor, isfinite, sqrt
from typing import Any, Mapping

BUY = 0
SELL = 1

DEFAULT_COSTS: dict[str, Any] = {
    "commission": {
        "mode": "per_share",       # per_share | per_order | zero
        "per_share": 0.0035,
        "per_order": 1.0,
        "min_per_order": 0.35,
        "max_pct_notional": 0.01,
    },
    "regulatory": {
        "sec_fee_rate": 0.0000278,
        "finra_taf_per_share": 0.000166,
        "finra_taf_max": 8.30,
        "cat_fee_per_share": 0.0,
    },
    "spread": {
        "use_quote_spread": True,
        "fallback_spread_bps": 1.0,
        "passive_fill_probability": 0.45,
        "passive_fill_adverse_bps": 0.3,
    },
    "slippage": {
        "base_bps": 0.2,
        "volatility_coef": 0.05,
    },
    "impact": {
        "model": "square_root",    # none | square_root
        "coefficient": 0.7,
        "sigma_floor": 0.002,
        "permanent_share": 0.3,
    },
    "limits": {
        "max_participation_pct_adv": 0.01,
        "lot_size": 1,
    },
    "borrow": {
        "default_fee_annual": 0.03,
    },
}


def _valid_price(x: Any) -> bool:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return False
    return isfinite(v) and v > 0.0


def _section(cfg: Mapping[str, Any] | None, key: str) -> dict[str, Any]:
    out = dict(DEFAULT_COSTS[key])
    if cfg:
        base = cfg.get("costs", cfg)
        if isinstance(base, Mapping) and isinstance(base.get(key), Mapping):
            out.update(base[key])
    return out


@dataclass(frozen=True)
class CostEstimate:
    """Explicit cost breakdown for one (possibly participation-capped) order."""

    requested_qty: float
    qty: float
    side: int
    reference_price: float
    mid: float
    touch: float
    execution_price: float
    liquidity: str
    commission: float = 0.0
    regulatory_fees: float = 0.0
    spread_cost: float = 0.0
    slippage_cost: float = 0.0
    impact_cost: float = 0.0
    borrow_cost: float = 0.0
    total_cost: float = 0.0
    total_bps: float = 0.0
    slip_bps: float = 0.0
    impact_bps: float = 0.0

    @property
    def notional(self) -> float:
        return self.qty * self.execution_price

    @property
    def implicit_cost(self) -> float:
        return self.spread_cost + self.slippage_cost + self.impact_cost

    @property
    def explicit_cost(self) -> float:
        return self.commission + self.regulatory_fees

    @property
    def was_capped(self) -> bool:
        return self.qty < self.requested_qty - 1e-12

    @property
    def capped_to_zero(self) -> bool:
        return self.requested_qty > 0.0 and self.qty <= 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CostModel:
    """Config-driven cost model (see ``configs/costs.yaml``)."""

    def __init__(self, cfg: Mapping[str, Any] | None = None, *, borrow_fee_annual: float | None = None):
        cfg = cfg if isinstance(cfg, Mapping) else None
        self.commission_cfg = _section(cfg, "commission")
        self.regulatory_cfg = _section(cfg, "regulatory")
        self.spread_cfg = _section(cfg, "spread")
        self.slippage_cfg = _section(cfg, "slippage")
        self.impact_cfg = _section(cfg, "impact")
        self.limits_cfg = _section(cfg, "limits")
        self.borrow_cfg = _section(cfg, "borrow")
        if borrow_fee_annual is not None:
            self.borrow_cfg["default_fee_annual"] = float(borrow_fee_annual)

    # ------------------------------------------------------------ sizing helpers
    @property
    def lot_size(self) -> float:
        lot = float(self.limits_cfg.get("lot_size", 1) or 1)
        return lot if lot > 0 else 1.0

    @property
    def max_participation_pct_adv(self) -> float:
        return float(self.limits_cfg.get("max_participation_pct_adv", 0.01))

    def round_lot(self, qty: float) -> float:
        lot = self.lot_size
        return floor(abs(float(qty)) / lot + 1e-9) * lot

    def cap_qty(self, qty: float, adv: float | None) -> float:
        """Participation cap: order size <= max_participation_pct_adv * ADV, lot-rounded."""
        try:
            adv_f = float(adv)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return 0.0
        if not isfinite(adv_f) or adv_f <= 0.0:
            return 0.0
        allowed = self.max_participation_pct_adv * adv_f
        return floor(min(abs(float(qty)), allowed) / self.lot_size + 1e-9) * self.lot_size

    # ------------------------------------------------------------- fee components
    def commission(self, qty: float, price: float, side: int = BUY) -> float:
        """Commission for a fill. Capped at ``max_pct_notional`` of notional."""
        q = abs(float(qty))
        p = float(price)
        if q <= 0.0 or not _valid_price(p):
            return 0.0
        cfg = self.commission_cfg
        mode = str(cfg.get("mode", "per_share")).lower()
        if mode == "zero":
            c = 0.0
        elif mode == "per_order":
            per_order = float(cfg.get("per_order", 0.0))
            c = max(per_order, float(cfg.get("min_per_order", 0.0)))
        elif mode == "per_share":
            c = max(q * float(cfg.get("per_share", 0.0)), float(cfg.get("min_per_order", 0.0)))
        else:
            raise ValueError(f"unknown commission mode: {mode!r}")
        cap_pct = cfg.get("max_pct_notional")
        if cap_pct is not None and float(cap_pct) > 0.0:
            c = min(c, float(cap_pct) * q * p)
        return max(c, 0.0)

    def regulatory_fees(self, qty: float, price: float, side: int = BUY) -> float:
        """Pass-through regulatory fees: SEC (sells, principal), FINRA TAF (sells,
        per share with cap) and optional CAT (both sides)."""
        q = abs(float(qty))
        p = float(price)
        if q <= 0.0 or not _valid_price(p):
            return 0.0
        cfg = self.regulatory_cfg
        fees = float(cfg.get("cat_fee_per_share", 0.0)) * q
        if int(side) == SELL:
            fees += float(cfg.get("sec_fee_rate", 0.0)) * q * p
            taf = float(cfg.get("finra_taf_per_share", 0.0)) * q
            taf_max = float(cfg.get("finra_taf_max", 0.0))
            if taf_max > 0.0:
                taf = min(taf, taf_max)
            fees += taf
        return max(fees, 0.0)

    # ---------------------------------------------------------- price-based costs
    def slippage_bps(self, bar_range_pct: float = 0.0) -> float:
        """Fixed slippage plus a penalty proportional to the bar's range."""
        r = max(0.0, float(bar_range_pct or 0.0))
        return float(self.slippage_cfg.get("base_bps", 0.0)) + float(self.slippage_cfg.get("volatility_coef", 0.0)) * (r * 100.0)

    def impact_bps(self, qty: float, adv: float | None, sigma_daily: float | None = 0.0) -> float:
        """Square-root impact: ``Y * sigma_daily * sqrt(|Q| / ADV) * 1e4`` bps.

        ``adv is None`` means impact is not estimated (returns 0); a non-positive
        ADV raises because impact cannot be computed without liquidity data.
        """
        model = str(self.impact_cfg.get("model", "square_root")).lower()
        if model in ("none", "off", "zero"):
            return 0.0
        if adv is None:
            return 0.0
        adv_f = float(adv)
        if not isfinite(adv_f) or adv_f <= 0.0:
            raise ValueError("ADV must be positive to compute market impact")
        q = abs(float(qty))
        if q <= 0.0:
            return 0.0
        sigma = max(float(sigma_daily or 0.0), float(self.impact_cfg.get("sigma_floor", 0.0)))
        y = float(self.impact_cfg.get("coefficient", 0.0))
        return y * sigma * sqrt(q / adv_f) * 1e4

    def borrow_cost(self, qty: float, price: float, bars: int = 1, fee_annual: float | None = None) -> float:
        """Short-borrow accrual over ``bars`` 1-minute bars (252 sessions x 390 bars)."""
        q = abs(float(qty))
        p = float(price)
        if q <= 0.0 or not _valid_price(p) or bars <= 0:
            return 0.0
        rate = float(self.borrow_cfg.get("default_fee_annual", 0.0)) if fee_annual is None else float(fee_annual)
        return q * p * rate * (float(bars) / (252.0 * 390.0))

    # ------------------------------------------------------------------ estimate
    def _quote_from_inputs(self, reference_price: float, bid: Any, ask: Any) -> tuple[float, float, float]:
        """Return (mid, buy_touch=ask, sell_touch=bid) with fallback spread."""
        ref = float(reference_price)
        use_quotes = bool(self.spread_cfg.get("use_quote_spread", True))
        if use_quotes and _valid_price(bid) and _valid_price(ask) and float(ask) >= float(bid):
            b, a = float(bid), float(ask)
            return 0.5 * (a + b), a, b
        half = ref * float(self.spread_cfg.get("fallback_spread_bps", 1.0)) / 2.0 / 1e4
        return ref, ref + half, ref - half

    def estimate(
        self,
        qty: float,
        side: int,
        *,
        reference_price: float,
        bid: float | None = None,
        ask: float | None = None,
        adv: float | None = None,
        sigma_daily: float | None = 0.0,
        bar_range_pct: float = 0.0,
        order_type: str = "market",
        liquidity: str = "taker",
        cap: bool = True,
        borrow_hold_bars: int = 0,
        borrow_fee_annual: float | None = None,
    ) -> CostEstimate:
        """Estimate the full cost of executing ``qty`` shares of ``side``.

        ``qty`` must be positive; ``side`` is 0 (Buy) or 1 (Sell). For a buy the
        touch is the ask and execution moves up (worse); for a sell the touch
        is the bid and execution moves down. When ``cap`` is True the quantity
        is limited to the participation cap and lot-rounded (capped quantity is
        returned in ``estimate.qty``; compare with ``requested_qty``).
        """
        if int(side) not in (BUY, SELL):
            raise ValueError("side must be 0 (Buy) or 1 (Sell)")
        if not _valid_price(reference_price):
            raise ValueError("reference_price must be positive and finite")
        req = abs(float(qty))
        if not isfinite(req):
            raise ValueError("qty must be finite")
        ref = float(reference_price)
        sign = 1.0 if int(side) == BUY else -1.0

        filled = req
        if cap:
            if adv is not None:
                filled = self.cap_qty(req, adv)
            else:
                filled = self.round_lot(req)
        if filled <= 0.0:
            mid, _, _ = self._quote_from_inputs(ref, bid, ask)
            return CostEstimate(
                requested_qty=req, qty=0.0, side=int(side), reference_price=ref, mid=mid, touch=mid,
                execution_price=mid, liquidity=liquidity, total_bps=0.0,
            )

        mid, buy_touch, sell_touch = self._quote_from_inputs(ref, bid, ask)
        touch = buy_touch if int(side) == BUY else sell_touch
        liq = str(liquidity or "taker").lower()

        if liq == "maker":
            adverse_bps = float(self.spread_cfg.get("passive_fill_adverse_bps", 0.0))
            exec_price = touch + sign * touch * adverse_bps / 1e4
            spread_cost = 0.0
            slip_bps = 0.0
            impact_bps = 0.0
            slippage_cost = filled * touch * adverse_bps / 1e4
            impact_cost = 0.0
        else:
            slip_bps = self.slippage_bps(bar_range_pct)
            impact_bps = self.impact_bps(filled, adv, sigma_daily)
            exec_price = touch + sign * touch * (slip_bps + impact_bps) / 1e4
            spread_cost = filled * abs(touch - mid)
            slippage_cost = filled * touch * slip_bps / 1e4
            impact_cost = filled * touch * impact_bps / 1e4
            if abs(exec_price - touch) > 0.0:
                # Keep component costs consistent with the actual price movement.
                total_move = filled * abs(exec_price - touch)
                scale = total_move / (slippage_cost + impact_cost) if (slippage_cost + impact_cost) > 0 else 0.0
                slippage_cost *= scale
                impact_cost *= scale

        commission = self.commission(filled, exec_price, int(side))
        reg_fees = self.regulatory_fees(filled, exec_price, int(side))
        borrow = self.borrow_cost(filled, exec_price, borrow_hold_bars, borrow_fee_annual)
        total = commission + reg_fees + spread_cost + slippage_cost + impact_cost + borrow
        basis = filled * mid
        total_bps = total / basis * 1e4 if basis > 0.0 else 0.0
        return CostEstimate(
            requested_qty=req,
            qty=filled,
            side=int(side),
            reference_price=ref,
            mid=mid,
            touch=touch,
            execution_price=exec_price,
            liquidity=liq,
            commission=commission,
            regulatory_fees=reg_fees,
            spread_cost=spread_cost,
            slippage_cost=slippage_cost,
            impact_cost=impact_cost,
            borrow_cost=borrow,
            total_cost=total,
            total_bps=total_bps,
            slip_bps=slip_bps,
            impact_bps=impact_bps,
        )

    def sell_cost_bps(
        self,
        qty: float,
        *,
        reference_price: float,
        bid: float | None = None,
        ask: float | None = None,
        adv: float | None = None,
        sigma_daily: float | None = 0.0,
        bar_range_pct: float = 0.0,
    ) -> float:
        """One-way cost in bps of mid notional for selling ``qty`` shares."""
        c = self.estimate(qty, SELL, reference_price=reference_price, bid=bid, ask=ask, adv=adv,
                          sigma_daily=sigma_daily, bar_range_pct=bar_range_pct)
        return c.total_bps

    def round_trip_bps(
        self,
        qty: float,
        *,
        reference_price: float,
        bid: float | None = None,
        ask: float | None = None,
        adv: float | None = None,
        sigma_daily: float | None = 0.0,
        bar_range_pct: float = 0.0,
    ) -> float:
        """Approximate all-in cost in bps of notional for entering and exiting ``qty``."""
        entry = self.estimate(qty, BUY, reference_price=reference_price, bid=bid, ask=ask, adv=adv,
                              sigma_daily=sigma_daily, bar_range_pct=bar_range_pct)
        exit_ = self.estimate(qty, SELL, reference_price=reference_price, bid=bid, ask=ask, adv=adv,
                              sigma_daily=sigma_daily, bar_range_pct=bar_range_pct)
        basis = abs(entry.qty) * reference_price
        if basis <= 0.0:
            return 0.0
        return (entry.total_cost + exit_.total_cost) / basis * 1e4

    def passive_fill_probability(self) -> float:
        return float(self.spread_cfg.get("passive_fill_probability", 0.45))
