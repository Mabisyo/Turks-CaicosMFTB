"""Simulated broker for backtests.

``SimBroker`` is the only component the backtest engine uses to touch orders,
positions and cash. It wraps the *same* compiled C++ objects used live:

* ``OrderManager`` (OMS): single source of truth for orders, fills, positions,
  cash and realized/unrealized PnL,
* ``RiskEngine``: every order is checked against the mandatory pre-trade
  checks (fat finger, spread/stale quote, duplicate/rate limits, participation
  cap, order/symbol/exposure/sector/group limits, buying power, settled cash,
  short-sale / borrow rules, event blackout, stress throttle),
* ``CostModel``: commissions, regulatory fees, spread, slippage and square-root
  market impact.

Account rules come from configuration here (there is no broker in a backtest);
live/paper will refresh the same ``AccountView`` from the broker API.
Settlement is modelled explicitly: sale proceeds and credited dividends become
*unsettled* cash and settle on the next trading session (T+1), so the
cash-account settled-cash check is real rather than cosmetic.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .. import core_bridge as cb
from ..costs import BUY, SELL, CostEstimate, CostModel
from ..data.store import new_id
from ..timeutils import ExchangeCalendar, UTC

MODE_BACKTEST = "backtest"


def build_risk_limits(
    cfg: Mapping[str, Any],
    *,
    cash_account: bool | None = None,
    allow_short_selling: bool | None = None,
) -> cb.RiskLimits:
    """Translate ``risk.yaml`` (plus mode overrides) into C++ ``RiskLimits``."""
    risk = cfg.get("risk", {}) or {}
    limits_cfg = dict(risk.get("limits", {}) or {})
    account_cfg = dict(risk.get("account", {}) or {})
    loss_cfg = dict(risk.get("loss_limits", {}) or {})
    bt = cfg.get("backtest", {}) or {}

    lim = cb.RiskLimits()
    for key in (
        "max_shares_per_symbol", "max_notional_per_symbol", "max_gross_exposure", "max_net_exposure",
        "max_order_shares", "max_order_notional", "max_sector_exposure", "max_correlated_group_exposure",
        "max_participation_pct_adv", "fat_finger_price_band_pct", "max_spread_bps", "max_quote_age_sec",
        "min_price", "max_price", "duplicate_window_sec", "cash_settlement_buffer",
    ):
        if key in limits_cfg and limits_cfg[key] is not None:
            setattr(lim, key, float(limits_cfg[key]))
    lim.max_orders_per_minute = int(limits_cfg.get("max_orders_per_minute", lim.max_orders_per_minute))

    if cash_account is None:
        cash_account = bt.get("cash_account", account_cfg.get("cash_account", True))
    if allow_short_selling is None:
        allow_short_selling = bt.get("allow_short_selling", account_cfg.get("allow_short_selling", False))
    lim.cash_account = bool(cash_account)
    lim.allow_short_selling = bool(allow_short_selling)
    lim.daily_loss_limit = float(loss_cfg.get("daily_loss_limit", lim.daily_loss_limit))
    lim.weekly_loss_limit = float(loss_cfg.get("weekly_loss_limit", lim.weekly_loss_limit))
    lim.max_drawdown_limit = float(loss_cfg.get("max_drawdown_limit", lim.max_drawdown_limit))
    return lim


@dataclass
class MarketSnapshot:
    """Everything the broker needs to know about the execution moment."""

    bar_ts: pd.Timestamp             # bar open timestamp (UTC)
    fill_ts: pd.Timestamp            # arrival / execution timestamp (UTC)
    bar_open: float                  # raw bar open (cost-model fallback reference)
    bid: float = float("nan")
    ask: float = float("nan")
    last_price: float = float("nan")  # previous mark (raw close)
    adv: float = 0.0
    sigma_daily: float = 0.0
    bar_range_pct: float = 0.0
    quote_ts: pd.Timestamp | None = None
    quote_age_sec: float = 1e6
    event_blackout: bool = False


@dataclass
class FillOutcome:
    approved: bool
    order_id: str
    status: str                       # filled | rejected
    symbol: str
    side: int
    requested_qty: float
    fill_id: str = ""
    filled_qty: float = 0.0
    price: float = 0.0
    commission: float = 0.0
    fees: float = 0.0
    implicit_cost: float = 0.0
    liquidity: str = "taker"
    violations: list[str] = field(default_factory=list)
    adjustments: list[str] = field(default_factory=list)
    is_entry: bool = True
    reason: str = ""
    strategy: str = ""


class SimBroker:
    """Orders + risk + costs + settlement on top of the C++ OMS for backtests."""

    def __init__(
        self,
        cfg: Mapping[str, Any],
        *,
        starting_cash: float,
        calendar: ExchangeCalendar | None = None,
        instruments: pd.DataFrame | None = None,
        cost_model: CostModel | None = None,
        risk_limits: cb.RiskLimits | None = None,
        mode: str = MODE_BACKTEST,
        include_costs: bool = True,
        flatten_mode_allowed: bool = True,
    ):
        self.cfg = cfg
        self.mode = str(mode).lower()
        self.calendar = calendar or ExchangeCalendar()
        self.starting_cash = float(starting_cash)
        self.include_costs = bool(include_costs)
        self.cost_model = cost_model or CostModel(cfg)
        self.limits = risk_limits or build_risk_limits(cfg)
        self.risk = cb.RiskEngine(self.limits)
        self.oms = cb.OrderManager()
        self.oms.set_cash(self.starting_cash)
        self.flatten_mode_allowed = bool(flatten_mode_allowed)

        # Settlement ledger: settled cash is tracked apart from total cash.
        self.settled_cash = float(starting_cash)
        self.unsettled_queue: deque[tuple[date, float]] = deque()

        # Static reference data.
        self.sectors: dict[str, str] = {}
        self.groups: dict[str, str] = {}
        if instruments is not None and not instruments.empty:
            for r in instruments.itertuples(index=False):
                sym = str(getattr(r, "symbol", "")).upper()
                if not sym:
                    continue
                sector = getattr(r, "sector", None)
                group = getattr(r, "group_name", None)
                self.sectors[sym] = str(sector) if sector is not None and not _isna(sector) else f"sector:{sym}"
                self.groups[sym] = str(group) if group is not None and not _isna(group) else f"group:{sym}"

        # Latest known marks (raw prices) used for exposures and last price.
        self.marks: dict[str, float] = {}
        # Counter for deterministic ids within a broker instance.
        self._seq = 0
        self._events: list[dict[str, Any]] = []

    # ------------------------------------------------------------------ marks
    def set_mark(self, symbol: str, price: float) -> None:
        if price is not None and np.isfinite(price) and price > 0.0:
            self.marks[symbol] = float(price)
            if self.oms.position_qty(symbol) != 0.0:
                self.oms.mark_to_market(symbol, float(price))

    # ------------------------------------------------------------ session start
    def settle_proceeds(self, session_date: date) -> None:
        """Release unsettled proceeds whose settlement date has arrived (T+1)."""
        while self.unsettled_queue and self.unsettled_queue[0][0] <= session_date:
            _, amount = self.unsettled_queue.popleft()
            self.settled_cash += amount

    def credit_unsettled(self, session_date: date, amount: float) -> None:
        """Queue cash (e.g. a dividend) to become settled on the next session."""
        if abs(amount) <= 1e-12:
            return
        self.unsettled_queue.append((self.calendar.next_trading_day(session_date), float(amount)))

    def apply_corporate_action(self, symbol: str, action_type: str, value: float, ex_date: date,
                               ts_utc: datetime, event_id: str | None = None) -> dict[str, Any] | None:
        """Apply one corporate action to open positions (raw execution accounting)."""
        kind = str(action_type).lower()
        sym = str(symbol).upper()
        if kind == "split":
            if self.oms.apply_split(sym, float(value)):
                if sym in self.marks:
                    self.marks[sym] = self.marks[sym] / float(value)
                detail = {"symbol": sym, "action": "split", "ratio": float(value),
                          "qty_after": float(self.oms.position_qty(sym)),
                          "avg_price_after": float(self.oms.position(sym).avg_price)}
            else:
                return None
        elif kind == "dividend":
            amount = float(self.oms.credit_dividend(sym, float(value)))
            if abs(amount) <= 1e-12:
                return None
            # Cash account: dividend cash is unsettled until the next session.
            self.settled_cash -= amount  # credit_dividend added to total cash; hold back until settled
            self.credit_unsettled(ex_date, amount)
            detail = {"symbol": sym, "action": "dividend", "cash_per_share": float(value), "amount": amount}
        else:
            return None
        rec = {
            "event_id": event_id or new_id("CA"),
            "ts_utc": _utc_dt(ts_utc),
            "severity": "info",
            "rule": "CORPORATE_ACTION",
            "symbol": sym,
            "message": f"{kind} applied to open position ({detail})",
            "action": "applied",
            "details_json": _json(detail),
            "mode": self.mode,
            "session_date": ex_date,
        }
        self._events.append(rec)
        return rec

    # ---------------------------------------------------------------- valuation
    def position_notional(self, symbol: str, qty: float | None = None) -> float:
        q = self.oms.position_qty(symbol) if qty is None else float(qty)
        px = self.marks.get(symbol, 0.0)
        return float(q) * float(px)

    def _sector_group_exposure_after(self, symbol: str, signed_delta: float) -> tuple[float, float]:
        """Projected sector and correlated-group gross exposure after the order."""
        sector = self.sectors.get(symbol, f"sector:{symbol}")
        group = self.groups.get(symbol, f"group:{symbol}")
        sector_exp = 0.0
        group_exp = 0.0
        for pos in self.oms.positions():
            sym = str(pos.symbol)
            notional = abs(float(pos.qty) * float(self.marks.get(sym, pos.last_price)))
            if self.sectors.get(sym, f"sector:{sym}") == sector:
                sector_exp += notional
            if self.groups.get(sym, f"group:{sym}") == group:
                group_exp += notional
        cur_qty = float(self.oms.position_qty(symbol))
        px = float(self.marks.get(symbol, 0.0))
        cur_notional = abs(cur_qty * px)
        new_notional = abs((cur_qty + signed_delta) * px)
        return sector_exp - cur_notional + new_notional, group_exp - cur_notional + new_notional

    def account_view(self, symbol: str, signed_delta: float = 0.0) -> cb.AccountView:
        av = cb.AccountView()
        av.equity = float(self.oms.equity())
        av.cash = float(self.oms.cash())
        av.settled_cash = max(0.0, float(self.settled_cash))
        if self.limits.cash_account:
            av.buying_power = av.settled_cash
        else:
            # Margin account: Reg-T style overnight buying power (simplified for backtests).
            av.buying_power = max(0.0, av.settled_cash + 0.5 * max(av.equity, 0.0))
        av.gross_exposure = float(self.oms.gross_exposure())
        av.net_exposure = float(self.oms.net_exposure())
        av.shorting_enabled = bool(self.limits.allow_short_selling and not self.limits.cash_account)
        av.borrow_available = False
        av.borrow_qty = 0.0
        return av

    def market_view(self, symbol: str, snap: MarketSnapshot, signed_delta: float = 0.0) -> cb.MarketView:
        mv = cb.MarketView()
        last = float(snap.last_price) if np.isfinite(snap.last_price) and snap.last_price > 0 else float(snap.bar_open)
        mv.last_price = last
        mv.best_bid = float(snap.bid) if np.isfinite(snap.bid) else 0.0
        mv.best_ask = float(snap.ask) if np.isfinite(snap.ask) else 0.0
        mv.adv = float(snap.adv) if np.isfinite(snap.adv) else 0.0
        mv.quote_age_sec = float(snap.quote_age_sec) if np.isfinite(snap.quote_age_sec) else 1e6
        mv.halted = False
        mv.market_halted = False
        mv.event_blackout = bool(snap.event_blackout)
        mv.spread_check_required = False
        sec_after, grp_after = self._sector_group_exposure_after(symbol, signed_delta)
        mv.sector_exposure_after = sec_after
        mv.group_exposure_after = grp_after
        pos = self.oms.position(symbol)
        mv.symbol_position_qty = float(pos.qty)
        mv.symbol_position_notional = float(pos.qty) * last
        mv.symbol_avg_price = float(pos.avg_price)
        return mv

    # ------------------------------------------------------------------ orders
    def execute(
        self,
        *,
        run_id: str,
        symbol: str,
        side: int,
        qty: float,
        snap: MarketSnapshot,
        strategy: str = "",
        reason: str = "",
        is_entry: bool = True,
        flatten_mode: bool = False,
    ) -> FillOutcome:
        """Run the pre-trade risk check and, if approved, fill at ``snap``."""
        self._seq += 1
        order_id = f"{run_id}-O-{self._seq:06d}"
        fill_id = f"{run_id}-F-{self._seq:06d}"
        now_epoch = snap.fill_ts.timestamp()
        bar_epoch = snap.fill_ts.timestamp()
        is_buy = int(side) == BUY
        signed_delta = float(qty) if is_buy else -float(qty)

        # --- C++ pre-trade risk checks -------------------------------------
        req = cb.OrderCheckRequest()
        req.order_id = order_id
        req.symbol = symbol
        req.side = int(side)
        req.qty = float(qty)
        req.order_type = cb.ORDER_MARKET
        req.limit_price = 0.0
        req.is_entry = bool(is_entry)
        req.flatten_mode = bool(flatten_mode and self.flatten_mode_allowed)
        req.now_sec = now_epoch
        av = self.account_view(symbol, signed_delta)
        mv = self.market_view(symbol, snap, signed_delta)
        res = self.risk.check(req, av, mv)
        violations = [str(v) for v in res.violations]
        adjustments = [str(a) for a in res.adjustments]

        if not res.approved:
            self.oms.create_order(symbol, int(side), cb.ORDER_MARKET, float(qty), 0.0, bar_epoch,
                                  strategy, reason, bool(is_entry), order_id)
            self.oms.reject(order_id, bar_epoch, ",".join(violations) or "REJECTED")
            self._record_risk_event(
                ts_utc=snap.fill_ts, rule=",".join(violations) or "REJECTED", symbol=symbol,
                action="rejected", severity="warning", is_entry=bool(is_entry),
                message=f"order rejected for {symbol}: {', '.join(violations)}",
                details={"order_id": order_id, "side": "BUY" if is_buy else "SELL", "qty": float(qty),
                         "is_entry": bool(is_entry), "adjustments": adjustments},
                session_date=self.calendar.session_date(snap.fill_ts.to_pydatetime()),
            )
            return FillOutcome(
                approved=False, order_id=order_id, status="rejected", symbol=symbol, side=int(side),
                requested_qty=float(qty), violations=violations, adjustments=adjustments,
                is_entry=bool(is_entry), reason=reason, strategy=strategy,
            )

        approved_qty = float(res.adjusted_qty)
        if approved_qty <= 0.0:  # defensive: C++ guarantees > 0 when approved
            violations = ["ZERO_APPROVED_QTY"]
            self.oms.create_order(symbol, int(side), cb.ORDER_MARKET, float(qty), 0.0, bar_epoch,
                                  strategy, reason, bool(is_entry), order_id)
            self.oms.reject(order_id, bar_epoch, ",".join(violations))
            return FillOutcome(
                approved=False, order_id=order_id, status="rejected", symbol=symbol, side=int(side),
                requested_qty=float(qty), violations=violations, adjustments=adjustments,
                is_entry=bool(is_entry), reason=reason, strategy=strategy,
            )

        # --- cost model ------------------------------------------------------
        has_quote = np.isfinite(snap.bid) and np.isfinite(snap.ask) and snap.bid > 0 and snap.ask > 0 and snap.ask >= snap.bid
        est: CostEstimate = self.cost_model.estimate(
            approved_qty,
            int(side),
            reference_price=float(snap.bar_open),
            bid=float(snap.bid) if has_quote else None,
            ask=float(snap.ask) if has_quote else None,
            adv=float(snap.adv) if snap.adv and snap.adv > 0 else None,
            sigma_daily=float(snap.sigma_daily) if np.isfinite(snap.sigma_daily) else 0.0,
            bar_range_pct=float(snap.bar_range_pct) if np.isfinite(snap.bar_range_pct) else 0.0,
            order_type="market",
            liquidity="taker",
            cap=False,
        )
        if self.include_costs:
            price = float(est.execution_price)
            commission = float(est.commission)
            reg_fees = float(est.regulatory_fees)
            implicit = float(est.spread_cost + est.slippage_cost + est.impact_cost)
        else:
            price = float(est.mid)
            commission = 0.0
            reg_fees = 0.0
            implicit = 0.0

        # Residual cash check at the actual fill price/fees (cash accounts can
        # never go negative even if fees push an approved order over the edge).
        debit = approved_qty * price + commission + reg_fees
        if is_buy and self.limits.cash_account and debit > self.settled_cash + 1e-6:
            violations = ["INSUFFICIENT_SETTLED_CASH"]
            self.oms.create_order(symbol, int(side), cb.ORDER_MARKET, approved_qty, 0.0, bar_epoch,
                                  strategy, reason, bool(is_entry), order_id)
            self.oms.reject(order_id, bar_epoch, "INSUFFICIENT_SETTLED_CASH")
            self._record_risk_event(
                ts_utc=snap.fill_ts, rule="INSUFFICIENT_SETTLED_CASH", symbol=symbol,
                action="rejected", severity="warning", is_entry=bool(is_entry),
                message=f"order rejected for {symbol}: fill debit {debit:.2f} exceeds settled cash {self.settled_cash:.2f}",
                details={"order_id": order_id, "debit": debit, "settled_cash": self.settled_cash},
                session_date=self.calendar.session_date(snap.fill_ts.to_pydatetime()),
            )
            return FillOutcome(
                approved=False, order_id=order_id, status="rejected", symbol=symbol, side=int(side),
                requested_qty=float(qty), filled_qty=0.0, violations=violations, adjustments=adjustments,
                is_entry=bool(is_entry), reason=reason, strategy=strategy,
            )

        # --- fill in the C++ OMS -------------------------------------------
        self.oms.create_order(symbol, int(side), cb.ORDER_MARKET, approved_qty, 0.0, bar_epoch,
                              strategy, reason, bool(is_entry), order_id)
        self.oms.mark_pending(order_id, bar_epoch)
        self.oms.mark_submitted(order_id, bar_epoch, order_id)
        ok = self.oms.apply_fill(order_id, approved_qty, price, commission, reg_fees, bar_epoch, "taker", fill_id)
        if not ok:  # pragma: no cover - defensive
            raise RuntimeError(f"OMS refused fill for approved order {order_id}")

        # --- settlement ledger ---------------------------------------------
        session_date = self.calendar.session_date(snap.fill_ts.to_pydatetime())
        if is_buy:
            self.settled_cash -= debit
        else:
            proceeds = approved_qty * price - commission - reg_fees
            self.credit_unsettled(session_date, proceeds)

        # --- audit: adjustments & execution details -------------------------
        if adjustments:
            self._record_risk_event(
                ts_utc=snap.fill_ts, rule=",".join(adjustments), symbol=symbol, action="adjusted",
                severity="info", is_entry=bool(is_entry),
                message=f"order adjusted for {symbol}: requested {float(qty):g}, approved {approved_qty:g}",
                details={"order_id": order_id, "requested_qty": float(qty), "approved_qty": approved_qty,
                         "adjustments": adjustments},
                session_date=session_date,
            )
        return FillOutcome(
            approved=True, order_id=order_id, status="filled", symbol=symbol, side=int(side),
            requested_qty=float(qty), fill_id=fill_id, filled_qty=approved_qty, price=price,
            commission=commission, fees=reg_fees, implicit_cost=implicit, liquidity="taker",
            violations=[], adjustments=adjustments, is_entry=bool(is_entry), reason=reason, strategy=strategy,
        )

    # ------------------------------------------------------------------ events
    def _record_risk_event(self, *, ts_utc: pd.Timestamp, rule: str, symbol: str, action: str, severity: str,
                           is_entry: bool, message: str, details: Mapping[str, Any], session_date: date) -> None:
        self._events.append({
            "event_id": new_id("RSK"),
            "ts_utc": _utc_ts(ts_utc),
            "severity": severity,
            "rule": rule,
            "symbol": symbol,
            "message": message,
            "action": action,
            "details_json": _json(dict(details)),
            "mode": self.mode,
            "session_date": session_date,
        })

    def drain_events(self) -> list[dict[str, Any]]:
        out = self._events
        self._events = []
        return out


# ----------------------------------------------------------------- small helpers
def _isna(v: Any) -> bool:
    try:
        return bool(pd.isna(v))
    except (TypeError, ValueError):
        return False


def _json(obj: Any) -> str:
    import json

    def _default(o: Any):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        if isinstance(o, (pd.Timestamp, datetime)):
            return o.isoformat()
        if isinstance(o, date):
            return o.isoformat()
        return str(o)

    return json.dumps(obj, default=_default, sort_keys=True)


def _utc_dt(ts: Any) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _utc_ts(ts: Any) -> pd.Timestamp:
    return _utc_dt(ts)
