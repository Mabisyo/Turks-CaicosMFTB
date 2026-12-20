"""Live/paper order gateway: risk checks -> C++ OMS -> broker adapter.

This is the single path by which a live or paper order reaches a broker.
Every order is checked by the shared C++ ``RiskEngine`` with limits derived
from ``risk.yaml`` (+ ``live.starter_size`` in LIVE mode) and a risk
controller enforcing the kill switch and stress throttles.  In PAPER mode the
adapter is Alpaca's paper endpoint; in LIVE mode the mode guard must pass.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .. import core_bridge as cb
from ..backtest.broker import build_risk_limits
from ..config import get_path
from ..costs import BUY, SELL
from ..data.store import new_id
from ..events import EventCalendar
from ..monitoring import MonitoringSystem
from ..risk import ModeGuard, ModeError, RiskController, normalize_mode
from ..timeutils import UTC, ExchangeCalendar
from .alpaca import AlpacaBrokerAdapter
from .base import (
    BrokerAccount, BrokerAdapter, BrokerError, BrokerNotConfigured, BrokerOrder,
    BrokerPosition, BrokerQuote,
)
from .ibkr import IBKRBrokerAdapter


@dataclass
class GatewayResult:
    approved: bool
    status: str  # filled | accepted | rejected | error
    order_id: str
    symbol: str
    side: str
    requested_qty: float
    approved_qty: float = 0.0
    filled_qty: float = 0.0
    price: float = 0.0
    violations: list[str] = field(default_factory=list)
    adjustments: list[str] = field(default_factory=list)
    broker_order_id: str = ""
    error: str = ""
    latency_ms: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class LiveExecutionGateway:
    def __init__(
        self,
        cfg: Mapping[str, Any],
        adapter: BrokerAdapter | None = None,
        *,
        mode: str | None = None,
        warehouse: Any | None = None,
        risk_controller: RiskController | None = None,
        monitor: MonitoringSystem | None = None,
        calendar: ExchangeCalendar | None = None,
        now_fn=None,
        event_calendar: EventCalendar | None = None,
        strategy: str = "live",
    ):
        self.cfg = cfg
        self.mode = normalize_mode(mode or cfg.get("mode", "PAPER"))
        self.mode_l = self.mode.lower()
        if self.mode == "BACKTEST":
            raise ModeError("LiveExecutionGateway is for PAPER/LIVE only; use SimBroker/BacktestEngine for BACKTEST")
        self.warehouse = warehouse
        self.calendar = calendar or ExchangeCalendar()
        self.now_fn = now_fn or (lambda: datetime.now(tz=UTC))
        self.strategy = strategy

        guard_cfg = cfg if str(cfg.get("mode", "")).upper() == self.mode else {**dict(cfg), "mode": self.mode}
        self.guard = ModeGuard(guard_cfg)
        self.guard.verify()  # raises ModeError if LIVE prerequisites are not met

        self.limits = build_risk_limits(cfg)
        self.allowed_symbols: list[str] | None = None
        if self.mode == "LIVE":
            self.limits, self.allowed_symbols = self.guard.starter_size(self.limits)
        self.engine = cb.RiskEngine(self.limits)
        self.oms = cb.OrderManager()
        self.risk = risk_controller or RiskController(
            cfg, warehouse=warehouse, mode=self.mode_l, calendar=self.calendar, now_fn=now_fn,
            engine=self.engine, limits=self.limits,
        )
        self.risk.bind_engine(self.engine, limits=self.limits)
        self.monitor = monitor or MonitoringSystem(
            cfg, warehouse=warehouse, now_fn=now_fn, calendar=self.calendar, mode=self.mode_l,
        )
        self.events = event_calendar if event_calendar is not None else self._load_events()
        self.adapter: BrokerAdapter | None = adapter
        if self.adapter is None:
            broker = str((cfg.get("live", {}) or {}).get("broker", "alpaca")).lower()
            if broker == "alpaca":
                self.adapter = AlpacaBrokerAdapter(cfg, paper=(self.mode != "LIVE"))
            elif broker == "ibkr":
                self.adapter = IBKRBrokerAdapter(cfg)
            else:
                raise BrokerNotConfigured(f"unknown broker {broker!r}")

        self.account: BrokerAccount | None = None
        self.marks: dict[str, float] = {}
        self.last_data_ts: datetime | None = None
        self._seq = 0
        self.orders: list[dict[str, Any]] = []
        self.fills: list[dict[str, Any]] = []

    # ------------------------------------------------------------------ setup
    def _load_events(self) -> EventCalendar:
        if self.warehouse is not None:
            try:
                df = getattr(self.warehouse, "sql", self.warehouse).query_df("SELECT * FROM event_calendar")
                if df is not None and not df.empty:
                    return EventCalendar.from_frame(df)
            except Exception:
                pass
        p = get_path(self.cfg, "migrations_dir").parent.parent / "configs" / "events.yaml"
        return EventCalendar.from_yaml(p) if p.exists() else EventCalendar([])

    def connect(self) -> BrokerAccount:
        assert self.adapter is not None
        self.adapter.connect()
        self.monitor.log("INFO", "execution", f"connected to {self.adapter.name}", {"mode": self.mode})
        self.monitor.heartbeat("execution", "ok", {"broker": self.adapter.name, "mode": self.mode}, ts=self._now())
        return self.refresh_account()

    def disconnect(self) -> None:
        if self.adapter is not None:
            try:
                self.adapter.disconnect()
            except Exception:
                pass

    def refresh_account(self) -> BrokerAccount:
        assert self.adapter is not None
        acct = self.adapter.get_account()
        # Account rules come from the broker; never send LIVE orders to a
        # paper account (or paper orders to a live account).
        if self.mode == "LIVE" and acct.account_type != "LIVE":
            raise BrokerError(f"LIVE mode refuses broker account type {acct.account_type!r}")
        if self.mode == "PAPER" and acct.account_type != "PAPER":
            raise BrokerError(f"PAPER mode requires a PAPER account, got {acct.account_type!r}")
        self.account = acct
        for p in acct.positions or []:
            if p.market_price and np.isfinite(p.market_price) and p.market_price > 0:
                self.marks[p.symbol.upper()] = float(p.market_price)
        # keep OMS positions/account in sync only when flat; live fills otherwise tracked by fill apply
        return acct

    # ----------------------------------------------------------------- helpers
    def _now(self) -> datetime:
        t = self.now_fn()
        return t.replace(tzinfo=UTC) if t.tzinfo is None else t.astimezone(UTC)

    def _sql(self):
        if self.warehouse is None:
            return None
        return getattr(self.warehouse, "sql", self.warehouse)

    def _risk_event(self, ts: datetime, rule: str, symbol: str, message: str, action: str,
                    severity: str = "warning", details: Mapping[str, Any] | None = None) -> None:
        sql = self._sql()
        if sql is None:
            return
        rec = {
            "event_id": new_id("RSK"), "ts_utc": ts, "severity": severity, "rule": rule,
            "symbol": symbol, "message": message, "action": action,
            "details_json": json.dumps(dict(details or {}), default=str, sort_keys=True),
            "mode": self.mode_l, "session_date": self.calendar.session_date(ts),
        }
        try:
            sql.upsert_df("risk_events", pd.DataFrame([rec]))
        except Exception:  # pragma: no cover
            pass

    def _position_qty(self, symbol: str) -> float:
        if self.oms.position_qty(symbol) != 0.0:
            return float(self.oms.position_qty(symbol))
        if self.account is not None:
            for p in self.account.positions or []:
                if p.symbol.upper() == symbol.upper():
                    return float(p.qty)
        return 0.0

    def _gross_net(self) -> tuple[float, float]:
        gross = 0.0
        net = 0.0
        for p in (self.account.positions if self.account is not None else []) or []:
            px = float(self.marks.get(p.symbol.upper(), p.market_price or p.avg_price or 0.0))
            notional = float(p.qty) * px
            gross += abs(notional)
            net += notional
        return gross, net

    def _account_view(self, symbol: str, signed_delta: float) -> cb.AccountView:
        acct = self.account or BrokerAccount(account_id="", cash=0.0, settled_cash=0.0, buying_power=0.0)
        av = cb.AccountView()
        av.equity = float(acct.equity or acct.cash)
        av.cash = float(acct.cash)
        av.settled_cash = max(0.0, float(acct.settled_cash if acct.settled_cash is not None else acct.cash))
        av.buying_power = max(0.0, float(acct.buying_power))
        gross, net = self._gross_net()
        av.gross_exposure = gross
        av.net_exposure = net
        av.shorting_enabled = bool(acct.shorting_enabled and self.limits.allow_short_selling
                                   and not self.limits.cash_account)
        av.borrow_available = bool(acct.borrow_available and acct.borrow_qty >= abs(signed_delta))
        av.borrow_qty = float(acct.borrow_qty or 0.0)
        return av

    def _market_view(self, symbol: str, quote: BrokerQuote, signed_delta: float, *,
                     adv: float, halted: bool, market_halted: bool, event_blackout: bool) -> cb.MarketView:
        mv = cb.MarketView()
        now = self._now()
        bid, ask = float(quote.bid), float(quote.ask)
        has_q = np.isfinite(bid) and np.isfinite(ask) and bid > 0 and ask >= bid
        last = float(quote.last) if np.isfinite(quote.last) and quote.last > 0 else (0.5 * (bid + ask) if has_q else 0.0)
        mv.last_price = float(last)
        mv.best_bid = bid if has_q else 0.0
        mv.best_ask = ask if has_q else 0.0
        mv.adv = float(adv or 0.0)
        if quote.ts is not None:
            qts = quote.ts if quote.ts.tzinfo is not None else quote.ts.replace(tzinfo=UTC)
            mv.quote_age_sec = max(0.0, (now - qts.astimezone(UTC)).total_seconds())
        else:
            mv.quote_age_sec = 1e6
        mv.halted = bool(halted)
        mv.market_halted = bool(market_halted)
        mv.event_blackout = bool(event_blackout)
        mv.spread_check_required = False
        cur = self._position_qty(symbol)
        after = cur + float(signed_delta)
        mv.symbol_position_qty = cur
        mv.symbol_position_notional = cur * last
        mv.symbol_avg_price = 0.0
        # No sector/group map is loaded here: treat each symbol as its own
        # sector/group so single-name exposure is still bounded.
        mv.sector_exposure_after = abs(after * last)
        mv.group_exposure_after = abs(after * last)
        return mv

    def _in_blackout(self, ts: datetime) -> bool:
        eb = (self.cfg.get("risk", {}) or {}).get("event_blackout", {}) or {}
        if not bool(eb.get("enabled", True)) or not self.events.events:
            return False
        return self.events.in_blackout(ts, float(eb.get("pre_minutes", 15.0)),
                                       float(eb.get("post_minutes", 30.0))) is not None

    def _persist_order(self, rec: Mapping[str, Any]) -> None:
        sql = self._sql()
        if sql is None:
            return
        try:
            sql.upsert_df("orders", pd.DataFrame([dict(rec)]))
        except Exception:  # pragma: no cover
            pass

    def _persist_fill(self, rec: Mapping[str, Any]) -> None:
        sql = self._sql()
        if sql is None:
            return
        try:
            sql.upsert_df("fills", pd.DataFrame([dict(rec)]))
        except Exception:  # pragma: no cover
            pass

    # ------------------------------------------------------------------ orders
    def submit_order(
        self,
        *,
        symbol: str,
        side: str | int,
        qty: float,
        order_type: str = "market",
        limit_price: float = 0.0,
        is_entry: bool = True,
        flatten_mode: bool = False,
        quote: BrokerQuote | None = None,
        adv: float | None = None,
        strategy: str | None = None,
        reason: str = "",
        event_blackout: bool | None = None,
        halted: bool = False,
        market_halted: bool = False,
        latency_ms: float | None = None,
        persist: bool = True,
    ) -> GatewayResult:
        sym = str(symbol).strip().upper()
        if isinstance(side, str):
            s_up = side.strip().upper()
            side_i = BUY if s_up == "BUY" else SELL if s_up == "SELL" else -1
        else:
            side_i = int(side)
        side_name = "BUY" if side_i == BUY else "SELL" if side_i == SELL else str(side)
        strat = strategy or self.strategy
        now = self._now()
        self._seq += 1
        order_id = f"{self.mode}-{now.strftime('%Y%m%d%H%M%S')}-O-{self._seq:06d}"

        def reject(violations: list[str], *, approved_qty: float = 0.0,
                   adjustments: list[str] | None = None) -> GatewayResult:
            if persist:
                self._risk_event(now, ",".join(violations) or "REJECTED", sym,
                                 f"order rejected for {sym}: {', '.join(violations)}", "rejected",
                                 details={"order_id": order_id, "side": side_name, "qty": float(qty)})
                self._persist_order({
                    "order_id": order_id, "ts_utc": now, "strategy": strat, "symbol": sym, "side": side_name,
                    "order_type": str(order_type).upper(), "qty": float(qty),
                    "limit_price": float(limit_price) if limit_price else None, "tif": "DAY",
                    "status": "REJECTED", "filled_qty": 0.0, "avg_fill_price": None,
                    "broker_order_id": None, "mode": self.mode_l, "reason": reason[:400],
                    "reject_reason": ",".join(violations), "is_entry": bool(is_entry),
                    "updated_at": now, "session_date": self.calendar.session_date(now),
                })
            self.orders.append({"order_id": order_id, "status": "rejected", "violations": violations})
            return GatewayResult(
                approved=False, status="rejected", order_id=order_id, symbol=sym, side=side_name,
                requested_qty=float(qty), approved_qty=approved_qty, violations=violations,
                adjustments=list(adjustments or []),
            )

        if side_i not in (BUY, SELL):
            return reject(["INVALID_SIDE"])
        if qty is None or not np.isfinite(qty) or float(qty) <= 0:
            return reject(["INVALID_QTY"])
        qty = float(qty)
        assert self.adapter is not None

        # LIVE starter-size symbol whitelist.
        if self.allowed_symbols and sym not in self.allowed_symbols:
            res = reject(["STARTER_SYMBOL_NOT_ALLOWED"])
            self.monitor.send_alert("warning", "risk_limit", f"LIVE starter size blocks {sym}: not in {self.allowed_symbols}", ts=now)
            return res

        # Flatten mode is only honoured for risk-reducing orders.
        cur = self._position_qty(sym)
        signed_delta = qty if side_i == BUY else -qty
        reduces = abs(cur + signed_delta) < abs(cur) - 1e-9
        allow_flatten = bool(flatten_mode and not is_entry and reduces)

        # Connectivity/account: a disconnected broker trips the kill switch.
        if not self.adapter.connected:
            self.risk.check_health(
                now, last_data_ts=self.last_data_ts or now, broker_connected=False,
            )
            res = reject(["BROKER_DISCONNECTED"])
            self.monitor.send_alert("critical", "disconnect", f"broker {self.adapter.name} disconnected; order rejected", ts=now)
            return res
        if self.account is None or self.account.account_type != self.mode:
            got = None if self.account is None else self.account.account_type
            res = reject(["ACCOUNT_TYPE_MISMATCH"])
            self.monitor.send_alert("critical", "halt", f"{self.mode} order blocked: broker account type {got!r}", ts=now)
            return res

        # Quote snapshot.
        try:
            if quote is None:
                quote = self.adapter.get_quote(sym)
            if quote.symbol.upper() != sym:
                quote = BrokerQuote(sym, quote.bid, quote.ask, quote.bid_size, quote.ask_size, quote.last, quote.ts)
        except Exception as exc:
            self._risk_event(now, "NO_MARKET_QUOTE", sym, f"quote unavailable for {sym}: {exc}", "rejected")
            self.monitor.send_alert("error", "error", f"quote unavailable for {sym}: {exc}", ts=now)
            return reject(["NO_MARKET_QUOTE"])
        self.last_data_ts = now
        self.monitor.last_data_ts = now
        if np.isfinite(quote.last) and quote.last > 0:
            self.marks[sym] = float(quote.last)

        blackout = self._in_blackout(now) if event_blackout is None else bool(event_blackout)
        adv_val = float(adv) if adv is not None else float(
            getattr(self, "_adv", {}).get(sym, self._default_adv()) if hasattr(self, "_adv") else self._default_adv()
        )
        req = cb.OrderCheckRequest()
        req.order_id = order_id
        req.symbol = sym
        req.side = int(side_i)
        req.qty = qty
        req.order_type = cb.ORDER_LIMIT if str(order_type).lower() == "limit" else cb.ORDER_MARKET
        req.limit_price = float(limit_price or 0.0)
        req.is_entry = bool(is_entry)
        req.flatten_mode = allow_flatten
        req.now_sec = now.timestamp()
        av = self._account_view(sym, signed_delta)
        mv = self._market_view(sym, quote, signed_delta, adv=adv_val, halted=halted,
                               market_halted=market_halted, event_blackout=blackout)
        res = self.engine.check(req, av, mv)
        violations = [str(v) for v in res.violations]
        adjustments = [str(a) for a in res.adjustments]
        if not res.approved:
            out = reject(violations, adjustments=adjustments)
            self.monitor.send_alert("warning", "risk_limit", f"{sym} {side_name} {qty:g} rejected: {', '.join(violations)}", ts=now)
            return out
        approved_qty = float(res.adjusted_qty)
        if approved_qty <= 0:
            out = reject(["ZERO_APPROVED_QTY"], adjustments=adjustments)
            return out

        # Register in the shared OMS then route to the broker.
        self.oms.create_order(sym, int(side_i), cb.ORDER_MARKET if req.order_type == cb.ORDER_MARKET else cb.ORDER_LIMIT,
                              approved_qty, float(limit_price or 0.0), now.timestamp(), strat, reason[:400],
                              bool(is_entry), order_id)
        self.oms.mark_pending(order_id, now.timestamp())
        t0 = time.perf_counter()
        try:
            bo = self.adapter.submit_order(
                symbol=sym, side=side_name, qty=approved_qty,
                order_type="limit" if req.order_type == cb.ORDER_LIMIT else "market",
                limit_price=float(limit_price) if req.order_type == cb.ORDER_LIMIT else None,
                client_order_id=order_id,
            )
            error = ""
        except BrokerError as exc:
            bo = BrokerOrder(client_order_id=order_id, symbol=sym, side=side_name, qty=approved_qty,
                             status="rejected", error=str(exc), ts=now)
            error = str(exc)
        lat = float(latency_ms) if latency_ms is not None else (time.perf_counter() - t0) * 1000.0
        tripped = self.risk.record_latency(lat, ts=now)
        self.monitor.log("INFO", "execution", f"order {order_id} routed to {self.adapter.name}",
                         {"status": bo.status, "latency_ms": lat, "broker_order_id": bo.broker_order_id})
        if tripped:
            self.monitor.send_alert("critical", "kill_switch", f"kill switch tripped on latency {lat:.1f}ms", ts=now)

        if bo.status == "rejected" or error:
            reason_txt = bo.error or error or "BROKER_REJECTED"
            self.oms.reject(order_id, now.timestamp(), reason_txt)
            self.risk.record_reject(ts=now)
            if persist:
                self._risk_event(now, "BROKER_REJECTED", sym, f"broker rejected {order_id}: {reason_txt}",
                                 "rejected", details={"order_id": order_id, "broker_order_id": bo.broker_order_id})
                self._persist_order({
                    "order_id": order_id, "ts_utc": now, "strategy": strat, "symbol": sym, "side": side_name,
                    "order_type": "MARKET" if req.order_type == cb.ORDER_MARKET else "LIMIT",
                    "qty": approved_qty, "limit_price": float(limit_price) if limit_price else None,
                    "tif": "DAY", "status": "REJECTED", "filled_qty": 0.0, "avg_fill_price": None,
                    "broker_order_id": bo.broker_order_id or None, "mode": self.mode_l, "reason": reason[:400],
                    "reject_reason": reason_txt, "is_entry": bool(is_entry), "updated_at": now,
                    "session_date": self.calendar.session_date(now),
                })
            self.monitor.send_alert("error", "error", f"broker rejected {sym} {side_name} {approved_qty:g}: {reason_txt}", ts=now)
            self.orders.append({"order_id": order_id, "status": "rejected", "violations": [reason_txt]})
            return GatewayResult(
                approved=False, status="rejected", order_id=order_id, symbol=sym, side=side_name,
                requested_qty=qty, approved_qty=approved_qty, violations=[reason_txt],
                adjustments=adjustments, broker_order_id=bo.broker_order_id, error=reason_txt, latency_ms=lat,
            )

        self.oms.mark_submitted(order_id, now.timestamp(), bo.broker_order_id or order_id)
        status = str(bo.status or "accepted").lower()
        filled = float(bo.filled_qty or 0.0)
        price = float(bo.avg_fill_price or 0.0)
        if filled > 0 and price > 0:
            fill_id = new_id("F")
            ok = self.oms.apply_fill(order_id, filled, price, 0.0, 0.0, now.timestamp(), "taker", fill_id)
            if not ok and filled < approved_qty:
                filled = 0.0
            if filled > 0:
                sess = self.calendar.session_date(now)
                if persist:
                    self._persist_fill({
                        "fill_id": fill_id, "order_id": order_id, "ts_utc": now, "symbol": sym,
                        "side": side_name, "qty": filled, "price": price, "commission": 0.0, "fees": 0.0,
                        "slippage": 0.0, "liquidity": "taker", "strategy": strat, "mode": self.mode_l,
                        "session_date": sess,
                    })
                self.fills.append({"fill_id": fill_id, "order_id": order_id, "symbol": sym, "side": side_name,
                                   "qty": filled, "price": price, "ts": now})
                self.monitor.on_trade({"symbol": sym, "side": side_name, "qty": filled, "price": price,
                                       "order_id": order_id, "pnl": None, "strategy": strat}, ts=now)
                if self.account is not None:
                    # reflect the fill in cached account positions for subsequent checks
                    self._apply_account_fill(sym, side_i, filled, price)
                status = "filled" if filled >= approved_qty - 1e-9 else "partially_filled"

        if persist:
            self._persist_order({
                "order_id": order_id, "ts_utc": now, "strategy": strat, "symbol": sym, "side": side_name,
                "order_type": "MARKET" if req.order_type == cb.ORDER_MARKET else "LIMIT",
                "qty": approved_qty, "limit_price": float(limit_price) if limit_price else None,
                "tif": "DAY", "status": "FILLED" if filled >= approved_qty - 1e-9 and filled > 0 else status.upper(),
                "filled_qty": filled, "avg_fill_price": price if filled > 0 else None,
                "broker_order_id": bo.broker_order_id or None, "mode": self.mode_l, "reason": reason[:400],
                "reject_reason": None, "is_entry": bool(is_entry), "updated_at": now,
                "session_date": self.calendar.session_date(now),
            })
        self.orders.append({"order_id": order_id, "status": status, "broker_order_id": bo.broker_order_id})
        return GatewayResult(
            approved=True, status=status, order_id=order_id, symbol=sym, side=side_name,
            requested_qty=qty, approved_qty=approved_qty, filled_qty=filled,
            price=price, violations=[], adjustments=adjustments, broker_order_id=bo.broker_order_id,
            latency_ms=lat,
        )

    def _default_adv(self) -> float:
        # If the adapter/feed supplies ADV, set ``gateway._adv[symbol]`` before submitting.
        try:
            return float(getattr(self, "_adv_default", 0.0))
        except Exception:
            return 0.0

    def set_adv(self, symbol: str, adv: float) -> None:
        if not hasattr(self, "_adv"):
            self._adv: dict[str, float] = {}
        self._adv[str(symbol).upper()] = float(adv)

    def set_adv_default(self, adv: float) -> None:
        self._adv_default = float(adv)

    def _apply_account_fill(self, symbol: str, side_i: int, qty: float, price: float) -> None:
        acct = self.account
        if acct is None:
            return
        notional = qty * price
        if side_i == BUY:
            acct.cash -= notional
            acct.settled_cash -= notional
        else:
            acct.cash += notional
        acct.buying_power = max(0.0, acct.buying_power - (notional if side_i == BUY else -notional))
        for p in acct.positions:
            if p.symbol.upper() == symbol.upper():
                new_qty = p.qty + (qty if side_i == BUY else -qty)
                if abs(new_qty) < 1e-9:
                    acct.positions.remove(p)
                else:
                    p.qty = new_qty
                break
        else:
            acct.positions.append(BrokerPosition(symbol=symbol, qty=qty if side_i == BUY else -qty,
                                                 avg_price=price, market_price=price))

    # ------------------------------------------------------------------ flatten
    def emergency_flatten(self, symbols: list[str] | None = None) -> list[GatewayResult]:
        """Liquidate open positions with risk-reducing flatten orders."""
        out: list[GatewayResult] = []
        positions = list(self.account.positions) if self.account is not None else []
        for p in positions:
            sym = p.symbol.upper()
            if symbols and sym not in {s.upper() for s in symbols}:
                continue
            if abs(p.qty) < 1e-9:
                continue
            side = "SELL" if p.qty > 0 else "BUY"
            try:
                q = self.adapter.get_quote(sym) if self.adapter is not None else None
            except Exception:
                q = None
            out.append(self.submit_order(
                symbol=sym, side=side, qty=abs(float(p.qty)), is_entry=False, flatten_mode=True,
                quote=q, strategy=self.strategy, reason="emergency_flatten", persist=True,
            ))
        return out

    def status(self) -> dict[str, Any]:
        return {
            "mode": self.mode, "broker": self.adapter.name if self.adapter else None,
            "connected": bool(self.adapter.connected) if self.adapter else False,
            "allowed_symbols": self.allowed_symbols,
            "account_type": self.account.account_type if self.account else None,
            "equity": float(self.account.equity) if self.account else None,
            "risk": self.risk.status(),
        }


__all__ = ["GatewayResult", "LiveExecutionGateway"]
