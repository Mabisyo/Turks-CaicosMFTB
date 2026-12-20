"""Alpaca Markets broker adapter (paper and live REST v2).

Credentials are read from ``APCA_API_KEY_ID`` / ``APCA_API_SECRET_KEY`` (never
YAML).  ``paper=True`` targets ``paper-api.alpaca.markets``; live targets
``api.alpaca.markets``.  The HTTP client is injectable so tests run offline.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any, Mapping

from .base import (
    BrokerAccount, BrokerAdapter, BrokerError, BrokerNotConfigured, BrokerOrder,
    BrokerPosition, BrokerQuote,
)

UTC = timezone.utc


def _f(v: Any, default: float = 0.0) -> float:
    try:
        if v is None or v == "":
            return default
        return float(v)
    except (TypeError, ValueError):
        return default


def _ts(v: Any) -> datetime | None:
    if not v:
        return None
    try:
        s = str(v).replace("Z", "+00:00")
        d = datetime.fromisoformat(s)
        return d.replace(tzinfo=UTC) if d.tzinfo is None else d.astimezone(UTC)
    except Exception:
        return None


class AlpacaBrokerAdapter(BrokerAdapter):
    name = "alpaca"

    def __init__(
        self,
        cfg: Mapping[str, Any],
        *,
        paper: bool = True,
        session: Any | None = None,
        api_key: str | None = None,
        api_secret: str | None = None,
        base_url: str | None = None,
        data_base_url: str | None = None,
        feed: str | None = None,
    ):
        super().__init__()
        self.cfg = cfg
        acfg = dict((cfg.get("live", {}) or {}).get("alpaca", {}) or {})
        self.api_key = api_key if api_key is not None else os.environ.get("APCA_API_KEY_ID", "")
        self.api_secret = api_secret if api_secret is not None else os.environ.get("APCA_API_SECRET_KEY", "")
        if base_url is None:
            key = "paper_endpoint" if paper else "live_endpoint"
            base_url = acfg.get(key) or ("https://paper-api.alpaca.markets" if paper else "https://api.alpaca.markets")
        self.base_url = str(base_url).rstrip("/")
        self.data_base_url = str(data_base_url or acfg.get("data_base_url") or "https://data.alpaca.markets").rstrip("/")
        self.feed = feed or acfg.get("feed") or "iex"
        self.paper = bool(paper)
        self._session = session
        self._session_owned = session is None

    # ---------------------------------------------------------------- transport
    def _get_session(self):
        if self._session is None:
            import requests

            self._session = requests.Session()
            self._session_owned = True
            self._session.headers.update({
                "APCA-API-KEY-ID": self.api_key,
                "APCA-API-SECRET-KEY": self.api_secret,
                "Accept": "application/json",
            })
        return self._session

    def _request(self, method: str, path: str, *, params: dict | None = None, json_body: dict | None = None,
                 data_api: bool = False) -> Any:
        if not self.api_key or not self.api_secret:
            raise BrokerNotConfigured("Alpaca credentials missing: set APCA_API_KEY_ID and APCA_API_SECRET_KEY")
        sess = self._get_session()
        base = self.data_base_url if data_api else self.base_url
        url = base + path
        try:
            resp = sess.request(method, url, params=params, json=json_body, timeout=10)
        except Exception as exc:
            raise BrokerError(f"Alpaca request failed: {type(exc).__name__}: {exc}") from exc
        status = int(getattr(resp, "status_code", 0))
        if status >= 400:
            text = getattr(resp, "text", "")
            raise BrokerError(f"Alpaca HTTP {status} on {method} {path}: {text[:300]}")
        self.last_message_ts = datetime.now(tz=UTC)
        try:
            return resp.json()
        except Exception:
            return None

    # ----------------------------------------------------------------- lifecycle
    def connect(self) -> None:
        acct = self._request("GET", "/v2/account")
        if not isinstance(acct, Mapping) or not acct.get("account_number"):
            raise BrokerError("Alpaca account response invalid")
        self._connected = True

    def disconnect(self) -> None:
        if self._session is not None and self._session_owned and hasattr(self._session, "close"):
            try:
                self._session.close()
            except Exception:
                pass
        self._connected = False

    # ------------------------------------------------------------------- reads
    @staticmethod
    def _parse_account(data: Mapping[str, Any]) -> BrokerAccount:
        account_number = str(data.get("account_number") or "")
        raw_status = str(data.get("status") or "").upper()
        # Alpaca paper keys use account numbers starting with PA; live with a digit.
        is_paper = account_number.upper().startswith("PA")
        cash = _f(data.get("cash"))
        equity = _f(data.get("equity"), cash)
        buying_power = _f(data.get("buying_power"), cash)
        multiplier = _f(data.get("multiplier"), 1.0)
        cash_account = raw_status == "ACTIVE" and multiplier <= 1.0
        settled = cash if cash_account else buying_power
        return BrokerAccount(
            account_id=account_number,
            account_type="PAPER" if is_paper else "LIVE",
            cash=cash,
            settled_cash=settled,
            buying_power=buying_power,
            equity=equity,
            shorting_enabled=bool(data.get("shorting_enabled", False)),
            borrow_available=False,
            borrow_qty=0.0,
            day_trades_used=int(_f(data.get("daytrade_count"), 0)),
            day_trade_limit=int(_f(data.get("day_trade_limit"), 3)),
            pdt_flag=bool(_f(data.get("daytrade_count"), 0) >= _f(data.get("day_trade_limit"), 3)),
            raw=dict(data),
        )

    def get_account(self) -> BrokerAccount:
        data = self._request("GET", "/v2/account")
        if not isinstance(data, Mapping):
            raise BrokerError("Alpaca account response invalid")
        acct = self._parse_account(data)
        try:
            acct.positions = self.get_positions()
        except BrokerError:
            acct.positions = []
        return acct

    def get_positions(self) -> list[BrokerPosition]:
        data = self._request("GET", "/v2/positions") or []
        out: list[BrokerPosition] = []
        for p in data:
            out.append(BrokerPosition(
                symbol=str(p.get("symbol", "")).upper(),
                qty=_f(p.get("qty")),
                avg_price=_f(p.get("avg_entry_price")),
                market_price=_f(p.get("current_price")),
            ))
        return out

    def get_quote(self, symbol: str) -> BrokerQuote:
        sym = str(symbol).upper()
        data = self._request(
            "GET", f"/v2/stocks/{sym}/quotes/latest", params={"feed": self.feed}, data_api=True,
        ) or {}
        q = data.get("quote") if isinstance(data, Mapping) else None
        if not isinstance(q, Mapping):
            raise BrokerError(f"no quote for {sym}")
        return BrokerQuote(
            symbol=sym, bid=_f(q.get("bp")), ask=_f(q.get("ap")), bid_size=_f(q.get("bs")),
            ask_size=_f(q.get("as")), last=_f(q.get("bp")) if q.get("bp") else float("nan"),
            ts=_ts(q.get("t")),
        )

    # ------------------------------------------------------------------ orders
    def submit_order(
        self, *, symbol: str, side: str, qty: float, order_type: str = "market",
        limit_price: float | None = None, client_order_id: str = "",
    ) -> BrokerOrder:
        sym = str(symbol).upper()
        s = str(side).strip().lower()
        if s not in ("buy", "sell"):
            raise BrokerError(f"invalid side {side!r}")
        body: dict[str, Any] = {
            "symbol": sym, "qty": str(float(qty)), "side": s,
            "type": "limit" if str(order_type).lower() == "limit" else "market",
            "time_in_force": "day",
        }
        if client_order_id:
            body["client_order_id"] = str(client_order_id)
        if body["type"] == "limit":
            body["limit_price"] = str(float(limit_price or 0.0))
        try:
            data = self._request("POST", "/v2/orders", json_body=body) or {}
        except BrokerError as exc:
            return BrokerOrder(
                client_order_id=client_order_id, symbol=sym, side=s.upper(), qty=float(qty),
                order_type=body["type"], limit_price=limit_price, status="rejected", error=str(exc),
                ts=datetime.now(tz=UTC),
            )
        status_raw = str(data.get("status", "accepted")).lower()
        mapped = {
            "new": "accepted", "accepted": "accepted", "pending_new": "accepted",
            "partially_filled": "partially_filled", "filled": "filled",
            "rejected": "rejected", "canceled": "canceled", "expired": "expired",
        }.get(status_raw, status_raw)
        return BrokerOrder(
            client_order_id=str(data.get("client_order_id") or client_order_id),
            symbol=str(data.get("symbol") or sym).upper(),
            side=str(data.get("side") or s).upper(),
            qty=_f(data.get("qty"), float(qty)),
            order_type=str(data.get("type") or body["type"]),
            limit_price=_f(data.get("limit_price")) if data.get("limit_price") is not None else limit_price,
            status=mapped,
            filled_qty=_f(data.get("filled_qty")),
            avg_fill_price=_f(data.get("filled_avg_price")),
            broker_order_id=str(data.get("id") or ""),
            ts=_ts(data.get("submitted_at")) or _ts(data.get("created_at")) or datetime.now(tz=UTC),
        )

    def cancel_order(self, broker_order_id: str) -> bool:
        try:
            self._request("DELETE", f"/v2/orders/{broker_order_id}")
            return True
        except BrokerError:
            return False


__all__ = ["AlpacaBrokerAdapter"]
