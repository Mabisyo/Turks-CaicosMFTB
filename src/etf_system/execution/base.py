"""Broker adapter interface shared by paper and live execution.

Adapters only translate broker REST/stream responses into canonical dataclasses.
Every order still passes through the shared C++ risk engine in
``execution.gateway`` before an adapter's ``submit_order`` is called.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


class BrokerError(RuntimeError):
    pass


class BrokerNotConfigured(BrokerError):
    pass


@dataclass
class BrokerPosition:
    symbol: str
    qty: float
    avg_price: float = 0.0
    market_price: float = 0.0


@dataclass
class BrokerAccount:
    account_id: str
    account_type: str = "PAPER"
    cash: float = 0.0
    settled_cash: float = 0.0
    buying_power: float = 0.0
    equity: float = 0.0
    shorting_enabled: bool = False
    borrow_available: bool = False
    borrow_qty: float = 0.0
    day_trades_used: int = 0
    day_trade_limit: int = 3
    pdt_flag: bool = False
    positions: list[BrokerPosition] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class BrokerQuote:
    symbol: str
    bid: float
    ask: float
    bid_size: float = 0.0
    ask_size: float = 0.0
    last: float = float("nan")
    ts: datetime | None = None


@dataclass
class BrokerOrder:
    client_order_id: str
    symbol: str
    side: str  # BUY | SELL
    qty: float
    order_type: str = "market"
    limit_price: float | None = None
    status: str = "new"  # new | accepted | filled | partially_filled | rejected | canceled | expired
    filled_qty: float = 0.0
    avg_fill_price: float = 0.0
    broker_order_id: str = ""
    error: str = ""
    ts: datetime | None = None

    @property
    def is_terminal(self) -> bool:
        return self.status in ("filled", "rejected", "canceled", "expired")


class BrokerAdapter(ABC):
    """Minimal broker interface used by ``LiveExecutionGateway``."""

    name: str = "broker"

    def __init__(self) -> None:
        super().__init__()
        self._connected = False
        self.last_message_ts: datetime | None = None

    @property
    def connected(self) -> bool:
        return self._connected

    @abstractmethod
    def connect(self) -> None: ...

    def disconnect(self) -> None:
        self._connected = False

    @abstractmethod
    def get_account(self) -> BrokerAccount: ...

    @abstractmethod
    def get_positions(self) -> list[BrokerPosition]: ...

    @abstractmethod
    def get_quote(self, symbol: str) -> BrokerQuote: ...

    @abstractmethod
    def submit_order(
        self, *, symbol: str, side: str, qty: float, order_type: str = "market",
        limit_price: float | None = None, client_order_id: str = "",
    ) -> BrokerOrder: ...

    def cancel_order(self, broker_order_id: str) -> bool:  # pragma: no cover - optional
        return False

    def get_order(self, broker_order_id: str) -> BrokerOrder:  # pragma: no cover - optional
        raise NotImplementedError


def _now() -> datetime:
    return datetime.now(tz=timezone.utc)


__all__ = [
    "BrokerError", "BrokerNotConfigured", "BrokerPosition", "BrokerAccount", "BrokerQuote",
    "BrokerOrder", "BrokerAdapter",
]
