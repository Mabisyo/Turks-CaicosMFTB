"""Interactive Brokers adapter configuration/stub.

IBKR TWS / Gateway connectivity needs the proprietary ``ibapi`` (or
``ib_insync``) package and a running, authenticated gateway, neither of which
is available in offline development.  This module validates the configured
endpoint and raises a clear ``BrokerNotConfigured`` when the client library is
missing, rather than pretending to trade.
"""

from __future__ import annotations

import importlib
from typing import Any, Mapping

from .base import BrokerAdapter, BrokerNotConfigured, BrokerPosition, BrokerAccount, BrokerQuote, BrokerOrder


class IBKRBrokerAdapter(BrokerAdapter):
    name = "ibkr"

    def __init__(self, cfg: Mapping[str, Any]):
        super().__init__()
        self.cfg = cfg
        icfg = dict((cfg.get("live", {}) or {}).get("ibkr", {}) or {})
        self.host = str(icfg.get("host", "127.0.0.1"))
        self.port = int(icfg.get("port", 7497))
        self.client_id = int(icfg.get("client_id", 1))
        self.account = str(icfg.get("account", "") or "")
        self._client = None

    def connect(self) -> None:
        try:
            importlib.import_module("ibapi")
        except ImportError as exc:
            raise BrokerNotConfigured(
                "IBKR adapter requires the 'ibapi' package and a running TWS/Gateway at "
                f"{self.host}:{self.port}; install ibapi (Interactive Brokers) and retry"
            ) from exc
        raise BrokerNotConfigured(
            "IBKR live order routing is not enabled in this build; use the alpaca adapter "
            "or add an ibapi client implementation"
        )

    def get_account(self) -> BrokerAccount:
        raise BrokerNotConfigured("IBKR adapter is not connected")

    def get_positions(self) -> list[BrokerPosition]:
        raise BrokerNotConfigured("IBKR adapter is not connected")

    def get_quote(self, symbol: str) -> BrokerQuote:
        raise BrokerNotConfigured("IBKR adapter is not connected")

    def submit_order(self, *, symbol: str, side: str, qty: float, order_type: str = "market",
                     limit_price: float | None = None, client_order_id: str = "") -> BrokerOrder:
        raise BrokerNotConfigured("IBKR adapter is not connected")


__all__ = ["IBKRBrokerAdapter"]
