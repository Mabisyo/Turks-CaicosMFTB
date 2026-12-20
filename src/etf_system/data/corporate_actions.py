"""Corporate-action handling for ETFs: splits, cash distributions, ex-date
modelling and split/dividend back-adjustment.

Research uses split- and dividend-adjusted bars (``is_adjusted=True``), which
are produced by :func:`adjust_bars` from raw bars plus the corporate-action
table. Execution always uses raw bars (``is_adjusted=False``) together with the
action calendar so that splits change order quantities and dividends are
credited to long positions / charged to shorts on the ex-date.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from ..timeutils import ExchangeCalendar

SPLIT = "split"
DIVIDEND = "dividend"
SPINOFF = "spinoff"
MERGER = "merger"


@dataclass(frozen=True)
class CorporateAction:
    """A single corporate action.

    For ``split`` events ``value`` is the ratio of new shares to old shares
    (a 2-for-1 split has ``value == 2.0``). For ``dividend`` events ``value``
    is the cash amount per share.
    """

    symbol: str
    ex_date: date
    action_type: str
    value: float
    dividend_type: str | None = None
    currency: str = "USD"
    record_date: date | None = None
    pay_date: date | None = None
    source: str = "seed"

    def __post_init__(self) -> None:
        if self.action_type not in (SPLIT, DIVIDEND, SPINOFF, MERGER):
            raise ValueError(f"unsupported action_type: {self.action_type}")
        if not np.isfinite(self.value) or self.value <= 0:
            raise ValueError("corporate action value must be positive")
        if isinstance(self.ex_date, datetime):
            object.__setattr__(self, "ex_date", self.ex_date.date())


def actions_to_frame(actions: Iterable[CorporateAction]) -> pd.DataFrame:
    rows = []
    for a in actions:
        rows.append(
            {
                "symbol": a.symbol,
                "ex_date": a.ex_date,
                "action_type": a.action_type,
                "value": float(a.value),
                "dividend_type": a.dividend_type,
                "currency": a.currency,
                "record_date": a.record_date,
                "pay_date": a.pay_date,
                "source": a.source,
                "raw_json": None,
            }
        )
    return pd.DataFrame(rows, columns=[
        "symbol", "ex_date", "action_type", "value", "dividend_type", "currency",
        "record_date", "pay_date", "source", "raw_json",
    ])


def frame_to_actions(df: pd.DataFrame) -> list[CorporateAction]:
    out: list[CorporateAction] = []
    if df is None or df.empty:
        return out
    for r in df.itertuples(index=False):
        ex = r.ex_date
        if isinstance(ex, (pd.Timestamp, datetime)):
            ex = ex.date()
        out.append(
            CorporateAction(
                symbol=str(r.symbol),
                ex_date=ex,
                action_type=str(r.action_type),
                value=float(r.value),
                dividend_type=getattr(r, "dividend_type", None),
                currency=getattr(r, "currency", "USD") or "USD",
                source=getattr(r, "source", "seed") or "seed",
            )
        )
    return out


def raw_multiplier(action: CorporateAction, prev_close: float | None) -> float:
    """How much the *raw* price drops across the ex-date (1.0 = no drop).

    A 2:1 split multiplies prices after the ex-date by 0.5. A cash dividend
    reduces the price by ``value`` relative to the previous close.
    """
    if action.action_type == SPLIT:
        return 1.0 / action.value
    if action.action_type == DIVIDEND:
        if prev_close is None or prev_close <= 0:
            return 1.0
        return max(0.0, 1.0 - action.value / prev_close)
    return 1.0


def compute_adjustment_factors(
    session_dates: Sequence[date],
    raw_close: Sequence[float],
    actions: Iterable[CorporateAction],
) -> np.ndarray:
    """Back-adjustment factor per bar such that ``adjusted = raw * factor``.

    ``session_dates`` must be sorted ascending for one symbol. For each action
    the factor applies to all bars strictly before the ex-date, matching the
    standard CRSP-style back-adjustment where the most recent raw prices are
    left untouched.
    """
    dates = np.asarray(session_dates)
    closes = np.asarray(raw_close, dtype=float)
    factor = np.ones(len(closes), dtype=float)
    ordered = sorted((a for a in actions if a.action_type in (SPLIT, DIVIDEND)), key=lambda a: a.ex_date, reverse=True)
    for action in ordered:
        idx = int(np.searchsorted(dates, action.ex_date, side="left"))
        if idx <= 0:
            continue
        if action.action_type == SPLIT:
            m = 1.0 / action.value
        else:
            prev_close = closes[idx - 1]
            if not np.isfinite(prev_close) or prev_close <= 0:
                continue
            m = max(0.0, 1.0 - action.value / prev_close)
        factor[:idx] *= m
    return factor


def adjust_bars(raw: pd.DataFrame, actions: Iterable[CorporateAction]) -> pd.DataFrame:
    """Return split- and dividend-adjusted bars from raw bars.

    Expects columns ``symbol, ts_utc, session_date, open, high, low, close,
    volume, vwap, is_adjusted``. Volume is divided by the same factor so that
    dollar volume is preserved. Output rows have ``is_adjusted=True`` and an
    ``adj_factor`` column.
    """
    if raw.empty:
        return raw.copy()
    actions_by_symbol: dict[str, list[CorporateAction]] = {}
    for a in actions:
        actions_by_symbol.setdefault(a.symbol, []).append(a)
    parts: list[pd.DataFrame] = []
    for symbol, g in raw.groupby("symbol", sort=False):
        g = g.sort_values("ts_utc").reset_index(drop=True)
        dates = list(g["session_date"])
        # session_date may be datetime.date or Timestamp
        dates = [d.date() if isinstance(d, (datetime, pd.Timestamp)) else d for d in dates]
        factor = compute_adjustment_factors(dates, g["close"].to_numpy(dtype=float), actions_by_symbol.get(symbol, []))
        out = g.copy()
        for col in ("open", "high", "low", "close", "vwap"):
            if col in out.columns:
                out[col] = out[col].astype(float) * factor
        out["volume"] = out["volume"].astype(float) / np.where(factor > 0, factor, 1.0)
        out["adj_factor"] = factor
        out["is_adjusted"] = True
        parts.append(out)
    return pd.concat(parts, ignore_index=True) if parts else raw.iloc[0:0].copy()


class CorporateActionCalendar:
    """Point-in-time view of corporate actions for research and execution."""

    def __init__(self, actions: Iterable[CorporateAction], calendar: ExchangeCalendar | None = None):
        self.actions: list[CorporateAction] = sorted(actions, key=lambda a: (a.ex_date, a.symbol))
        self.calendar = calendar or ExchangeCalendar()
        self._by_symbol: dict[str, list[CorporateAction]] = {}
        for a in self.actions:
            self._by_symbol.setdefault(a.symbol, []).append(a)

    def for_symbol(self, symbol: str) -> list[CorporateAction]:
        return list(self._by_symbol.get(symbol, []))

    def actions_on(self, d: date, symbol: str | None = None) -> list[CorporateAction]:
        out = []
        for a in self._by_symbol.get(symbol, []) if symbol else self.actions:
            if a.ex_date == d:
                out.append(a)
        return out

    def next_action(self, symbol: str, after: date, action_type: str | None = None) -> CorporateAction | None:
        for a in self._by_symbol.get(symbol, []):
            if a.ex_date > after and (action_type is None or a.action_type == action_type):
                return a
        return None

    def is_ex_dividend_day(self, symbol: str, d: date) -> bool:
        return any(a.action_type == DIVIDEND and a.ex_date == d for a in self._by_symbol.get(symbol, []))

    def days_to_next_ex_date(self, symbol: str, d: date) -> int | None:
        """Trading days until the next corporate action ex-date (None if none)."""
        nxt = self.next_action(symbol, d)
        if nxt is None:
            return None
        days = self.calendar.trading_days(d + timedelta(days=1), nxt.ex_date)
        return len(days)

    def split_on(self, symbol: str, d: date) -> CorporateAction | None:
        for a in self._by_symbol.get(symbol, []):
            if a.action_type == SPLIT and a.ex_date == d:
                return a
        return None

    def dividend_cash(self, positions: Mapping[str, float], d: date) -> float:
        """Net dividend cash for positions held into the ex-date ``d``.

        Longs receive the distribution, shorts pay it. Positions must be the
        quantities held at the close of the day *before* the ex-date.
        """
        total = 0.0
        for a in self.actions_on(d):
            if a.action_type == DIVIDEND and a.symbol in positions:
                total += positions[a.symbol] * a.value
        return total

    def split_position_adjustment(self, symbol: str, qty: float, price: float, d: date) -> tuple[float, float]:
        """Adjust ``(qty, avg_price)`` for a split with ex-date ``d``.

        A 2:1 split doubles share count and halves the average cost.
        """
        action = self.split_on(symbol, d)
        if action is None:
            return qty, price
        return qty * action.value, price / action.value

    def should_flatten_before_ex_dividend(
        self, symbol: str, d: date, qty: float, expected_edge_bps: float, borrow_fee_annual: float = 0.03
    ) -> bool:
        """Execution helper: avoid holding a short through an ex-dividend date
        unless the expected edge clearly exceeds the dividend obligation.

        Shorts must pay the distribution; longs receive it. The check only
        triggers for shorts (qty < 0) on the session before an ex-date.
        """
        if qty >= 0:
            return False
        nxt = self.next_action(symbol, d, DIVIDEND)
        if nxt is None:
            return False
        days = self.calendar.trading_days(d + timedelta(days=1), nxt.ex_date)
        if len(days) != 1:
            return False
        # Dividend as bps of a nominal price is unknown here, so compare against
        # the caller-provided edge threshold: require edge > borrow cost + buffer.
        return expected_edge_bps < (borrow_fee_annual * 10000 / 252 + 5.0)
