"""US equity-market calendar and exchange-time utilities.

All timestamps persisted in the warehouse are UTC (``TIMESTAMP WITH TIME ZONE``)
and every session decision is made on ``America/New_York`` wall-clock time via
``zoneinfo`` so daylight-saving transitions are handled by the IANA database.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from enum import Enum
from typing import Iterable, Optional
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
UTC = timezone.utc

REGULAR_OPEN = time(9, 30)
REGULAR_CLOSE = time(16, 0)
EARLY_CLOSE = time(13, 0)
PREMARKET_OPEN = time(4, 0)
AFTERHOURS_CLOSE = time(20, 0)


class SessionPhase(str, Enum):
    CLOSED = "closed"
    PREMARKET = "premarket"
    OPENING_AUCTION = "opening_auction"
    REGULAR = "regular"
    CLOSING_AUCTION = "closing_auction"
    AFTER_HOURS = "after_hours"


def _easter_sunday(year: int) -> date:
    """Anonymous Gregorian algorithm."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """n-th (1-based) ``weekday`` (Monday=0) of a month."""
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    if month == 12:
        last = date(year + 1, 1, 1) - timedelta(days=1)
    else:
        last = date(year, month + 1, 1) - timedelta(days=1)
    offset = (last.weekday() - weekday) % 7
    return last - timedelta(days=offset)


def _observed(d: date, saturday_to_friday: bool = True) -> date:
    """Observed weekday for a fixed-date holiday (NYSE convention)."""
    if d.weekday() == 5:  # Saturday
        return d - timedelta(days=1) if saturday_to_friday else d
    if d.weekday() == 6:  # Sunday
        return d + timedelta(days=1)
    return d


def nyse_holidays(year: int) -> set[date]:
    """NYSE full-day holidays for ``year``.

    New Year's Day falling on a Saturday is not observed (the market is open on
    Dec 31); all other fixed holidays roll to the adjacent weekday. Special
    one-off closures (e.g. national days of mourning) can be added through
    ``extra_holidays`` on :class:`ExchangeCalendar`.
    """
    holidays: set[date] = set()
    # New Year's Day
    nyd = date(year, 1, 1)
    if nyd.weekday() == 6:
        holidays.add(date(year, 1, 2))
    elif nyd.weekday() < 5:
        holidays.add(nyd)
    holidays.add(_nth_weekday(year, 1, 0, 3))           # MLK Day
    holidays.add(_nth_weekday(year, 2, 0, 3))           # Presidents' Day
    holidays.add(_easter_sunday(year) - timedelta(days=2))  # Good Friday
    holidays.add(_last_weekday(year, 5, 0))             # Memorial Day
    if year >= 2022:
        holidays.add(_observed(date(year, 6, 19)))      # Juneteenth
    holidays.add(_observed(date(year, 7, 4)))           # Independence Day
    holidays.add(_nth_weekday(year, 9, 0, 1))           # Labor Day
    holidays.add(_nth_weekday(year, 11, 3, 4))          # Thanksgiving
    holidays.add(_observed(date(year, 12, 25)))         # Christmas
    return holidays


def nyse_early_closes(year: int) -> set[date]:
    """NYSE 1:00 PM ET early-close days for ``year``."""
    holidays = nyse_holidays(year)
    early: set[date] = set()
    # Day after Thanksgiving
    early.add(_nth_weekday(year, 11, 3, 4) + timedelta(days=1))
    # July 3 when it is a weekday, July 4 is a weekday, and July 3 is not the
    # observed holiday itself.
    jul3 = date(year, 7, 3)
    if jul3.weekday() < 5 and jul3 not in holidays and date(year, 7, 4).weekday() < 5:
        early.add(jul3)
    # Christmas Eve when it is a weekday and not the observed Christmas holiday.
    dec24 = date(year, 12, 24)
    if dec24.weekday() < 5 and dec24 not in holidays:
        early.add(dec24)
    return early


@dataclass(frozen=True)
class ExchangeCalendar:
    """NYSE trading calendar with optional date overrides."""

    extra_holidays: frozenset[date] = field(default_factory=frozenset)
    extra_early_closes: frozenset[date] = field(default_factory=frozenset)
    removed_holidays: frozenset[date] = field(default_factory=frozenset)
    _cache: dict = field(default_factory=dict, compare=False, repr=False)

    def _holidays(self, year: int) -> set[date]:
        if year not in self._cache:
            h = nyse_holidays(year)
            e = nyse_early_closes(year)
            self._cache[year] = (h, e)
        h, e = self._cache[year]
        return (h - set(self.removed_holidays)) | {d for d in self.extra_holidays if d.year == year}

    def _early(self, year: int) -> set[date]:
        self._holidays(year)
        _, e = self._cache[year]
        return e | {d for d in self.extra_early_closes if d.year == year}

    def is_trading_day(self, d: date) -> bool:
        return d.weekday() < 5 and d not in self._holidays(d.year)

    def is_early_close(self, d: date) -> bool:
        return self.is_trading_day(d) and d in self._early(d.year)

    def session_open(self, d: date) -> datetime:
        return datetime.combine(d, REGULAR_OPEN, tzinfo=ET)

    def session_close(self, d: date) -> datetime:
        return datetime.combine(d, EARLY_CLOSE if self.is_early_close(d) else REGULAR_CLOSE, tzinfo=ET)

    def session_bounds_utc(self, d: date) -> tuple[datetime, datetime]:
        return self.session_open(d).astimezone(UTC), self.session_close(d).astimezone(UTC)

    def session_minutes(self, d: date) -> int:
        o, c = self.session_open(d), self.session_close(d)
        return int((c - o).total_seconds() // 60)

    def trading_days(self, start: date, end: date) -> list[date]:
        """Trading days in ``[start, end]`` inclusive."""
        out: list[date] = []
        d = start
        while d <= end:
            if self.is_trading_day(d):
                out.append(d)
            d += timedelta(days=1)
        return out

    def previous_trading_day(self, d: date) -> date:
        d = d - timedelta(days=1)
        while not self.is_trading_day(d):
            d -= timedelta(days=1)
        return d

    def next_trading_day(self, d: date) -> date:
        d = d + timedelta(days=1)
        while not self.is_trading_day(d):
            d += timedelta(days=1)
        return d

    def bar_timestamps_utc(self, d: date, interval_minutes: int = 1) -> list[datetime]:
        """Bar *open* timestamps (UTC) for the regular session of day ``d``."""
        o_utc, c_utc = self.session_bounds_utc(d)
        step = timedelta(minutes=interval_minutes)
        out: list[datetime] = []
        t = o_utc
        while t < c_utc:
            out.append(t)
            t += step
        return out

    def phase(self, ts_utc: datetime) -> SessionPhase:
        """Session phase for an aware timestamp (naive values are treated as UTC)."""
        if ts_utc.tzinfo is None:
            ts_utc = ts_utc.replace(tzinfo=UTC)
        ts_et = ts_utc.astimezone(ET)
        d = ts_et.date()
        if not self.is_trading_day(d):
            return SessionPhase.CLOSED
        open_et = self.session_open(d)
        close_et = self.session_close(d)
        t = ts_et.timetz().replace(tzinfo=None)
        if t < PREMARKET_OPEN:
            return SessionPhase.CLOSED
        if ts_et < open_et:
            return SessionPhase.PREMARKET
        if ts_et == open_et:
            return SessionPhase.OPENING_AUCTION
        if ts_et < close_et:
            return SessionPhase.REGULAR
        if ts_et == close_et:
            return SessionPhase.CLOSING_AUCTION
        if t < AFTERHOURS_CLOSE:
            return SessionPhase.AFTER_HOURS
        return SessionPhase.CLOSED

    def is_regular_session(self, ts_utc: datetime) -> bool:
        return self.phase(ts_utc) in (SessionPhase.REGULAR, SessionPhase.OPENING_AUCTION, SessionPhase.CLOSING_AUCTION)

    def minutes_since_open(self, ts_utc: datetime, d: Optional[date] = None) -> float:
        if ts_utc.tzinfo is None:
            ts_utc = ts_utc.replace(tzinfo=UTC)
        d = d or ts_utc.astimezone(ET).date()
        return (ts_utc - self.session_open(d).astimezone(UTC)).total_seconds() / 60.0

    def minutes_to_close(self, ts_utc: datetime, d: Optional[date] = None) -> float:
        if ts_utc.tzinfo is None:
            ts_utc = ts_utc.replace(tzinfo=UTC)
        d = d or ts_utc.astimezone(ET).date()
        return (self.session_close(d).astimezone(UTC) - ts_utc).total_seconds() / 60.0

    def session_date(self, ts_utc: datetime) -> date:
        """Exchange-local calendar date of a timestamp."""
        if ts_utc.tzinfo is None:
            ts_utc = ts_utc.replace(tzinfo=UTC)
        return ts_utc.astimezone(ET).date()


def to_et(ts: datetime) -> datetime:
    """Convert an aware timestamp to exchange time (naive treated as UTC)."""
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=UTC)
    return ts.astimezone(ET)


def to_utc(ts: datetime) -> datetime:
    """Convert an aware timestamp to UTC (naive values are assumed exchange time)."""
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=ET)
    return ts.astimezone(UTC)


def et_datetime(d: date, hhmm: str | time) -> datetime:
    """Build an exchange-timezone aware datetime from a date and 'HH:MM' string."""
    if isinstance(hhmm, str):
        hh, mm = (int(p) for p in hhmm.split(":"))
        t = time(hh, mm)
    else:
        t = hhmm
    return datetime.combine(d, t, tzinfo=ET)


def utc_now() -> datetime:
    return datetime.now(tz=UTC)


def as_utc_series(values: Iterable[datetime]) -> list[datetime]:
    return [to_utc(v) if v.tzinfo is None else v.astimezone(UTC) for v in values]
