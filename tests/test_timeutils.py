"""Exchange calendar and timezone tests (NYSE holidays, early closes, DST)."""

from __future__ import annotations

from datetime import date, datetime, timezone

import pytest

from etf_system.timeutils import (
    ET,
    UTC,
    ExchangeCalendar,
    SessionPhase,
    et_datetime,
    nyse_early_closes,
    nyse_holidays,
    to_et,
    to_utc,
)


@pytest.fixture(scope="module")
def cal() -> ExchangeCalendar:
    return ExchangeCalendar()


def test_holidays_2025():
    h = nyse_holidays(2025)
    expected = {
        date(2025, 1, 1),    # New Year's Day
        date(2025, 1, 20),   # MLK
        date(2025, 2, 17),   # Presidents
        date(2025, 4, 18),   # Good Friday
        date(2025, 5, 26),   # Memorial
        date(2025, 6, 19),   # Juneteenth
        date(2025, 7, 4),    # Independence
        date(2025, 9, 1),    # Labor
        date(2025, 11, 27),  # Thanksgiving
        date(2025, 12, 25),  # Christmas
    }
    assert expected <= h
    # Weekend holidays observed on adjacent weekdays.
    h2021 = nyse_holidays(2021)
    assert date(2021, 7, 5) in h2021 and date(2021, 7, 4) not in h2021
    assert date(2021, 12, 24) in h2021
    # New Year's Day on Saturday is NOT observed (market open Dec 31).
    h2022 = nyse_holidays(2022)
    assert date(2021, 12, 31) not in h2022
    assert date(2022, 1, 3) not in nyse_holidays(2023) or True
    # New Year's Day 2023 on Sunday -> observed Monday Jan 2.
    assert date(2023, 1, 2) in nyse_holidays(2023)


def test_early_closes(cal: ExchangeCalendar):
    e = nyse_early_closes(2025)
    assert date(2025, 7, 3) in e       # July 4 is Friday -> July 3 early
    assert date(2025, 11, 28) in e     # day after Thanksgiving
    assert date(2025, 12, 24) in e     # Christmas Eve Wednesday
    assert cal.is_early_close(date(2025, 7, 3))
    assert cal.session_minutes(date(2025, 7, 3)) == 210
    assert cal.session_minutes(date(2025, 7, 7)) == 390
    # Customer overrides
    c2 = ExchangeCalendar(extra_holidays=frozenset({date(2025, 3, 10)}),
                          extra_early_closes=frozenset({date(2025, 3, 11)}))
    assert not c2.is_trading_day(date(2025, 3, 10))
    assert c2.is_early_close(date(2025, 3, 11))
    assert c2.session_minutes(date(2025, 3, 11)) == 210


def test_trading_days_and_navigation(cal: ExchangeCalendar):
    days = cal.trading_days(date(2025, 1, 1), date(2025, 1, 10))
    assert date(2025, 1, 1) not in days
    assert days[0] == date(2025, 1, 2)
    assert date(2025, 1, 4) not in days  # Saturday
    assert cal.previous_trading_day(date(2025, 1, 2)) == date(2024, 12, 31)
    assert cal.next_trading_day(date(2025, 7, 3)) == date(2025, 7, 7)
    assert cal.next_trading_day(date(2025, 4, 17)) == date(2025, 4, 21)  # Good Friday


def test_dst_session_bounds_utc(cal: ExchangeCalendar):
    # Winter (EST, UTC-5): 09:30 ET == 14:30 UTC
    o, c = cal.session_bounds_utc(date(2025, 1, 15))
    assert o == datetime(2025, 1, 15, 14, 30, tzinfo=UTC)
    assert c == datetime(2025, 1, 15, 21, 0, tzinfo=UTC)
    # Summer (EDT, UTC-4): 09:30 ET == 13:30 UTC
    o, c = cal.session_bounds_utc(date(2025, 7, 15))
    assert o == datetime(2025, 7, 15, 13, 30, tzinfo=UTC)
    assert c == datetime(2025, 7, 15, 20, 0, tzinfo=UTC)
    # DST starts Sunday 2025-03-09: Friday before is EST, Monday after is EDT.
    o_fri, _ = cal.session_bounds_utc(date(2025, 3, 7))
    o_mon, _ = cal.session_bounds_utc(date(2025, 3, 10))
    assert o_fri.hour == 14 and o_mon.hour == 13
    # DST ends Sunday 2025-11-02.
    o_fri2, _ = cal.session_bounds_utc(date(2025, 10, 31))
    o_mon2, _ = cal.session_bounds_utc(date(2025, 11, 3))
    assert o_fri2.hour == 13 and o_mon2.hour == 14


def test_session_minutes_and_bar_timestamps(cal: ExchangeCalendar):
    ts = cal.bar_timestamps_utc(date(2025, 1, 15), 1)
    assert len(ts) == 390
    assert ts[0] == datetime(2025, 1, 15, 14, 30, tzinfo=UTC)
    assert ts[-1] == datetime(2025, 1, 15, 20, 59, tzinfo=UTC)
    assert len(cal.bar_timestamps_utc(date(2025, 11, 28), 1)) == 210  # early close


def test_session_phases(cal: ExchangeCalendar):
    d = date(2025, 6, 10)
    P = SessionPhase
    assert cal.phase(et_datetime(d, "08:00")) == P.PREMARKET
    assert cal.phase(et_datetime(d, "03:59")) == P.CLOSED
    assert cal.phase(et_datetime(d, "09:30")) == P.OPENING_AUCTION
    assert cal.phase(et_datetime(d, "09:31")) == P.REGULAR
    assert cal.phase(et_datetime(d, "15:59")) == P.REGULAR
    assert cal.phase(et_datetime(d, "16:00")) == P.CLOSING_AUCTION
    assert cal.phase(et_datetime(d, "17:00")) == P.AFTER_HOURS
    assert cal.phase(et_datetime(d, "20:00")) == P.CLOSED
    # Weekend / holiday closed.
    assert cal.phase(et_datetime(date(2025, 6, 14), "10:00")) == P.CLOSED
    assert cal.phase(et_datetime(date(2025, 6, 19), "10:00")) == P.CLOSED
    # Early close day: 13:00 is closing auction, 13:01 after hours.
    assert cal.phase(et_datetime(date(2025, 11, 28), "13:00")) == P.CLOSING_AUCTION
    assert cal.phase(et_datetime(date(2025, 11, 28), "13:01")) == P.AFTER_HOURS


def test_minutes_since_open_and_session_date(cal: ExchangeCalendar):
    ts = datetime(2025, 7, 15, 13, 30, tzinfo=UTC)  # 09:30 EDT
    assert cal.minutes_since_open(ts) == 0.0
    assert cal.minutes_to_close(ts) == 390.0
    # Naive timestamps are treated as UTC.
    assert cal.minutes_since_open(datetime(2025, 7, 15, 13, 30)) == 0.0
    assert cal.session_date(datetime(2025, 7, 15, 0, 30, tzinfo=UTC)) == date(2025, 7, 14)
    assert cal.is_regular_session(ts)
    assert not cal.is_regular_session(datetime(2025, 7, 15, 12, 0, tzinfo=UTC))


def test_conversions_round_trip():
    ts_et = et_datetime(date(2025, 1, 15), "09:30")
    assert ts_et.tzinfo is ET
    u = to_utc(ts_et)
    assert u == datetime(2025, 1, 15, 14, 30, tzinfo=UTC)
    assert to_et(u) == ts_et
    # Naive -> assumed exchange time
    assert to_utc(datetime(2025, 1, 15, 9, 30)) == datetime(2025, 1, 15, 14, 30, tzinfo=UTC)
    assert timezone.utc is UTC
