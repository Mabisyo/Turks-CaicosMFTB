"""Data-quality checker tests."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from etf_system.data.quality import DataQualityChecker, QualityIssue, QualityReport, check_stale_feed
from etf_system.timeutils import ExchangeCalendar

UTC = timezone.utc
DAY = date(2025, 6, 10)


def _good_day(symbol: str = "SPY", day: date = DAY, price: float = 500.0) -> pd.DataFrame:
    cal = ExchangeCalendar()
    ts = pd.to_datetime(cal.bar_timestamps_utc(day, 1), utc=True)
    n = len(ts)
    rng = np.random.default_rng(0)
    close = price + np.cumsum(rng.normal(0, 0.05, n))
    open_ = np.concatenate([[price], close[:-1]])
    return pd.DataFrame(
        {
            "symbol": symbol,
            "interval": "1m",
            "ts_utc": ts,
            "session_date": day,
            "open": open_,
            "high": np.maximum(open_, close) + 0.02,
            "low": np.minimum(open_, close) - 0.02,
            "close": close,
            "volume": np.full(n, 1000.0),
            "vwap": (open_ + close) / 2,
            "is_adjusted": True,
        }
    )


def _types(report: QualityReport) -> set[str]:
    return {i.check_type for i in report.issues}


def test_good_data_passes():
    rep = DataQualityChecker().check_bars(_good_day())
    assert rep.passed
    assert rep.checked == 390
    assert rep.errors == [] and rep.warnings == []
    assert rep.summary()["errors"] == 0
    # Two symbols over two consecutive trading days.
    d2 = date(2025, 6, 11)
    df = pd.concat([_good_day("SPY"), _good_day("QQQ", price=450.0), _good_day("SPY", d2), _good_day("QQQ", d2)])
    rep = DataQualityChecker().check_bars(df)
    assert rep.passed, [i.message for i in rep.errors]


def test_gap_detection():
    df = _good_day()
    # Remove 5 bars in the middle -> gap error.
    trimmed = df.drop(index=df.index[100:105]).reset_index(drop=True)
    rep = DataQualityChecker(max_gap_bars=1).check_bars(trimmed, symbols=["SPY"])
    assert not rep.passed
    gaps = [i for i in rep.issues if i.check_type == "gap"]
    assert len(gaps) == 1 and gaps[0].details["missing"] == 5
    # A 1-bar gap is tolerated with max_gap_bars=1.
    one = df.drop(index=df.index[100]).reset_index(drop=True)
    rep1 = DataQualityChecker(max_gap_bars=1).check_bars(one, symbols=["SPY"])
    assert not any(i.check_type == "gap" for i in rep1.issues)
    rep0 = DataQualityChecker(max_gap_bars=0).check_bars(one, symbols=["SPY"])
    assert any(i.check_type == "gap" for i in rep0.issues)
    # Whole missing session reported when expected_dates includes the day.
    rep_missing = DataQualityChecker().check_bars(_good_day(date(2025, 6, 10)), expected_dates=[date(2025, 6, 10), date(2025, 6, 11)], symbols=["SPY"])
    assert any(i.check_type == "gap" and i.session_date == date(2025, 6, 11) for i in rep_missing.issues)


def test_bad_ohlc_and_volume():
    df = _good_day()
    df.loc[10, "high"] = df.loc[10, "low"] - 1.0
    df.loc[20, "volume"] = -5.0
    df.loc[30, "close"] = -1.0
    rep = DataQualityChecker().check_bars(df, symbols=["SPY"])
    bad = [i for i in rep.issues if i.check_type == "bad_ohlc"]
    assert len(bad) == 1 and bad[0].details["count"] == 3
    assert rep.errors


def test_duplicate_timestamp():
    df = pd.concat([_good_day(), _good_day().iloc[[5]]], ignore_index=True)
    rep = DataQualityChecker().check_bars(df, symbols=["SPY"])
    assert any(i.check_type == "duplicate_timestamp" for i in rep.issues)


def test_out_of_session_bars():
    cal = ExchangeCalendar()
    df = _good_day()
    # Bar at 16:00 ET (closing auction, outside [open, close)) and on a Saturday.
    extra = df.iloc[[-1]].copy()
    extra["ts_utc"] = pd.Timestamp(cal.session_close(DAY).astimezone(UTC))
    sat = date(2025, 6, 14)
    weekend = df.iloc[[0]].copy()
    weekend["ts_utc"] = pd.Timestamp(datetime(2025, 6, 14, 15, 0, tzinfo=UTC))
    weekend["session_date"] = sat
    df2 = pd.concat([df, extra, weekend], ignore_index=True)
    rep = DataQualityChecker().check_bars(df2, symbols=["SPY"])
    oos = [i for i in rep.issues if i.check_type == "out_of_session"]
    assert len(oos) == 2
    assert {i.session_date for i in oos} == {DAY, sat}


def test_zero_volume_and_bad_ticks():
    df = _good_day()
    df.loc[df.index[:60], "volume"] = 0.0  # 15% zero-volume bars
    rep = DataQualityChecker(zero_volume_pct=0.05).check_bars(df, symbols=["SPY"])
    zv = [i for i in rep.issues if i.check_type == "zero_volume"]
    assert len(zv) == 1 and zv[0].details["zero_fraction"] == pytest.approx(60 / 390)
    assert zv[0].severity == "warning"

    df2 = _good_day()
    df2.loc[100, "close"] = df2.loc[100, "close"] * 1.5  # +50% single-bar jump
    df2.loc[100, "high"] = df2.loc[100, "close"] + 0.1
    rep2 = DataQualityChecker(bad_tick_pct=0.25).check_bars(df2, symbols=["SPY"])
    bt = [i for i in rep2.issues if i.check_type == "bad_tick"]
    assert len(bt) == 1 and bt[0].details["extreme_returns"] >= 1
    # A normal day has no bad ticks even with a tight high/low range threshold.
    rep3 = DataQualityChecker(high_low_pct=0.10).check_bars(_good_day(), symbols=["SPY"])
    assert not any(i.check_type == "bad_tick" for i in rep3.issues)


def test_high_low_range_flagged():
    df = _good_day()
    df.loc[50, "high"] = df.loc[50, "low"] * 1.4
    rep = DataQualityChecker(high_low_pct=0.30).check_bars(df, symbols=["SPY"])
    assert any(i.check_type == "bad_tick" and i.details["max_range_pct"] > 0.3 for i in rep.issues)


def test_stale_bars_warning():
    df = _good_day()
    df.loc[df.index[100:130], ["open", "high", "low", "close"]] = 500.0
    rep = DataQualityChecker(stale_bar_run=20).check_bars(df, symbols=["SPY"])
    stale = [i for i in rep.issues if i.check_type == "stale_bars"]
    assert len(stale) == 1 and stale[0].severity == "warning" and stale[0].details["max_run"] >= 20


def test_empty_bars():
    rep = DataQualityChecker().check_bars(pd.DataFrame())
    assert not rep.passed
    assert "empty_bars" in _types(rep)


# ------------------------------------------------------------------ quotes
def _quotes(symbol="SPY", n=10, start=datetime(2025, 6, 10, 14, 30, tzinfo=UTC), step_s=1.0, bid=499.99, ask=500.01):
    ts = [start + timedelta(seconds=i * step_s) for i in range(n)]
    return pd.DataFrame(
        {
            "symbol": symbol, "ts_utc": pd.to_datetime(ts, utc=True), "bid": bid, "ask": ask,
            "bid_size": 100.0, "ask_size": 100.0, "last": 500.0, "exchange": "TEST", "source": "test",
        }
    )


def test_good_quotes_pass():
    rep = DataQualityChecker(stale_quote_sec=5).check_quotes(_quotes(n=5))
    assert rep.passed, [i.message for i in rep.issues]
    assert rep.checked == 5


def test_crossed_locked_nonpositive_quotes():
    q = _quotes(n=4)
    q.loc[1, "bid"], q.loc[1, "ask"] = 500.05, 500.00   # crossed
    q.loc[2, "bid"], q.loc[2, "ask"] = 0.0, 500.00      # non-positive
    rep = DataQualityChecker().check_quotes(q)
    assert any(i.check_type == "crossed_quote" for i in rep.issues)
    assert any(i.check_type == "nonpositive_quote" for i in rep.issues)
    # Locked quotes only warn when they dominate the sample.
    locked = _quotes(n=10, bid=500.0, ask=500.0, step_s=0.1)
    rep_l = DataQualityChecker().check_quotes(locked)
    assert any(i.check_type == "locked_quote" for i in rep_l.issues)
    assert rep_l.passed  # warnings do not fail the report


def test_wide_spread_and_stale_quote():
    q = _quotes(n=4)
    q.loc[1, ["bid", "ask"]] = 499.0, 501.0  # ~40 bps
    rep = DataQualityChecker(max_spread_bps=25, stale_quote_sec=5).check_quotes(q)
    wide = [i for i in rep.issues if i.check_type == "wide_spread"]
    assert len(wide) == 1 and wide[0].severity == "warning"

    # Trailing unchanged top-of-book for 12 seconds with 1s spacing -> stale.
    stale = _quotes(n=15, step_s=1.0)
    rep2 = DataQualityChecker(stale_quote_sec=5).check_quotes(stale)
    st = [i for i in rep2.issues if i.check_type == "stale_quote"]
    assert any("unchanged" in i.message for i in st)
    # Quoting stopped 10 seconds before "now".
    fresh = _quotes(n=3, step_s=0.5)
    now = fresh["ts_utc"].iloc[-1].to_pydatetime() + timedelta(seconds=10)
    rep3 = DataQualityChecker(stale_quote_sec=5).check_quotes(fresh, now=now)
    assert any(i.check_type == "stale_quote" and "old" in i.message for i in rep3.issues)
    assert not rep3.passed


def test_zero_quote_size_warning():
    q = _quotes(n=5)
    q.loc[0, "bid_size"] = 0.0
    rep = DataQualityChecker().check_quotes(q)
    assert any(i.check_type == "zero_quote_size" and i.severity == "warning" for i in rep.issues)
    assert rep.passed


def test_empty_quotes():
    rep = DataQualityChecker().check_quotes(pd.DataFrame())
    assert not rep.passed and "empty_quotes" in _types(rep)


# ------------------------------------------------------------------ trades
def test_trade_checks():
    bars = _good_day()
    ts = pd.to_datetime([DAY.isoformat() + "T14:31:00Z", DAY.isoformat() + "T14:32:00Z"], utc=True)
    tr = pd.DataFrame(
        {
            "symbol": ["SPY", "SPY"], "ts_utc": ts, "price": [500.0, 900.0],
            "size": [100.0, 50.0], "exchange": "TEST", "conditions": None, "source": "test",
        }
    )
    rep = DataQualityChecker().check_trades(tr, bars)
    assert any(i.check_type == "off_bar_trade" for i in rep.issues)
    tr.loc[0, "price"] = -1.0
    rep2 = DataQualityChecker().check_trades(tr)
    assert any(i.check_type == "bad_trade" and i.severity == "error" for i in rep2.issues)
    # Empty trades is not an error.
    assert DataQualityChecker().check_trades(pd.DataFrame()).passed


def test_check_stale_feed():
    now = datetime(2025, 6, 10, 15, 0, tzinfo=UTC)
    assert check_stale_feed(now - timedelta(seconds=5), now, 30) is None
    issue = check_stale_feed(now - timedelta(seconds=45), now, 30)
    assert isinstance(issue, QualityIssue) and issue.check_type == "stale_feed"
    assert issue.details["age_sec"] == pytest.approx(45.0)
    assert check_stale_feed(None, now, 30).check_type == "stale_feed"
    # Naive timestamps are treated as UTC; pandas Timestamps are accepted.
    assert check_stale_feed(pd.Timestamp(now) - pd.Timedelta(seconds=2), now, 30) is None


def test_report_persistence(warehouse, cfg):
    df = _good_day()
    df.loc[10, "high"] = df.loc[10, "low"] - 1.0
    rep = DataQualityChecker().check_bars(df, symbols=["SPY"])
    n = rep.save(warehouse, source="test")
    assert n == len(rep.issues) >= 1
    stored = warehouse.sql.query_df("SELECT check_type, severity, passed, source FROM data_quality")
    assert len(stored) == n
    assert (stored["passed"] == False).all()  # noqa: E712
    assert stored["source"].eq("test").all()
    # Empty report writes nothing.
    assert QualityReport().save(warehouse) == 0
