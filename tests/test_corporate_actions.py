"""Corporate actions: splits, ex-dividend modelling, back-adjustment."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from etf_system.data.corporate_actions import (
    DIVIDEND,
    SPLIT,
    CorporateAction,
    CorporateActionCalendar,
    actions_to_frame,
    adjust_bars,
    compute_adjustment_factors,
    frame_to_actions,
    raw_multiplier,
)
from etf_system.timeutils import ExchangeCalendar, UTC


def _bars(symbol: str, dates: list[date], closes: list[float]) -> pd.DataFrame:
    ts = [ExchangeCalendar().session_open(d).astimezone(UTC) for d in dates]
    c = np.asarray(closes, dtype=float)
    return pd.DataFrame(
        {
            "symbol": symbol,
            "interval": "1m",
            "ts_utc": pd.to_datetime(ts, utc=True),
            "session_date": dates,
            "open": c,
            "high": c * 1.01,
            "low": c * 0.99,
            "close": c,
            "volume": np.full(len(c), 1000.0),
            "vwap": c,
            "is_adjusted": False,
            "adj_factor": 1.0,
        }
    )


def test_action_validation():
    with pytest.raises(ValueError):
        CorporateAction("SPY", date(2025, 1, 2), "bogus", 1.0)
    with pytest.raises(ValueError):
        CorporateAction("SPY", date(2025, 1, 2), DIVIDEND, -0.5)
    a = CorporateAction("SPY", date(2025, 3, 21), DIVIDEND, 1.70, dividend_type="cash")
    df = actions_to_frame([a])
    back = frame_to_actions(df)
    assert back[0] == a
    assert list(df.columns) == [
        "symbol", "ex_date", "action_type", "value", "dividend_type", "currency",
        "record_date", "pay_date", "source", "raw_json",
    ]


def test_adjustment_factors_split_and_dividend():
    dates = [date(2025, 4, 14), date(2025, 4, 15), date(2025, 4, 16)]
    closes = [200.0, 100.0, 102.0]
    actions = [CorporateAction("X", date(2025, 4, 15), SPLIT, 2.0)]
    f = compute_adjustment_factors(dates, closes, actions)
    assert np.allclose(f, [0.5, 1.0, 1.0])
    # Back-adjusted prices become continuous (split drop removed).
    adj = np.asarray(closes) * f
    assert np.allclose(adj[1] / adj[0], 1.0)

    # Dividend: ex-date drop of $2 on a $100 previous close.
    dates = [date(2025, 6, 18), date(2025, 6, 19), date(2025, 6, 20)]
    closes = [100.0, 98.0, 99.0]
    div = [CorporateAction("X", date(2025, 6, 20), DIVIDEND, 2.0)]
    f = compute_adjustment_factors(dates, closes, div)
    # The ex-date is index 2, so prev_close = closes[1] = 98.0 -> factor 1 - 2/98
    assert np.isclose(f[0], 1 - 2.0 / 98.0)
    assert np.isclose(f[1], 1 - 2.0 / 98.0)
    assert f[2] == 1.0


def test_adjust_bars_preserves_returns_and_dollar_volume():
    dates = [date(2025, 4, 14), date(2025, 4, 15), date(2025, 4, 16), date(2025, 6, 20)]
    raw = _bars("XLK", dates, [200.0, 100.0, 102.0, 101.0])
    actions = [
        CorporateAction("XLK", date(2025, 4, 15), SPLIT, 2.0),
        CorporateAction("XLK", date(2025, 6, 20), DIVIDEND, 0.5),
    ]
    adj = adjust_bars(raw, actions)
    assert adj["is_adjusted"].all()
    assert len(adj) == len(raw)
    # Back-adjustment: the pre-split bar is scaled by the split ratio and by
    # the later June dividend factor; bars between the split and the dividend
    # are scaled by the dividend factor only; the last bar equals raw.
    div_factor = 1.0 - 0.5 / 102.0
    assert np.allclose(adj["close"].iloc[0], raw["close"].iloc[0] * 0.5 * div_factor)
    assert np.allclose(adj["close"].iloc[1:3], raw["close"].iloc[1:3] * div_factor)
    assert np.isclose(adj["close"].iloc[-1], raw["close"].iloc[-1])
    # Dollar volume is (approximately) preserved: price * volume invariant.
    assert np.allclose((adj["close"] * adj["volume"]).to_numpy(),
                       (raw["close"] * raw["volume"]).to_numpy())
    # No huge artificial jump in adjusted returns around the split.
    rets = adj["close"].pct_change().dropna().abs()
    assert rets.max() < 0.05


def test_raw_multiplier_and_calendar():
    assert raw_multiplier(CorporateAction("X", date(2025, 1, 2), SPLIT, 4.0), 100.0) == 0.25
    assert raw_multiplier(CorporateAction("X", date(2025, 1, 2), DIVIDEND, 2.0), 100.0) == pytest.approx(0.98)
    assert raw_multiplier(CorporateAction("X", date(2025, 1, 2), DIVIDEND, 2.0), None) == 1.0

    cal = ExchangeCalendar()
    acts = [
        CorporateAction("SPY", date(2025, 6, 20), DIVIDEND, 1.75),
        CorporateAction("XLK", date(2025, 4, 15), SPLIT, 2.0),
        CorporateAction("XLK", date(2025, 4, 16), DIVIDEND, 0.1),
    ]
    cc = CorporateActionCalendar(acts, cal)
    assert cc.is_ex_dividend_day("SPY", date(2025, 6, 20))
    assert not cc.is_ex_dividend_day("SPY", date(2025, 6, 19))
    # Next action strictly after a date.
    assert cc.next_action("SPY", date(2025, 6, 19)).ex_date == date(2025, 6, 20)
    assert cc.next_action("SPY", date(2025, 6, 20)) is None
    # Cash to longs, charged to shorts.
    assert cc.dividend_cash({"SPY": 100.0}, date(2025, 6, 20)) == pytest.approx(175.0)
    assert cc.dividend_cash({"SPY": -100.0}, date(2025, 6, 20)) == pytest.approx(-175.0)
    assert cc.dividend_cash({"SPY": 100.0}, date(2025, 6, 19)) == 0.0
    # Split position adjustment: 2:1 doubles shares, halves avg cost.
    q, p = cc.split_position_adjustment("XLK", 50.0, 220.0, date(2025, 4, 15))
    assert (q, p) == (100.0, 110.0)
    assert cc.split_position_adjustment("SPY", 50.0, 500.0, date(2025, 4, 15)) == (50.0, 500.0)
    # Trading days until next ex-date: 2025-06-18 -> 06-20 (06-19 is a holiday)
    assert cc.days_to_next_ex_date("SPY", date(2025, 6, 18)) == 1
    # Short going into ex-dividend with tiny edge should flatten.
    assert cc.should_flatten_before_ex_dividend("SPY", date(2025, 6, 19), -100.0, expected_edge_bps=1.0)
    assert not cc.should_flatten_before_ex_dividend("SPY", date(2025, 6, 19), 100.0, expected_edge_bps=1.0)
    assert not cc.should_flatten_before_ex_dividend("SPY", date(2025, 6, 17), -100.0, expected_edge_bps=1.0)
