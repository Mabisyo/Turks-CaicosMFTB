"""Tests for causal feature engineering and the long-format feature store (Phase 2)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from etf_system.data.synthetic import generate_synthetic_data
from etf_system.features import (
    FEATURE_COLUMNS,
    FEATURE_SET,
    compute_features,
    features_to_long,
    load_features_long,
    pivot_features,
    store_features,
)
from etf_system.timeutils import ExchangeCalendar

CAL = ExchangeCalendar()


def _bars(rows, symbol="AAA"):
    df = pd.DataFrame(rows, columns=["ts_utc", "open", "high", "low", "close", "volume", "vwap"])
    df.insert(0, "symbol", symbol)
    df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True)
    df["interval"] = "1m"
    return df


def _session_bars(d, n=6, base=100.0, step=0.01):
    ts = CAL.bar_timestamps_utc(d)[:n]
    close = base + step * np.arange(n)
    return pd.DataFrame({
        "symbol": "AAA", "interval": "1m", "ts_utc": pd.to_datetime(ts, utc=True),
        "open": close, "high": close + 0.05, "low": close - 0.05, "close": close,
        "volume": np.full(n, 1000.0), "vwap": close,
    })


# --------------------------------------------------------------------- exact as-of values
def test_quotes_asof_decision_time_vwap_raw_prices_and_clock(cfg):
    ts = ["2025-01-02 14:30", "2025-01-02 14:31", "2025-01-02 14:32", "2025-01-02 14:35"]
    adj = _bars([
        (ts[0], 10.0, 10.2, 9.9, 10.1, 100, 10.0),
        (ts[1], 10.1, 10.3, 10.0, 10.2, 200, 10.1),
        (ts[2], 10.2, 10.4, 10.1, 10.3, 300, 10.2),
        (ts[3], 10.3, 10.5, 10.2, 10.4, 400, 10.3),
    ])
    raw = adj.copy()
    raw[["open", "high", "low", "close", "vwap"]] = adj[["open", "high", "low", "close", "vwap"]] * 2.0
    quotes = pd.DataFrame({
        "symbol": "AAA",
        "ts_utc": pd.to_datetime(["2025-01-02 14:31", "2025-01-02 14:32"], utc=True),
        "bid": [10.09, 20.38], "ask": [10.11, 20.42],
        "bid_size": [300.0, 100.0], "ask_size": [100.0, 300.0],
    })
    feat = compute_features(adj, raw_bars=raw, quotes=quotes, cfg=cfg, calendar=CAL)
    assert len(feat) == 4
    assert feat["ts_utc"].is_monotonic_increasing
    assert list(feat["symbol"]) == ["AAA"] * 4
    assert set(feat["session_date"]) == {pd.Timestamp("2025-01-02").date()}
    # decision time is the bar close (ts + 1 minute)
    assert (feat["decision_ts"] - feat["ts_utc"] == pd.Timedelta(minutes=1)).all()

    # bar 0's decision (14:31) sees the 14:31 quote: mid 10.10, spread 19.802 bps, imbalance +0.5
    assert feat.loc[0, "spread_bps"] == pytest.approx(0.02 / 10.10 * 1e4)
    assert feat.loc[0, "book_imbalance"] == pytest.approx(0.5)
    # bar 1's decision (14:32) sees the 14:32 quote
    assert feat.loc[1, "spread_bps"] == pytest.approx(0.04 / 20.40 * 1e4)
    assert feat.loc[1, "book_imbalance"] == pytest.approx(-0.5)
    # bar 2's decision (14:33) has no exact quote: the 14:32 quote is one bar old and tolerated
    assert feat.loc[2, "book_imbalance"] == pytest.approx(-0.5)
    # bar 3's decision (14:36) is too far after the last quote -> no look-ahead, missing
    assert np.isnan(feat.loc[3, "spread_bps"])
    assert np.isnan(feat.loc[3, "book_imbalance"])

    # adjusted research close vs raw execution close are both carried
    assert list(feat["close"]) == pytest.approx([10.1, 10.2, 10.3, 10.4])
    assert list(feat["raw_close"]) == pytest.approx([20.2, 20.4, 20.6, 20.8])
    assert list(feat["raw_open"]) == pytest.approx([20.0, 20.2, 20.4, 20.6])

    # session VWAP accumulates from the session open only
    vwap = [10.0, (10.0 * 100 + 10.1 * 200) / 300, (10.0 * 100 + 10.1 * 200 + 10.2 * 300) / 600,
            (10.0 * 100 + 10.1 * 200 + 10.2 * 300 + 10.3 * 400) / 1000]
    assert list(feat["vwap_session"]) == pytest.approx(vwap)
    assert list(feat["vwap_dev_pct"]) == pytest.approx([c / v - 1.0 for c, v in zip(feat["close"], vwap)])

    # clock features
    assert list(feat["minutes_since_open"]) == pytest.approx([0.0, 1.0, 2.0, 5.0])
    assert list(feat["time_of_day"]) == pytest.approx([m / 390.0 for m in (0, 1, 2, 5)])

    # every documented feature column exists
    for col in FEATURE_COLUMNS:
        assert col in feat.columns, col
    assert feat["ret_1"].iloc[0] != feat["ret_1"].iloc[0]  # first log return is NaN by convention
    assert np.isfinite(feat["ret_1"].iloc[1])


def test_vwap_session_resets_on_the_next_session(cfg):
    d1 = _session_bars(pd.Timestamp("2025-01-02").date(), n=3, base=10.0, step=0.0)
    d1["vwap"] = [10.0, 11.0, 12.0]
    d2 = _session_bars(pd.Timestamp("2025-01-03").date(), n=3, base=20.0, step=0.0)
    d2["vwap"] = [20.0, 21.0, 22.0]
    bars = pd.concat([d1, d2], ignore_index=True)
    feat = compute_features(bars, cfg=cfg, calendar=CAL)
    s1 = feat[feat["session_date"] == pd.Timestamp("2025-01-02").date()]
    s2 = feat[feat["session_date"] == pd.Timestamp("2025-01-03").date()]
    assert list(s1["vwap_session"]) == pytest.approx([10.0, 10.5, 11.0])
    # first bar of day 2 starts fresh at its own vwap, no carry-over from day 1
    assert list(s2["vwap_session"]) == pytest.approx([20.0, 20.5, 21.0])
    assert (s2["minutes_since_open"].to_numpy() == [0.0, 1.0, 2.0]).all()


def test_fundamentals_are_joined_asof_without_lookahead(cfg):
    bars = pd.concat([
        _session_bars(pd.Timestamp("2024-12-31").date(), n=2),
        _session_bars(pd.Timestamp("2025-01-02").date(), n=2),
        _session_bars(pd.Timestamp("2025-01-03").date(), n=2),
    ], ignore_index=True)
    fund = pd.DataFrame({
        "symbol": ["AAA", "AAA"],
        "as_of_date": [pd.Timestamp("2025-01-01").date(), pd.Timestamp("2025-01-03").date()],
        "forward_pe": [20.0, 25.0], "pb": [4.0, 4.5], "beta": [1.0, 1.1],
        "dividend_yield": [0.01, 0.012], "profit_margin": [0.3, 0.31],
    })
    feat = compute_features(bars, fundamentals=fund, cfg=cfg, calendar=CAL)
    by_date = feat.groupby("session_date")[["forward_pe", "beta"]].last()
    assert np.isnan(by_date.loc[pd.Timestamp("2024-12-31").date(), "forward_pe"])
    assert by_date.loc[pd.Timestamp("2025-01-02").date(), "forward_pe"] == pytest.approx(20.0)
    assert by_date.loc[pd.Timestamp("2025-01-02").date(), "beta"] == pytest.approx(1.0)
    assert by_date.loc[pd.Timestamp("2025-01-03").date(), "forward_pe"] == pytest.approx(25.0)
    assert by_date.loc[pd.Timestamp("2025-01-03").date(), "beta"] == pytest.approx(1.1)


def test_clock_features_handle_dst_and_early_close(cfg):
    # 2025-03-10 is the Monday after DST begins: 09:30 ET == 13:30 UTC (not 14:30).
    dst = _session_bars(pd.Timestamp("2025-03-10").date(), n=5)
    dst_ts = CAL.bar_timestamps_utc(pd.Timestamp("2025-03-10").date())[:5]
    assert dst["ts_utc"].iloc[0] == pd.Timestamp(dst_ts[0])
    assert dst["ts_utc"].iloc[0].tz_convert("America/New_York").strftime("%H:%M") == "09:30"
    feat_dst = compute_features(dst, cfg=cfg, calendar=CAL)
    assert feat_dst["minutes_since_open"].iloc[0] == pytest.approx(0.0)
    assert feat_dst["time_of_day"].iloc[0] == pytest.approx(0.0)
    # winter timestamp is 14:30 UTC
    jan = _session_bars(pd.Timestamp("2025-01-02").date(), n=2)
    assert jan["ts_utc"].iloc[0] == pd.Timestamp("2025-01-02 14:30", tz="UTC")

    # 2025-07-03 is an early close (13:00 ET): 210 one-minute bars, time_of_day covers 0..1
    d = pd.Timestamp("2025-07-03").date()
    assert CAL.is_early_close(d)
    ts = CAL.bar_timestamps_utc(d)
    assert len(ts) == 210
    bars = pd.DataFrame({
        "symbol": "AAA", "interval": "1m", "ts_utc": pd.to_datetime(ts, utc=True),
        "open": 100.0, "high": 100.1, "low": 99.9, "close": 100.0, "volume": 1000.0, "vwap": 100.0,
    })
    # explicit session_date is required for early-close bars whose clock time is after the
    # regular 13:00 cutoff only if bars are outside the regular session; here ts are in-session.
    feat = compute_features(bars, cfg=cfg, calendar=CAL)
    assert feat["session_date"].nunique() == 1
    assert feat["minutes_since_open"].iloc[0] == pytest.approx(0.0)
    assert feat["minutes_since_open"].iloc[-1] == pytest.approx(209.0)
    assert feat["time_of_day"].iloc[-1] == pytest.approx(209.0 / 210.0)
    assert feat["time_of_day"].max() <= 1.0


# ---------------------------------------------------------------- causality / synthetic
@pytest.fixture(scope="module")
def synth_frames():
    data = generate_synthetic_data(["SPY", "QQQ"], n_days=6, end_date="2025-03-24", seed=11)
    bars = data["bars"]
    return bars[bars["is_adjusted"]].copy(), bars[~bars["is_adjusted"]].copy(), data["quotes"].copy()


def test_features_are_causal_under_truncation(cfg, synth_frames):
    adj, raw, quotes = synth_frames
    full = compute_features(adj, raw_bars=raw, quotes=quotes, cfg=cfg, calendar=CAL)
    ts_sorted = pd.DatetimeIndex(sorted(full["ts_utc"].unique()))
    cutoff = ts_sorted[len(ts_sorted) // 2]
    adj_t = adj[pd.to_datetime(adj["ts_utc"], utc=True) <= cutoff]
    raw_t = raw[pd.to_datetime(raw["ts_utc"], utc=True) <= cutoff]
    q_t = quotes[pd.to_datetime(quotes["ts_utc"], utc=True) <= cutoff + pd.Timedelta(minutes=1)]
    trunc = compute_features(adj_t, raw_bars=raw_t, quotes=q_t, cfg=cfg, calendar=CAL)

    cols = ["symbol", "ts_utc", "close", "raw_close", "ret_1", "sma_20", "sma_50", "ema_12", "rsi_14",
            "macd", "macd_signal", "macd_hist", "bb_pctb", "bb_bandwidth", "vol_ratio", "vwap_session",
            "vwap_dev_pct", "realized_vol_30", "spread_bps", "book_imbalance", "minutes_since_open",
            "time_of_day"]
    a = full[full["ts_utc"] <= cutoff][cols].sort_values(["symbol", "ts_utc"]).reset_index(drop=True)
    b = trunc[cols].sort_values(["symbol", "ts_utc"]).reset_index(drop=True)
    assert len(a) == len(b) and len(a) > 0
    pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-12, atol=1e-12)


def test_synthetic_features_have_expected_shape_and_raw_adjusted_split(cfg, synth_frames):
    adj, raw, quotes = synth_frames
    feat = compute_features(adj, raw_bars=raw, quotes=quotes, cfg=cfg, calendar=CAL)
    assert len(feat) == len(adj)
    assert set(feat["symbol"].unique()) == {"SPY", "QQQ"}
    assert feat["session_date"].nunique() == 6
    assert not feat.duplicated(["symbol", "ts_utc"]).any()
    # 2025-03-21 is an ex-dividend date for SPY and QQQ. Adjusted bars are reduced
    # for the distribution *before* the ex-date (total-return continuity); on and
    # after the ex-date execution (raw) and research (adjusted) prices coincide.
    ex = feat[feat["session_date"] == pd.Timestamp("2025-03-21").date()]
    assert np.allclose(ex["close"], ex["raw_close"], atol=1e-9)
    pre = feat[feat["session_date"] == pd.Timestamp("2025-03-20").date()]
    assert ((pre["raw_close"] - pre["close"]) > 0.5).all()
    spy_pre = pre[pre["symbol"] == "SPY"]
    assert (spy_pre["raw_close"] - spy_pre["close"]).iloc[0] == pytest.approx(1.70, abs=0.05)
    # adjusted and raw open/close are carried side by side
    assert feat["raw_open"].notna().all() and feat["raw_volume"].notna().all()
    # quote-derived features are populated for every bar (synthetic quotes exist at each close)
    assert feat["spread_bps"].notna().all()
    assert feat["book_imbalance"].notna().all()
    assert (feat["spread_bps"] > 0).all()
    # warm-up NaNs are confined to early bars
    assert feat["sma_50"].isna().sum() > 0
    assert feat["realized_vol_30"].isna().sum() > 0
    assert feat.loc[feat.index[-1], "sma_50"] == feat.loc[feat.index[-1], "sma_50"]  # finite at the end
    assert feat["time_of_day"].between(0.0, 1.0).all()


def test_compute_features_validates_inputs(cfg):
    with pytest.raises(ValueError):
        compute_features(pd.DataFrame(), cfg=cfg)
    bars = _session_bars(pd.Timestamp("2025-01-02").date(), n=3)
    dup = pd.concat([bars, bars], ignore_index=True)
    with pytest.raises(ValueError):
        compute_features(dup, cfg=cfg)
    # only unadjusted rows supplied -> no adjusted research bars
    bad = bars.copy()
    bad["is_adjusted"] = False
    with pytest.raises(ValueError):
        compute_features(bad, cfg=cfg)
    # mixed intervals rejected
    mixed = bars.copy()
    mixed.loc[0, "interval"] = "5m"
    with pytest.raises(ValueError):
        compute_features(mixed, cfg=cfg)


# ------------------------------------------------------------------------ feature store
def test_features_long_format_roundtrip_and_warehouse_store(cfg, warehouse, synth_frames):
    adj, raw, quotes = synth_frames
    feat = compute_features(adj, raw_bars=raw, quotes=quotes, cfg=cfg, calendar=CAL)
    # 2 symbols x 6 sessions x 390 bars
    assert len(feat) == 2 * 6 * 390

    chosen = ["sma_20", "rsi_14", "spread_bps", "book_imbalance", "time_of_day"]
    long = features_to_long(feat, feature_set="unit_test", value_vars=chosen)
    expected_rows = int(feat[chosen].notna().to_numpy().sum())
    assert len(long) == expected_rows
    assert set(long.columns) == {"symbol", "ts_utc", "feature_set", "feature_name", "value", "session_date"}
    assert set(long["feature_name"].unique()) == set(chosen)

    wide = pivot_features(long)
    sample = feat[(feat["symbol"] == "SPY")].iloc[-20:][["symbol", "ts_utc", *chosen]]
    merged = sample.merge(wide, on=["symbol", "ts_utc"], suffixes=("", "_pivot"), how="left")
    for c in chosen:
        assert np.allclose(merged[c], merged[f"{c}_pivot"], equal_nan=True, rtol=1e-12, atol=1e-12)

    summary = store_features(warehouse, feat, cfg=cfg, feature_set=FEATURE_SET, parquet=True, write_sql=True)
    assert summary["long_rows"] > 0
    assert summary["sql_rows"] == summary["long_rows"]
    assert summary["wide_rows"] == len(feat)
    assert summary["features"] == len(FEATURE_COLUMNS)
    n_sql = warehouse.sql.query_one("SELECT COUNT(*) FROM features WHERE feature_set = 'core_v1'")
    assert int(n_sql) == summary["long_rows"]
    # Parquet partitions written per session
    pq_files = list((warehouse.parquet.root / "features").glob("date=*/data.parquet"))
    assert len(pq_files) == 6

    loaded = load_features_long(warehouse, symbols=["SPY"])
    assert set(loaded["symbol"].unique()) == {"SPY"}
    wide_pq = pivot_features(loaded)
    assert "sma_20" in wide_pq.columns
    assert len(wide_pq) == 6 * 390
    # store again (upsert idempotent): row count does not change
    again = store_features(warehouse, feat, cfg=cfg, feature_set=FEATURE_SET, parquet=True, write_sql=True)
    assert int(warehouse.sql.query_one("SELECT COUNT(*) FROM features")) == again["sql_rows"]

    # store_features without parquet only writes SQL
    summary_sql = store_features(warehouse, feat.iloc[:390], cfg=cfg, feature_set="sql_only", parquet=False,
                                 write_sql=True)
    assert summary_sql["sql_rows"] == summary_sql["long_rows"]
