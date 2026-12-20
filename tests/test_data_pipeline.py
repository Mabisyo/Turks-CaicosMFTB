"""Phase 1 data-pipeline tests: synthetic source, warehouse, vendor adapters,
universe selection and the macro-event calendar.

All vendor tests use in-process fakes: no network access or credentials needed.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from etf_system.data.corporate_actions import DIVIDEND, SPLIT, CorporateAction, frame_to_actions
from etf_system.data.ingest import (
    AlpacaDataSource,
    DataSourceError,
    DatabentoDataSource,
    MissingCredentialsError,
    canonicalize_bars,
    ingest_bars_frame,
    ingest_csv,
    ingest_synthetic,
    load_fundamentals_seed,
    write_reference_data,
)
from etf_system.data.store import (
    DataWarehouse,
    DuckDBWarehouse,
    ParquetStore,
    apply_migrations,
)
from etf_system.data.synthetic import generate_synthetic_data, synthetic_corporate_actions
from etf_system.data.universe import (
    Instrument,
    LiquidityMetrics,
    UniverseFilter,
    compute_liquidity_metrics,
    load_instruments,
)
from etf_system.events import EventCalendar, event_blackout_mask
from etf_system.timeutils import UTC, ExchangeCalendar

UTC_TZ = timezone.utc


# ------------------------------------------------------------------- synthetic
@pytest.fixture(scope="module")
def small_synth():
    return generate_synthetic_data(["SPY", "QQQ", "XLK"], n_days=4, end_date="2025-04-17", seed=11)


def test_synthetic_is_deterministic_and_labelled(small_synth):
    again = generate_synthetic_data(["SPY", "QQQ", "XLK"], n_days=4, end_date="2025-04-17", seed=11)
    assert (small_synth["bars"]["close"].to_numpy() == again["bars"]["close"].to_numpy()).all()
    other = generate_synthetic_data(["SPY", "QQQ", "XLK"], n_days=4, end_date="2025-04-17", seed=12)
    assert not (small_synth["bars"]["close"].to_numpy() == other["bars"]["close"].to_numpy()).all()
    assert (small_synth["bars"]["source"] == "synthetic").all()
    assert (small_synth["quotes"]["source"] == "synthetic").all()


def test_synthetic_schema_and_ohlc_invariants(small_synth):
    bars = small_synth["bars"]
    raw = bars[~bars["is_adjusted"]]
    adj = bars[bars["is_adjusted"]]
    assert len(raw) == len(adj) == 3 * 390 * 4
    assert raw["ts_utc"].dt.tz is not None
    # The generated window includes the XLK 2:1 split on 2025-04-15 and DIA-like
    # dividends; here only XLK has an action in range.
    acts = small_synth["corporate_actions"]
    assert set(acts["action_type"]) == {SPLIT}
    assert acts.iloc[0]["symbol"] == "XLK" and acts.iloc[0]["ex_date"] == date(2025, 4, 15)
    # Raw bars are split-unadjusted: a ~50% drop across the ex-date.
    xlk_raw = raw[raw["symbol"] == "XLK"].sort_values("ts_utc")
    pre = xlk_raw[xlk_raw["session_date"] == date(2025, 4, 14)]["close"].iloc[-1]
    post = xlk_raw[xlk_raw["session_date"] == date(2025, 4, 15)]["open"].iloc[0]
    assert post / pre < 0.6
    # Adjusted bars are continuous: no 30% gap.
    xlk_adj = adj[adj["symbol"] == "XLK"].sort_values("ts_utc")
    rets = xlk_adj["close"].pct_change().dropna().abs()
    assert rets.max() < 0.05
    # OHLC invariants for every bar.
    for df in (raw, adj):
        assert (df["high"] >= df[["open", "close"]].max(axis=1) - 1e-9).all()
        assert (df["low"] <= df[["open", "close"]].min(axis=1) + 1e-9).all()
        assert (df["volume"] > 0).all() and (df["low"] > 0).all()
    # On the ex-date and after, raw and adjusted volumes coincide (post-split
    # share count is the real traded count). On pre-split bars the adjusted
    # volume is scaled up by the split ratio so dollar volume is continuous.
    v_raw = xlk_raw[xlk_raw["session_date"] == date(2025, 4, 15)]["volume"].iloc[0]
    v_adj = xlk_adj[xlk_adj["session_date"] == date(2025, 4, 15)]["volume"].iloc[0]
    assert v_raw == pytest.approx(v_adj)
    pre_raw = xlk_raw[xlk_raw["session_date"] == date(2025, 4, 14)]["volume"].iloc[0]
    pre_adj = xlk_adj[xlk_adj["session_date"] == date(2025, 4, 14)]["volume"].iloc[0]
    assert pre_adj == pytest.approx(2.0 * pre_raw, rel=0.02)
    # Quotes: positive, ask > bid, one per bar close.
    q = small_synth["quotes"]
    assert (q["ask"] > q["bid"]).all() and (q["bid"] > 0).all()
    assert len(q) == len(raw)
    # No bars outside the regular session.
    cal = ExchangeCalendar()
    for d, g in raw.groupby("session_date"):
        o_utc, c_utc = cal.session_bounds_utc(d)
        assert g["ts_utc"].min() >= pd.Timestamp(o_utc)
        assert g["ts_utc"].max() < pd.Timestamp(c_utc)


def test_synthetic_actions_in_full_window():
    cal = ExchangeCalendar()
    d = cal.trading_days(date(2025, 4, 1), date(2025, 4, 30))
    acts = synthetic_corporate_actions(["SPY", "XLK"], date(2025, 1, 1), date(2025, 6, 30))
    kinds = {(a.symbol, a.action_type) for a in acts}
    assert ("XLK", SPLIT) in kinds and ("SPY", DIVIDEND) in kinds
    split = [a for a in acts if a.action_type == SPLIT][0]
    assert split.ex_date == date(2025, 4, 15) and split.value == 2.0
    assert d  # trading days available
    # A single-day window with no actions yields an empty action frame.
    assert len(synthetic_corporate_actions(["SPY"], date(2025, 1, 2), date(2025, 1, 3))) == 0
    assert cal.is_trading_day(date(2025, 4, 15))


# ------------------------------------------------------------------- warehouse
def test_migrations_create_all_tables(warehouse):
    tables = set(warehouse.sql.table_names())
    expected = {
        "instruments", "bars", "quotes", "trades", "corporate_actions", "fundamentals",
        "features", "signals", "orders", "fills", "positions", "pnl", "risk_events",
        "kill_switch_events", "account_snapshots", "logs", "alerts", "data_quality",
        "event_calendar", "paper_days", "heartbeats", "system_state", "ml_models",
        "backtest_runs", "schema_migrations",
    }
    assert expected <= tables
    applied = warehouse.sql.query_df("SELECT version FROM schema_migrations ORDER BY version")["version"].tolist()
    assert applied == ["0001_core", "0002_indexes"]
    # Re-running migrations is a no-op.
    conn = warehouse.sql.conn
    assert apply_migrations(conn, warehouse.sql.migrations_dir) == []


def test_upsert_and_parquet_round_trip(warehouse):
    df = pd.DataFrame(
        {
            "symbol": ["SPY", "SPY"],
            "interval": ["1m", "1m"],
            "ts_utc": pd.to_datetime(["2025-01-02T14:30:00Z", "2025-01-02T14:31:00Z"], utc=True),
            "ts_et": pd.to_datetime(["2025-01-02T09:30:00-05:00", "2025-01-02T09:31:00-05:00"], utc=True),
            "session_date": [date(2025, 1, 2), date(2025, 1, 2)],
            "open": [500.0, 500.5], "high": [501.0, 501.0], "low": [499.5, 500.0],
            "close": [500.5, 500.2], "volume": [1000.0, 2000.0], "vwap": [500.2, 500.6],
            "is_adjusted": [False, False], "source": ["test", "test"],
        }
    )
    assert warehouse.write("bars", df, dataset="bars", date_col="session_date") == 2
    # Upsert with changed values replaces rather than duplicates.
    df2 = df.iloc[[0]].copy()
    df2["close"] = 500.9
    warehouse.write("bars", df2, dataset="bars", date_col="session_date")
    assert warehouse.sql.query_one("SELECT COUNT(*) FROM bars") == 2
    assert warehouse.sql.query_one("SELECT close FROM bars WHERE ts_utc = ?", [datetime(2025, 1, 2, 14, 30, tzinfo=UTC)]) == pytest.approx(500.9)
    # Parquet round-trip preserves UTC timestamps and rows.
    pq = warehouse.parquet.read("bars")
    assert len(pq) == 2
    assert str(pq["ts_utc"].dt.tz) == "UTC"
    assert set(pq["symbol"]) == {"SPY"}
    assert pq["close"].max() == pytest.approx(500.9)
    assert "bars" in warehouse.parquet.datasets()
    # Unknown table / column raise clear errors.
    with pytest.raises(Exception):
        warehouse.write("not_a_table", df)
    bad = df.assign(nonexistent_col=1)
    with pytest.raises(Exception):
        warehouse.sql.upsert_df("bars", bad)
    # Insert-ignore semantics for duplicate primary keys.
    n = warehouse.sql.insert_df("bars", df, ignore_conflicts=True)
    assert n == 2
    assert warehouse.sql.query_one("SELECT COUNT(*) FROM bars") == 2


def test_parquet_store_partitioning(tmp_path):
    store = ParquetStore(tmp_path / "pq")
    df = pd.DataFrame(
        {
            "symbol": ["SPY", "QQQ", "SPY"],
            "session_date": [date(2025, 1, 2), date(2025, 1, 2), date(2025, 1, 3)],
            "value": [1.0, 2.0, 3.0],
            "ts_utc": pd.to_datetime(["2025-01-02T14:30:00Z", "2025-01-02T14:30:00Z", "2025-01-03T14:30:00Z"], utc=True),
        }
    )
    paths = store.write("features", df)
    assert len(paths) == 2
    assert store.partition_path("features", "2025-01-02").exists()
    # Re-writing a date replaces that partition only.
    df_new = df[df["session_date"] == date(2025, 1, 3)].assign(value=9.0)
    store.write("features", df_new)
    out = store.read("features")
    assert len(out) == 3 and out["value"].max() == 9.0
    sub = store.read("features", symbols=["QQQ"])
    assert len(sub) == 1 and sub["symbol"].iloc[0] == "QQQ"
    # Missing dataset returns an empty frame.
    assert store.read("missing").empty
    # Dataset without a date column goes to date=all.
    p = store.write("misc", pd.DataFrame({"a": [1, 2]}), date_col=None)
    assert p[0].parent.name == "date=all"
    assert len(store.read("misc")) == 2


# ------------------------------------------------------------------- ingestion
def test_reference_data(warehouse, cfg):
    counts = write_reference_data(warehouse, cfg)
    assert counts["instruments"] == 23
    assert counts["fundamentals"] == 17
    assert counts["events"] == 17
    inst = warehouse.sql.query_df("SELECT symbol, leveraged, inverse, group_name FROM instruments")
    assert inst.set_index("symbol").loc["TQQQ", "leveraged"] == True  # noqa: E712
    assert inst.set_index("symbol").loc["SPY", "leveraged"] == False  # noqa: E712
    fund = load_fundamentals_seed(cfg)
    assert {"forward_pe", "pb", "beta", "dividend_yield", "profit_margin"} <= set(fund.columns)
    assert fund["source"].eq("seed").all()
    ev = warehouse.sql.query_df("SELECT * FROM event_calendar ORDER BY event_ts_utc")
    assert len(ev) == 17
    # 08:30 ET maps to 13:30 UTC in winter (EST) and 12:30 UTC in summer (EDT).
    cpi = ev[ev["event_type"] == "CPI"]
    assert pd.Timestamp(cpi.iloc[0]["event_ts_utc"]).tz_convert("UTC").hour == 13     # 2025-02-12
    june_cpi = cpi[pd.to_datetime(cpi["event_ts_utc"]).dt.tz_convert("America/New_York").dt.date == date(2025, 6, 11)]
    assert len(june_cpi) == 1
    assert pd.Timestamp(june_cpi.iloc[0]["event_ts_utc"]).tz_convert("UTC").hour == 12


def test_ingest_bars_frame_full_pipeline(warehouse, cfg, small_synth):
    raw = small_synth["bars"][~small_synth["bars"]["is_adjusted"]]
    actions = frame_to_actions(small_synth["corporate_actions"])
    summary = ingest_bars_frame(warehouse, cfg, raw, source="synthetic", quotes=small_synth["quotes"], actions=actions)
    assert summary["raw_bars"] == len(raw)
    assert summary["quality_passed"] is True
    assert warehouse.sql.query_one("SELECT COUNT(*) FROM bars") == 2 * len(raw)
    assert warehouse.sql.query_one("SELECT COUNT(*) FROM bars WHERE is_adjusted") == len(raw)
    assert warehouse.sql.query_one("SELECT COUNT(*) FROM quotes") == len(small_synth["quotes"])
    assert warehouse.sql.query_one("SELECT COUNT(*) FROM corporate_actions") == 1
    assert warehouse.sql.query_one("SELECT COUNT(DISTINCT source) FROM bars") == 1
    # Adjusted bars in the warehouse match the in-memory adjustment.
    adj_sql = warehouse.sql.query_df("SELECT ts_utc, close FROM bars WHERE symbol='XLK' AND is_adjusted ORDER BY ts_utc")
    adj_mem = small_synth["bars"][(small_synth["bars"]["is_adjusted"]) & (small_synth["bars"]["symbol"] == "XLK")].sort_values("ts_utc")
    assert np.allclose(adj_sql["close"].to_numpy(), adj_mem["close"].to_numpy())
    # Parquet mirrors SQL.
    assert len(warehouse.parquet.read("bars")) == 2 * len(raw)
    assert len(warehouse.parquet.read("quotes")) == len(small_synth["quotes"])
    # Re-ingesting the same raw data is idempotent (upsert by primary key).
    summary2 = ingest_bars_frame(warehouse, cfg, raw, source="synthetic", quotes=small_synth["quotes"], actions=actions)
    assert summary2["quality_passed"] is True
    assert warehouse.sql.query_one("SELECT COUNT(*) FROM bars") == 2 * len(raw)
    assert warehouse.sql.query_one("SELECT COUNT(*) FROM quotes") == len(small_synth["quotes"])


def test_ingest_synthetic_small(warehouse, cfg):
    summary = ingest_synthetic(warehouse, cfg, symbols=["SPY", "QQQ", "TQQQ"], n_days=2, end_date="2025-06-30", seed=3)
    assert summary["symbols"] == ["QQQ", "SPY", "TQQQ"]
    assert summary["quality_passed"] is True
    # Leveraged ETF TQQQ is rejected by the universe filter; SPY/QQQ pass.
    assert set(summary["universe_selected"]) == {"SPY", "QQQ"}
    assert "leveraged" in summary["universe_rejected"]["TQQQ"]
    # Reference data was written as part of the ingestion.
    assert warehouse.sql.query_one("SELECT COUNT(*) FROM instruments") == 23
    assert warehouse.sql.query_one("SELECT COUNT(*) FROM fundamentals") == 17
    # Universe metrics computed from the stored data.
    bars = warehouse.parquet.read("bars")
    quotes = warehouse.parquet.read("quotes")
    metrics = compute_liquidity_metrics(bars, quotes)
    assert metrics["SPY"].adv_shares > 1_000_000
    assert metrics["SPY"].adv_dollars > metrics["SPY"].adv_shares * 10
    assert metrics["SPY"].median_spread_bps < 5
    assert metrics["SPY"].n_days == 2
    assert np.isfinite(metrics["QQQ"].last_price)


def test_canonicalize_bars_column_mapping():
    df = pd.DataFrame(
        {
            "symbol": ["spy", "spy"],
            "timestamp": ["2025-01-02T14:30:00Z", "2025-01-02T14:31:00Z"],
            "o": [1.0, 2.0], "h": [1.5, 2.5], "l": [0.5, 1.5], "c": [1.2, 2.2], "v": [10.0, 20.0],
        }
    )
    out = canonicalize_bars(df, interval="1m", source="unit")
    assert list(out.columns) == [
        "symbol", "interval", "ts_utc", "ts_et", "session_date", "open", "high", "low", "close",
        "volume", "vwap", "trades", "is_adjusted", "adj_factor", "source", "ingested_at",
    ]
    assert out["symbol"].tolist() == ["SPY", "SPY"]
    assert (out["is_adjusted"] == False).all()  # noqa: E712
    # 14:30 UTC in January is 09:30 ET.
    assert out["session_date"].iloc[0] == date(2025, 1, 2)
    assert out["ts_et"].iloc[0].hour == 9
    assert out["vwap"].iloc[0] == pytest.approx((1.5 + 0.5 + 1.2) / 3)
    assert canonicalize_bars(pd.DataFrame()).empty


def test_ingest_csv(warehouse, cfg, tmp_path):
    rows = []
    cal = ExchangeCalendar()
    ts = cal.bar_timestamps_utc(date(2025, 6, 10), 1)
    rng = np.random.default_rng(2)
    close = 400 + np.cumsum(rng.normal(0, 0.02, len(ts)))
    for i, t in enumerate(ts):
        rows.append({"symbol": "SPY", "timestamp": t.isoformat(), "open": close[i], "high": close[i] + 0.05,
                     "low": close[i] - 0.05, "close": close[i] + 0.01, "volume": 5000})
    p = tmp_path / "spy_1m.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    q = pd.DataFrame(rows)[["symbol", "timestamp", "open", "high", "low", "close"]].rename(
        columns={"timestamp": "ts_utc", "open": "bid", "high": "ask", "low": "bid_size", "close": "ask_size"}
    )
    q["ts_utc"] = q["ts_utc"].astype(str)
    qp = tmp_path / "quotes.csv"
    q.to_csv(qp, index=False)
    summary = ingest_csv(warehouse, cfg, p, quotes_csv=qp)
    assert summary["raw_bars"] == len(ts)
    assert summary["quality_passed"] is True
    assert summary["quotes"] == len(ts)
    assert warehouse.sql.query_one("SELECT COUNT(*) FROM bars WHERE is_adjusted AND source='csv'") == len(ts)


# ------------------------------------------------------------------- vendor: Alpaca
class _Resp:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status_code = status
        self.text = str(payload)

    def json(self):
        return self._payload


class _MockSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append({"url": url, "params": dict(params or {}), "headers": headers})
        return self.responses.pop(0)


def test_alpaca_adapter_requires_credentials(monkeypatch):
    monkeypatch.delenv("APCA_API_KEY_ID", raising=False)
    monkeypatch.delenv("APCA_API_SECRET_KEY", raising=False)
    with pytest.raises(MissingCredentialsError):
        AlpacaDataSource()


def test_alpaca_adapter_bars_pagination_and_quotes():
    page1 = {
        "bars": {
            "SPY": [
                {"t": "2025-06-10T13:30:00Z", "o": 500.0, "h": 500.5, "l": 499.8, "c": 500.2, "v": 1000, "n": 5, "vw": 500.1},
            ]
        },
        "next_page_token": "tok-2",
    }
    page2 = {
        "bars": {
            "SPY": [
                {"t": "2025-06-10T13:31:00Z", "o": 500.2, "h": 500.6, "l": 500.1, "c": 500.4, "v": 1200, "n": 7, "vw": 500.3},
            ],
            "QQQ": [
                {"t": "2025-06-10T13:30:00Z", "o": 450.0, "h": 450.5, "l": 449.5, "c": 450.2, "v": 2000, "n": 9, "vw": 450.1},
            ],
        },
        "next_page_token": None,
    }
    quotes = {
        "quotes": {
            "SPY": [
                {"t": "2025-06-10T13:30:01Z", "bp": 500.19, "ap": 500.21, "bs": 300, "as": 400, "bx": "P", "ax": "P"},
            ]
        },
        "next_page_token": None,
    }
    sess = _MockSession([_Resp(page1), _Resp(page2), _Resp(quotes)])
    ds = AlpacaDataSource("key", "secret", session=sess, base_url="https://data.example")
    bars = ds.fetch_bars(["SPY", "QQQ"], datetime(2025, 6, 10, 13, 30, tzinfo=UTC), datetime(2025, 6, 10, 20, 0, tzinfo=UTC),
                         timeframe="1Min", adjustment="raw", feed="iex")
    assert len(bars) == 3
    assert set(bars["symbol"]) == {"SPY", "QQQ"}
    assert bars["source"].iloc[0] == "alpaca:raw:iex"
    assert sess.calls[0]["url"] == "https://data.example/v2/stocks/bars"
    assert sess.calls[0]["params"]["symbols"] == "SPY,QQQ"
    assert sess.calls[0]["params"]["feed"] == "iex"
    assert sess.calls[0]["params"]["start"] == "2025-06-10T13:30:00Z"
    assert sess.calls[0]["headers"]["APCA-API-KEY-ID"] == "key"
    assert sess.calls[1]["params"]["page_token"] == "tok-2"
    assert "page_token" not in sess.calls[0]["params"]
    # Raw bars are unadjusted and session-dated in exchange time.
    assert (bars["is_adjusted"] == False).all()  # noqa: E712
    assert bars["session_date"].iloc[0] == date(2025, 6, 10)
    # Quotes mapping.
    q = ds.fetch_quotes(["SPY"], "2025-06-10T13:30:00Z", "2025-06-10T13:31:00Z", feed="iex")
    assert len(q) == 1
    assert q["bid"].iloc[0] == 500.19 and q["ask"].iloc[0] == 500.21 and q["bid_size"].iloc[0] == 300
    assert q["source"].iloc[0] == "alpaca:iex"


def test_alpaca_adapter_errors():
    sess = _MockSession([_Resp({"message": "forbidden"}, status=403)])
    ds = AlpacaDataSource("key", "secret", session=sess)
    with pytest.raises(DataSourceError, match="403"):
        ds.fetch_bars(["SPY"], "2025-06-10T13:30:00Z", "2025-06-10T14:00:00Z")
    # Missing next_page_token stops pagination; a flat list payload is accepted.
    flat = {"bars": [{"S": "SPY", "t": "2025-06-10T13:30:00Z", "o": 1, "h": 1, "l": 1, "c": 1, "v": 10}]}
    ds2 = AlpacaDataSource("k", "s", session=_MockSession([_Resp(flat)]))
    out = ds2.fetch_bars(["SPY"], "2025-06-10T13:30:00Z", "2025-06-10T14:00:00Z")
    assert len(out) == 1 and out["symbol"].iloc[0] == "SPY"


def test_alpaca_corporate_actions_mapping():
    payload = {
        "announcements": [
            {
                "symbol": "SPY",
                "ex_date": "2025-06-20",
                "corporate_actions": {
                    "dividend": {"cash": 1.75, "dividend_type": "cash"},
                    "split": {"new_rate": 2, "old_rate": 1},
                },
            },
            {"symbol": "QQQ", "ex_date": "2025-06-23", "corporate_actions": {"dividend": {"cash": 0.75}}},
        ]
    }
    ds = AlpacaDataSource("k", "s", session=_MockSession([_Resp(payload)]))
    acts = ds.fetch_corporate_actions(["SPY", "QQQ"], "2025-01-01", "2025-06-30")
    kinds = sorted((a.symbol, a.action_type, a.value) for a in acts)
    assert kinds == [("QQQ", DIVIDEND, 0.75), ("SPY", DIVIDEND, 1.75), ("SPY", SPLIT, 2.0)]
    assert all(a.source == "alpaca" for a in acts)


def test_ingest_alpaca_with_fake_source(warehouse, cfg):
    class FakeAlpaca:
        def fetch_bars(self, symbols, start, end, **kw):
            out = []
            rng = np.random.default_rng(4)
            for sym, px in (("SPY", 500.0), ("QQQ", 450.0)):
                for i, t in enumerate(ExchangeCalendar().bar_timestamps_utc(date(2025, 6, 10), 1)):
                    c = px + 0.5 * np.sin(i / 20)
                    out.append({"symbol": sym, "ts_utc": t, "open": c, "high": c + 0.05, "low": c - 0.05,
                                "close": c, "volume": 1000 + i})
            return canonicalize_bars(pd.DataFrame(out), interval="1m", source="alpaca:raw:iex")

        def fetch_corporate_actions(self, symbols, start, end):
            raise DataSourceError("endpoint unavailable on this plan")

        def fetch_quotes(self, symbols, start, end, **kw):
            ts = pd.to_datetime(ExchangeCalendar().bar_timestamps_utc(date(2025, 6, 10), 1), utc=True)
            frames = []
            for sym, px in (("SPY", 500.0), ("QQQ", 450.0)):
                frames.append(pd.DataFrame({"symbol": sym, "ts_utc": ts, "bid": px - 0.01, "ask": px + 0.01,
                                            "bid_size": 100.0, "ask_size": 100.0, "last": px,
                                            "exchange": "IEX", "source": "alpaca:iex"}))
            return pd.concat(frames, ignore_index=True)

    from etf_system.data.ingest import ingest_alpaca

    summary = ingest_alpaca(warehouse, cfg, ["SPY", "QQQ"], datetime(2025, 6, 10, 13, 30, tzinfo=UTC),
                            datetime(2025, 6, 10, 20, 0, tzinfo=UTC), source=FakeAlpaca())
    assert summary["raw_bars"] == 2 * 390
    assert summary["quality_passed"] is True
    assert summary["quotes"] == 390 * 2
    # Corporate-actions endpoint failure falls back to stored actions (none here).
    assert "corporate_actions" not in summary
    # Both raw and locally adjusted research bars are stored and labelled with
    # the ingestion source; is_adjusted distinguishes them.
    assert warehouse.sql.query_one("SELECT COUNT(*) FROM bars WHERE source='alpaca:iex'") == 2 * 2 * 390
    assert warehouse.sql.query_one("SELECT COUNT(*) FROM bars WHERE source='alpaca:iex' AND is_adjusted") == 2 * 390
    assert warehouse.sql.query_one("SELECT COUNT(*) FROM bars WHERE source='alpaca:iex' AND NOT is_adjusted") == 2 * 390


# ------------------------------------------------------------------- vendor: Databento mapping
def test_databento_mapping_fixed_point():
    bars = pd.DataFrame(
        {
            "symbol": ["SPY", "QQQ"],
            "ts_event": pd.to_datetime(["2025-06-10T13:30:00Z", "2025-06-10T13:31:00Z"], utc=True),
            "open": [500_000_000_000, 500_100_000_000],
            "high": [500_500_000_000, 500_300_000_000],
            "low": [499_800_000_000, 500_050_000_000],
            "close": [500_200_000_000, 500_250_000_000],
            "volume": [1000, 1200],
        }
    )
    out = DatabentoDataSource.map_bars(bars, source="databento:ohlcv-1m")
    assert out["open"].iloc[0] == pytest.approx(500.0)
    assert out["close"].iloc[1] == pytest.approx(500.25)
    assert out["source"].iloc[0] == "databento:ohlcv-1m"
    quotes = pd.DataFrame(
        {
            "symbol": ["SPY"], "ts_event": pd.to_datetime(["2025-06-10T13:30:01Z"], utc=True),
            "bid_px_00": [500_190_000_000], "ask_px_00": [500_210_000_000],
            "bid_sz_00": [300], "ask_sz_00": [400],
        }
    )
    q = DatabentoDataSource.map_quotes(quotes)
    assert q["bid"].iloc[0] == pytest.approx(500.19) and q["ask"].iloc[0] == pytest.approx(500.21)
    trades = pd.DataFrame(
        {
            "symbol": ["SPY"], "ts_event": pd.to_datetime(["2025-06-10T13:30:02Z"], utc=True),
            "price": [500_200_000_000], "size": [100], "publisher_id": [1], "flags": [0],
        }
    )
    t = DatabentoDataSource.map_trades(trades)
    assert t["price"].iloc[0] == pytest.approx(500.2) and t["size"].iloc[0] == 100
    # Empty frames yield empty canonical frames.
    assert DatabentoDataSource.map_bars(pd.DataFrame()).empty
    assert DatabentoDataSource.map_quotes(pd.DataFrame()).empty
    assert DatabentoDataSource.map_trades(pd.DataFrame()).empty


def test_databento_adapter_requires_key(monkeypatch):
    monkeypatch.delenv("DATABENTO_API_KEY", raising=False)
    with pytest.raises(MissingCredentialsError):
        DatabentoDataSource()


# ------------------------------------------------------------------- universe
def test_universe_filter_rules():
    cfg_inst = {
        "SPY": Instrument("SPY", "SPDR S&P 500", sector="Broad", group="sp500"),
        "IVV": Instrument("IVV", "iShares Core S&P 500", sector="Broad", group="sp500"),
        "TQQQ": Instrument("TQQQ", "UltraPro QQQ", leveraged=True),
        "SQQQ": Instrument("SQQQ", "UltraPro Short QQQ", leveraged=True, inverse=True),
        "VXX": Instrument("VXX", "iPath ETN", etn=True),
        "XBI": Instrument("XBI", "Biotech", sector="Health"),
    }
    f = UniverseFilter(
        {"min_adv_shares": 1_000_000, "min_adv_dollars": 50_000_000, "max_spread_bps": 5.0,
         "min_price": 10.0, "exclude_leveraged": True, "exclude_inverse": True, "exclude_etns": True}
    )
    m = {
        "SPY": LiquidityMetrics("SPY", adv_shares=70e6, adv_dollars=35e9, median_spread_bps=0.4, last_price=520.0, n_days=20),
        "IVV": LiquidityMetrics("IVV", adv_shares=6e6, adv_dollars=3e9, median_spread_bps=0.6, last_price=522.0, n_days=20),
        "TQQQ": LiquidityMetrics("TQQQ", adv_shares=80e6, adv_dollars=5e9, median_spread_bps=0.5, last_price=60.0, n_days=20),
        "SQQQ": LiquidityMetrics("SQQQ", adv_shares=40e6, adv_dollars=0.3e9, median_spread_bps=0.7, last_price=8.0, n_days=20),
        "VXX": LiquidityMetrics("VXX", adv_shares=50e6, adv_dollars=1e9, median_spread_bps=0.8, last_price=20.0, n_days=20),
        "XBI": LiquidityMetrics("XBI", adv_shares=8e6, adv_dollars=0.7e9, median_spread_bps=12.0, last_price=90.0, n_days=20),
        "ILLQ": LiquidityMetrics("ILLQ", adv_shares=1000, adv_dollars=10_000, median_spread_bps=30.0, last_price=5.0, n_days=20),
    }
    sel = f.select(cfg_inst, m, candidates=list(m.keys()) + ["UNKNOWN"])
    assert sel.selected == ["SPY", "IVV"]
    rej = sel.rejected
    assert "leveraged" in rej["TQQQ"]
    assert "leveraged" in rej["SQQQ"] and "inverse" in rej["SQQQ"] and "price<10" in rej["SQQQ"]
    assert "etn" in rej["VXX"]
    assert any(r.startswith("spread_bps") for r in rej["XBI"])
    assert "not_in_instrument_master" in rej["UNKNOWN"]
    assert {"adv_shares", "adv_dollars", "price", "spread_bps"} <= {r.replace(">", "<").split("<")[0] for r in rej["ILLQ"]}
    # Without liquidity metrics only product-type filters apply.
    sel2 = f.select(cfg_inst)
    assert "TQQQ" not in sel2.selected and "VXX" not in sel2.selected and "SPY" in sel2.selected
    assert "XBI" in sel2.selected
    explain = sel.explain()
    assert len(explain) == len(m) + 1
    assert set(explain[explain["selected"]]["symbol"]) == {"SPY", "IVV"}
    # Config-driven helper loads the 23 configured instruments.
    from etf_system.config import load_config

    insts = load_instruments(load_config("backtest", apply_env=False))
    assert "SPY" in insts and insts["XLK"].group == "sector_tech" and insts["TQQQ"].leveraged


# ------------------------------------------------------------------- events
def test_event_calendar_and_blackout(monkeypatch):
    cal = EventCalendar.from_yaml("configs/events.yaml")
    assert len(cal.events) >= 15
    # FOMC 2025-06-18 14:00 ET == 18:00 UTC.
    ev = [e for e in cal.events if e.event_type == "FOMC" and e.ts_utc.astimezone(timezone.utc).date() == date(2025, 6, 18)][0]
    assert ev.ts_utc.hour == 18
    # Blackout [ts-15m, ts+30m].
    assert cal.in_blackout(ev.ts_utc - timedelta(minutes=15), 15, 30) is not None
    assert cal.in_blackout(ev.ts_utc + timedelta(minutes=30), 15, 30) is not None
    assert cal.in_blackout(ev.ts_utc - timedelta(minutes=16), 15, 30) is None
    assert cal.in_blackout(ev.ts_utc + timedelta(minutes=31), 15, 30) is None
    assert cal.in_blackout(ev.ts_utc, 15, 30).event_type == "FOMC"
    # next_event and events_on.
    nxt = cal.next_event(ev.ts_utc - timedelta(days=1))
    assert nxt is not None and nxt.ts_utc >= ev.ts_utc - timedelta(days=1)
    assert all(e.ts_utc.astimezone(timezone.utc).date() == date(2025, 6, 18) for e in cal.events_on(date(2025, 6, 18)))
    # Vectorised mask.
    seq = pd.to_datetime([ev.ts_utc - timedelta(minutes=20), ev.ts_utc - timedelta(minutes=14),
                          ev.ts_utc + timedelta(minutes=10), ev.ts_utc + timedelta(minutes=40)], utc=True)
    mask = event_blackout_mask(seq, cal, 15, 30).tolist()
    assert mask == [False, True, True, False]
    # High-impact filter and empty calendar.
    low = EventCalendar([type(ev)(ev.ts_utc, "OTHER", "low", "low impact")])
    assert low.in_blackout(ev.ts_utc, 15, 30) is None
    assert low.in_blackout(ev.ts_utc, 15, 30, high_impact_only=False) is not None
    empty = EventCalendar([])
    assert empty.in_blackout(ev.ts_utc, 15, 30) is None and empty.to_frame().empty
    # Round-trip through a DataFrame (as stored in the event_calendar table).
    back = EventCalendar.from_frame(cal.to_frame())
    assert len(back.events) == len(cal.events)
    # Missing YAML yields an empty calendar rather than an error.
    assert EventCalendar.from_yaml(Path("configs/definitely_missing.yaml")).events == []
