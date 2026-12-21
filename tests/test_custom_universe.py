"""Tests for the user-supplied ETF universe and explicit synthetic fallback.

Covers validation (1-10 unique tickers, format, leveraged/inverse/ETN
exclusion, unlisted warnings), precedence (CLI > env > config), explicit
logged synthetic fallback on validation/data-loading failures, custom lists in
backtests, paper sessions and the intraday paper session runner, and the LIVE
paper-gate guarantee that synthetic fallback bars never count.
"""

from __future__ import annotations

import copy
import json
import logging
import math
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import pytest

from etf_system.backtest import run_backtest
from etf_system.config import _apply_env_overrides, load_config
from etf_system.data.ingest import ensure_synthetic_universe_data, ingest_synthetic
from etf_system.data.store import DataWarehouse
from etf_system.data.universe import (
    UniverseDataError,
    UniverseError,
    parse_symbol_list,
    resolve_universe_plan,
    validate_custom_universe,
)
from etf_system.paper import IntradayPaperRunner, PaperTradingEngine
from etf_system.timeutils import UTC, ExchangeCalendar


def _isolated(tmp_path, mode: str = "backtest"):
    cfg = load_config(mode, apply_env=False)
    cfg["paths"].update({
        "data_dir": str(tmp_path / "data"),
        "parquet_dir": str(tmp_path / "data" / "parquet"),
        "warehouse": str(tmp_path / "data" / "warehouse.duckdb"),
        "reports_dir": str(tmp_path / "reports"),
        "state_dir": str(tmp_path / "data" / "state"),
        "raw_dir": str(tmp_path / "data" / "raw"),
    })
    return cfg


def _paper_cfg(tmp_path):
    cfg = _isolated(tmp_path, "paper")
    cfg["universe"]["custom"]["fallback_symbols"] = ["SPY", "QQQ"]
    # Keep risk limits non-binding for these short tests.
    cfg["risk"]["loss_limits"].update({
        "daily_loss_limit": 1e9, "weekly_loss_limit": 1e9, "max_drawdown_limit": 1e9,
    })
    return cfg


def _wh(cfg):
    return DataWarehouse.from_config(cfg)


# --------------------------------------------------------------- validation
def test_parse_and_validate_custom_etf_list_rules():
    cfg = load_config("backtest", apply_env=False)
    assert parse_symbol_list("[spy, qqq]") == ["SPY", "QQQ"]
    assert parse_symbol_list([" iwm ", "dia"]) == ["IWM", "DIA"]
    cu = validate_custom_universe(cfg, "spy, qqq")
    assert cu.symbols == ["SPY", "QQQ"] and cu.warnings == []

    with pytest.raises(UniverseError, match="duplicate"):
        validate_custom_universe(cfg, "SPY, spy")
    with pytest.raises(UniverseError, match="empty"):
        validate_custom_universe(cfg, "   ")
    with pytest.raises(UniverseError, match="at most 10"):
        validate_custom_universe(
            cfg, "SPY,QQQ,IWM,DIA,XLK,XLF,XLE,XLV,XLI,XLY,XLP"
        )
    with pytest.raises(UniverseError, match="invalid"):
        validate_custom_universe(cfg, "SPY,12BAD")
    with pytest.raises(UniverseError, match="invalid"):
        validate_custom_universe(cfg, "SPY,BAD!")
    with pytest.raises(UniverseError, match="leveraged"):
        validate_custom_universe(cfg, "SPY,TQQQ")
    with pytest.raises(UniverseError, match="inverse"):
        validate_custom_universe(cfg, "SQQQ")

    etn_cfg = copy.deepcopy(cfg)
    etn_cfg["universe"]["instruments"]["ETFX"] = {
        "name": "Test ETN", "sector": "Broad Market", "etn": True,
    }
    with pytest.raises(UniverseError, match="etn"):
        validate_custom_universe(etn_cfg, "ETFX")

    unlisted = validate_custom_universe(cfg, "SPY,ZZZZ")
    assert unlisted.symbols == ["SPY", "ZZZZ"]
    assert unlisted.unlisted == ["ZZZZ"]
    assert any("ZZZZ" in w and "not in the configured instrument master" in w for w in unlisted.warnings)


def test_universe_plan_precedence_and_explicit_logged_fallback(monkeypatch, caplog):
    cfg = load_config("backtest", apply_env=False)
    for name in ("ETF_ETFS", "ETF_SYMBOLS", "ETF_UNIVERSE__CUSTOM__SYMBOLS"):
        monkeypatch.delenv(name, raising=False)

    # no user list -> default behavior preserved
    plan = resolve_universe_plan(cfg, None)
    assert plan.symbols is None and plan.source == "default" and not plan.custom

    # config list
    cfg["universe"]["custom"]["symbols"] = ["IWM", "DIA"]
    plan = resolve_universe_plan(cfg, None)
    assert plan.symbols == ["IWM", "DIA"] and plan.source == "custom" and plan.custom

    # env overrides config
    monkeypatch.setenv("ETF_ETFS", "xlk, xlf")
    plan = resolve_universe_plan(cfg, None)
    assert plan.symbols == ["XLK", "XLF"]
    # explicit argument overrides env
    plan = resolve_universe_plan(cfg, "SPY,QQQ")
    assert plan.symbols == ["SPY", "QQQ"] and plan.requested == ["SPY", "QQQ"]

    # Config env layering (ETF_SECTION__KEY) is honoured as well.
    monkeypatch.delenv("ETF_ETFS")
    monkeypatch.setenv("ETF_UNIVERSE__CUSTOM__SYMBOLS", "SPY,QQQ")
    layered = _apply_env_overrides(load_config("backtest", apply_env=False))
    plan = resolve_universe_plan(layered, None)
    assert plan.symbols == ["SPY", "QQQ"]
    monkeypatch.delenv("ETF_UNIVERSE__CUSTOM__SYMBOLS")

    # validation failure -> explicit synthetic fallback with metadata + log
    caplog.set_level(logging.WARNING, logger="etf_system.universe")
    cfg["universe"]["custom"]["fallback_symbols"] = ["SPY", "QQQ"]
    plan = resolve_universe_plan(cfg, "TQQQ")
    assert plan.source == "synthetic_fallback" and plan.fallback and not plan.custom
    assert plan.symbols == ["SPY", "QQQ"]
    assert plan.requested == ["TQQQ"]
    assert "TQQQ" in (plan.fallback_reason or "") and "falling back to synthetic universe" in plan.fallback_reason
    assert any("never counts toward the paper gate" in w for w in plan.warnings)
    assert any("falling back to synthetic universe" in r.message for r in caplog.records)

    # fallback can be disabled by argument or by config
    with pytest.raises(UniverseError):
        resolve_universe_plan(cfg, "TQQQ", allow_fallback=False)
    cfg["universe"]["custom"]["fallback_to_synthetic"] = False
    with pytest.raises(UniverseError):
        resolve_universe_plan(cfg, "TQQQ")


# --------------------------------------------------------------- fallback ingest
def test_ensure_synthetic_universe_data_tags_bars_synthetic_and_is_idempotent(tmp_path):
    cfg = _isolated(tmp_path)
    wh = _wh(cfg)
    try:
        out = ensure_synthetic_universe_data(
            wh, cfg, ["SPY"], start_date="2025-01-08", end_date="2025-01-09", lookback_days=2,
        )
        assert out["ingested"] is True and out["missing"] == ["SPY"]
        df = wh.sql.query_df("SELECT DISTINCT symbol, source FROM bars WHERE is_adjusted = TRUE")
        assert set(df["symbol"]) == {"SPY"}
        assert set(df["source"]) == {"synthetic"}
        # second call finds the bars and does not re-ingest
        out2 = ensure_synthetic_universe_data(
            wh, cfg, ["SPY"], start_date="2025-01-08", end_date="2025-01-09", lookback_days=2,
        )
        assert out2["ingested"] is False and out2["missing"] == []
    finally:
        wh.close()


# ------------------------------------------------------------------- backtest
def test_backtest_uses_custom_etf_list_and_reports_universe_metadata(tmp_path):
    cfg = _isolated(tmp_path)
    wh = _wh(cfg)
    try:
        ingest_synthetic(wh, cfg, symbols=["SPY", "QQQ", "IWM"], n_days=5, end_date="2025-01-10", seed=5)
        res = run_backtest(
            cfg, wh, strategy="buy_and_hold", symbols="spy, iwm",
            start_date="2025-01-08", end_date="2025-01-10",
            write_results=False, warmup_bars=0, flatten_at_close=False,
        )
        assert res.run_config["symbols"] == ["SPY", "IWM"]
        assert res.universe["source"] == "custom" and res.universe["custom"] is True
        assert res.universe["fallback"] is False
        assert res.universe["requested"] == ["SPY", "IWM"]
        assert res.metrics["universe"]["source"] == "custom"
        assert res.metrics["run_settings"]["universe_source"] == "custom"
        assert res.run_config["universe"]["source"] == "custom"
        assert "QQQ" not in res.run_config["symbols"]
    finally:
        wh.close()


def test_backtest_explicit_fallback_on_validation_and_data_loading_failures(tmp_path, caplog):
    cfg = _isolated(tmp_path)
    cfg["universe"]["custom"]["fallback_symbols"] = ["SPY", "QQQ"]
    wh = _wh(cfg)
    try:
        ingest_synthetic(wh, cfg, symbols=["SPY", "QQQ"], n_days=5, end_date="2025-01-10", seed=5)
        caplog.set_level(logging.WARNING, logger="etf_system.universe")

        # validation failure -> logged synthetic fallback
        res = run_backtest(
            cfg, wh, strategy="buy_and_hold", symbols="TQQQ",
            start_date="2025-01-08", end_date="2025-01-10",
            write_results=False, warmup_bars=0, flatten_at_close=False,
        )
        assert res.universe["source"] == "synthetic_fallback"
        assert res.universe["fallback"] is True and res.universe["custom"] is False
        assert res.universe["requested"] == ["TQQQ"]
        assert "custom ETF list rejected" in res.universe["fallback_reason"]
        assert res.metrics["run_settings"]["universe_source"] == "synthetic_fallback"
        assert res.run_config["symbols"] == ["SPY", "QQQ"]
        assert any("falling back to synthetic universe" in r.message for r in caplog.records)

        # data-loading failure (missing/unlisted symbol) -> logged fallback
        caplog.clear()
        with pytest.raises(UniverseDataError):
            run_backtest(
                cfg, wh, strategy="buy_and_hold", symbols="SPY,NOPE",
                allow_synthetic_fallback=False,
                start_date="2025-01-08", end_date="2025-01-10",
                write_results=False, warmup_bars=0, flatten_at_close=False,
            )
        res2 = run_backtest(
            cfg, wh, strategy="buy_and_hold", symbols="SPY,NOPE",
            start_date="2025-01-08", end_date="2025-01-10",
            write_results=False, warmup_bars=0, flatten_at_close=False,
        )
        assert res2.universe["fallback"] is True
        assert res2.universe["requested"] == ["SPY", "NOPE"]
        assert "custom ETF data loading failed" in res2.universe["fallback_reason"]
        assert "NOPE" in res2.universe["fallback_reason"]
        assert res2.run_config["symbols"] == ["SPY", "QQQ"]
        assert any("custom ETF data loading failed" in r.message for r in caplog.records)
    finally:
        wh.close()


# ---------------------------------------------------------------------- paper
def test_paper_custom_universe_and_explicit_fallback_never_counts_toward_gate(tmp_path):
    cfg = _paper_cfg(tmp_path)
    wh = _wh(cfg)
    try:
        ingest_synthetic(wh, cfg, symbols=["SPY", "IWM"], n_days=3, end_date="2025-01-09", seed=7)
        eng = PaperTradingEngine(
            cfg, wh, strategy="legacy", symbols="spy, iwm",
            start_date="2025-01-06", end_date="2025-01-09",
            warmup_bars=30, write_results=False, send_summaries=False,
        )
        out = eng.run()
        assert out["symbols"] == ["SPY", "IWM"]
        assert out["universe"]["source"] == "custom"
        assert out["universe"]["custom"] is True and out["universe"]["fallback"] is False
        assert out["universe"]["requested"] == ["SPY", "IWM"]
        assert out["sessions"] == 3
        assert out["gate"]["trading_days"] == 0 and out["gate"]["live_data_sessions"] == 0

        # validation failure -> synthetic fallback, logged to monitoring + metadata
        eng2 = PaperTradingEngine(
            cfg, wh, strategy="legacy", symbols="TQQQ",
            start_date="2025-01-06", end_date="2025-01-09",
            warmup_bars=30, write_results=False, send_summaries=False,
        )
        out2 = eng2.run()
        assert out2["universe"]["source"] == "synthetic_fallback"
        assert out2["universe"]["fallback"] is True
        assert out2["universe"]["requested"] == ["TQQQ"]
        assert "TQQQ" in out2["universe"]["fallback_reason"]
        assert out2["symbols"] == ["SPY", "QQQ"]
        rows = out2["paper_days"]
        assert rows and all(r["live_data"] is False for r in rows)
        assert all(r["data_source"] == "synthetic" for r in rows)
        assert json.loads(rows[-1]["report_json"])["universe_fallback"] is True
        assert json.loads(rows[-1]["report_json"])["universe_source"] == "synthetic_fallback"
        assert out2["gate"]["trading_days"] == 0 and out2["gate"]["live_data_sessions"] == 0
        assert any("trading_days 0 < required 30" in b for b in out2["gate"]["blockers"])

        logs = wh.sql.query_df("SELECT level, component, message, context_json FROM logs")
        universe_logs = logs[logs["component"] == "universe"]
        assert not universe_logs.empty
        assert any(
            "falling back to synthetic universe" in str(m)
            for m in universe_logs["message"].tolist()
        )
        fallback_logs = universe_logs[universe_logs["message"].astype(str).str.contains("falling back")]
        assert any('"fallback": true' in str(c).lower() for c in fallback_logs["context_json"].tolist())

        # data-loading failure -> explicit fallback too
        eng3 = PaperTradingEngine(
            cfg, wh, strategy="legacy", symbols="SPY,NOPE",
            start_date="2025-01-06", end_date="2025-01-09",
            warmup_bars=30, write_results=False, send_summaries=False,
        )
        out3 = eng3.run()
        assert out3["universe"]["fallback"] is True
        assert "NOPE" in out3["universe"]["fallback_reason"]
        assert out3["symbols"] == ["SPY", "QQQ"]

        # fallback can be disabled
        eng4 = PaperTradingEngine(
            cfg, wh, strategy="legacy", symbols="TQQQ",
            start_date="2025-01-06", end_date="2025-01-09",
            warmup_bars=30, write_results=False, send_summaries=False,
            allow_synthetic_fallback=False,
        )
        with pytest.raises(UniverseError):
            eng4.run()
    finally:
        wh.close()


# -------------------------------------------------------------------- intraday
def test_intraday_runner_custom_symbols_no_fetch_once(tmp_path):
    cfg = _paper_cfg(tmp_path)
    wh = _wh(cfg)
    try:
        ingest_synthetic(wh, cfg, symbols=["SPY", "IWM"], n_days=3, end_date="2025-01-09", seed=7)
        wh.sql.execute("UPDATE bars SET source = 'alpaca' WHERE is_adjusted = TRUE")
        runner = IntradayPaperRunner(
            cfg, wh, strategy="legacy", symbols="SPY,IWM",
            session_date="2025-01-08", fetch_data=False, once=True,
            write_results=True, warmup_bars=30, send_summaries=False,
            now_fn=lambda: datetime(2025, 1, 8, 15, 0, tzinfo=UTC),
        )
        out = runner.run()
        assert out["status"] == "completed"
        assert out["symbols"] == ["SPY", "IWM"]
        assert out["universe"]["source"] == "custom" and out["universe"]["fallback"] is False
        assert out["fetch_enabled"] is False and out["polls"] == 1
        assert out["session_date"] == "2025-01-08"
        assert out["paper_days"]
        assert out["paper_days"][-1]["live_data"] is True
        assert json.loads(out["paper_days"][-1]["report_json"])["universe_symbols"] == ["SPY", "IWM"]
        assert out["gate"] is not None
    finally:
        wh.close()


def test_intraday_runner_missing_custom_data_falls_back_explicitly(tmp_path):
    cfg = _paper_cfg(tmp_path)
    cfg["paper"]["intraday"]["lookback_days"] = 3
    wh = _wh(cfg)
    try:
        ingest_synthetic(wh, cfg, symbols=["SPY", "QQQ"], n_days=2, end_date="2025-01-07", seed=7)
        runner = IntradayPaperRunner(
            cfg, wh, strategy="legacy", symbols="SPY,NOPE",
            session_date="2025-01-08", fetch_data=False, once=True,
            write_results=True, warmup_bars=30, send_summaries=False,
            now_fn=lambda: datetime(2025, 1, 8, 15, 0, tzinfo=UTC),
        )
        # Force the offline session-presence check to see NOPE as missing.
        out = runner.run()
        assert out["status"] == "completed"
        assert out["universe"]["source"] == "synthetic_fallback"
        assert out["universe"]["fallback"] is True
        assert "NOPE" in out["universe"]["fallback_reason"]
        assert out["symbols"] == ["SPY", "QQQ"]
        assert out["fetch_enabled"] is False
        logs = wh.sql.query_df(
            "SELECT message FROM logs WHERE component = 'universe'"
        )
        assert any("falling back to synthetic universe" in str(m) for m in logs["message"].tolist())
        bars = wh.sql.query_df(
            "SELECT DISTINCT symbol, source FROM bars WHERE is_adjusted = TRUE "
            "AND session_date = DATE '2025-01-08'"
        )
        assert set(bars["symbol"]) == {"SPY", "QQQ"}
    finally:
        wh.close()


class _FakeLiveSource:
    """Deterministic in-memory Alpaca-like data source for the intraday poll loop."""

    def __init__(self, session: date = date(2025, 1, 8)):
        self.session = session
        self.calls: list[tuple[list[str], pd.Timestamp, pd.Timestamp]] = []

    def _minute_index(self, start, end) -> pd.DatetimeIndex:
        cal = ExchangeCalendar()
        o, c = cal.session_bounds_utc(self.session)
        idx = pd.date_range(pd.Timestamp(o).tz_convert(UTC), pd.Timestamp(c).tz_convert(UTC), freq="1min", inclusive="left")
        s = pd.Timestamp(start)
        e = pd.Timestamp(end)
        s = s.tz_convert(UTC) if s.tzinfo else s.tz_localize(UTC)
        e = e.tz_convert(UTC) if e.tzinfo else e.tz_localize(UTC)
        return idx[(idx >= s) & (idx < e)]

    def fetch_bars(self, symbols, start, end, **kwargs) -> pd.DataFrame:
        idx = self._minute_index(start, end)
        self.calls.append((list(symbols), pd.Timestamp(start), pd.Timestamp(end)))
        rows = []
        for sym in symbols:
            base = 500.0 if sym == "SPY" else 400.0
            for i, ts in enumerate(idx):
                px = base + 2.0 * math.sin((i % 60) / 10.0)
                rows.append({
                    "symbol": sym, "ts_utc": ts,
                    "open": px, "high": px + 0.05, "low": px - 0.05,
                    "close": px + 0.01, "volume": 10000, "vwap": px,
                })
        return pd.DataFrame(rows)

    def fetch_quotes(self, symbols, start, end) -> pd.DataFrame:
        bars = self.fetch_bars(symbols, start, end)
        if bars.empty:
            return pd.DataFrame()
        return pd.DataFrame({
            "symbol": bars["symbol"], "ts_utc": bars["ts_utc"],
            "bid": bars["close"] - 0.01, "ask": bars["close"] + 0.01,
            "bid_size": 100, "ask_size": 100, "last": bars["close"],
        })


def test_intraday_runner_polls_live_source_through_session_and_persists_at_close(tmp_path):
    cfg = _paper_cfg(tmp_path)
    wh = _wh(cfg)
    try:
        # Prior sessions provide warm-up history; the fake vendor supplies today.
        ingest_synthetic(wh, cfg, symbols=["SPY"], n_days=2, end_date="2025-01-07", seed=7)
        clock = {"now": datetime(2025, 1, 8, 14, 35, tzinfo=UTC)}

        def now_fn():
            return clock["now"]

        def sleep_fn(seconds):
            clock["now"] = clock["now"] + timedelta(seconds=float(seconds))

        source = _FakeLiveSource()
        runner = IntradayPaperRunner(
            cfg, wh, strategy="legacy", symbols="SPY",
            session_date="2025-01-08", calendar=ExchangeCalendar(),
            now_fn=now_fn, sleep_fn=sleep_fn, poll_interval_sec=3600.0,
            data_source=source, source_label="alpaca:iex",
            fetch_data=True, once=False, write_results=True,
            warmup_bars=30, send_summaries=False,
        )
        out = runner.run()
        assert out["status"] == "completed", out.get("error")
        assert out["fetch_enabled"] is True and out["fetched_data"] is True
        assert len(source.calls) >= 2
        assert out["symbols"] == ["SPY"]
        assert out["universe"]["source"] == "custom"
        assert out["polls"] >= 2
        assert out["paper_days"], out["snapshots"]
        row = out["paper_days"][-1]
        assert row["live_data"] is True
        assert row["complete_session"] is True
        assert row["data_source"] == "alpaca:iex"
        assert out["gate"] is not None
        assert out["gate"]["live_data_sessions"] == 1, out["gate"]
        assert out["gate"]["trading_days"] == 1, (
            json.dumps(out["gate"], indent=2, default=str)
            + "\nDQ:\n"
            + str(wh.sql.query_df("SELECT * FROM data_quality").to_dict(orient="records"))
        )
        assert out["gate"]["passed"] is False
        # Quotes and bars were persisted with the live vendor label.
        stored = wh.sql.query_df(
            "SELECT DISTINCT symbol, source FROM bars WHERE is_adjusted = TRUE "
            "AND session_date = DATE '2025-01-08'"
        )
        assert set(stored["symbol"]) == {"SPY"} and set(stored["source"]) == {"alpaca:iex"}
    finally:
        wh.close()


# ------------------------------------------------------------------------ CLI
def test_cli_parser_exposes_etfs_and_no_fallback_flags():
    from etf_system.cli import build_parser

    p = build_parser()
    ns = p.parse_args(["backtest", "run", "--strategy", "legacy", "--etfs", "spy,qqq", "--no-fallback"])
    assert ns.symbols == "spy,qqq" and ns.no_fallback is True
    ns = p.parse_args(["paper", "run", "--etfs", "SPY,QQQ", "--no-fallback"])
    assert ns.symbols == "SPY,QQQ" and ns.no_fallback is True
    ns = p.parse_args(["paper", "intraday", "--etfs", "SPY,QQQ", "--once", "--no-fetch", "--interval", "5"])
    assert ns.symbols == "SPY,QQQ" and ns.once and ns.no_fetch and ns.interval == 5.0
    ns = p.parse_args(["data", "ingest-synthetic", "--etfs", "SPY,QQQ"])
    assert ns.symbols == "SPY,QQQ"
    ns = p.parse_args(["features", "build", "--etfs", "SPY,QQQ"])
    assert ns.symbols == "SPY,QQQ"
    ns = p.parse_args(["ml", "train", "--etfs", "SPY,QQQ", "--no-fallback"])
    assert ns.symbols == "SPY,QQQ" and ns.no_fallback is True


def test_cli_backtest_etfs_metadata_and_explicit_fallback(tmp_path, monkeypatch, capsys):
    from etf_system.cli import main

    for name in (
        "ETF_ETFS", "ETF_SYMBOLS", "ETF_UNIVERSE__CUSTOM__SYMBOLS",
        "ETF_UNIVERSE__CUSTOM__SYMBOLS__", "ETF_PATHS__DATA_DIR",
    ):
        monkeypatch.delenv(name, raising=False)
    env = {
        "ETF_PATHS__DATA_DIR": tmp_path / "data",
        "ETF_PATHS__PARQUET_DIR": tmp_path / "data" / "parquet",
        "ETF_PATHS__WAREHOUSE": tmp_path / "data" / "warehouse.duckdb",
        "ETF_PATHS__REPORTS_DIR": tmp_path / "reports",
        "ETF_PATHS__STATE_DIR": tmp_path / "data" / "state",
        "ETF_PATHS__RAW_DIR": tmp_path / "data" / "raw",
        "ETF_UNIVERSE__CUSTOM__AUTO_INGEST_SYNTHETIC": "false",
    }
    for key, val in env.items():
        monkeypatch.setenv(key, val.as_posix() if hasattr(val, "as_posix") else val)

    rc = main([
        "--mode", "backtest", "data", "ingest-synthetic",
        "--symbols", "SPY,QQQ", "--days", "3", "--end-date", "2025-01-09",
    ])
    assert rc == 0
    capsys.readouterr()

    rc = main([
        "--mode", "backtest", "backtest", "run", "--strategy", "buy_and_hold",
        "--etfs", "spy, qqq", "--start", "2025-01-07", "--end", "2025-01-09", "--no-write",
    ])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["universe"]["source"] == "custom"
    assert out["universe"]["requested"] == ["SPY", "QQQ"]
    assert out["universe"]["fallback"] is False

    # invalid list with --no-fallback exits non-zero and reports the validation error
    rc = main([
        "--mode", "backtest", "backtest", "run", "--strategy", "buy_and_hold",
        "--etfs", "TQQQ", "--no-fallback", "--start", "2025-01-07", "--end", "2025-01-09", "--no-write",
    ])
    assert rc == 1
    err = json.loads(capsys.readouterr().out)
    assert "error" in err and "TQQQ" in err["error"]

    # without --no-fallback the synthetic fallback is explicit in the JSON metadata
    rc = main([
        "--mode", "backtest", "backtest", "run", "--strategy", "buy_and_hold",
        "--etfs", "TQQQ", "--start", "2025-01-07", "--end", "2025-01-09", "--no-write",
    ])
    assert rc == 0
    fb = json.loads(capsys.readouterr().out)
    assert fb["universe"]["source"] == "synthetic_fallback"
    assert fb["universe"]["fallback"] is True
    assert "TQQQ" in fb["universe"]["fallback_reason"]
