"""Tests for the read-only dashboard: data access, safety controls, auth and UI smoke tests."""

from __future__ import annotations

import os
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from etf_dashboard import auth, cache, schema
from etf_dashboard import queries as q
from etf_dashboard.auth import (
    check_credentials, clear_session, credentials_configured, hash_password, mark_session,
    session_valid, verify_password,
)
from etf_dashboard.components import is_market_open
from etf_dashboard.config import DASHBOARD_DIR, load_config, mask_url
from etf_dashboard.db import Database, DatabaseError, ReadOnlyViolation, make_engine, resolve_database_url
from etf_dashboard.killswitch import kill_switch_status, submit_request, validate_request
from etf_dashboard.seed import generate_dataset

DASHBOARD_APP = DASHBOARD_DIR / "streamlit_app.py"


# --------------------------------------------------------------------- seed / schema
def test_seeded_schema_and_row_counts(db: Database):
    assert db.healthcheck() is True
    assert db.missing_core_tables() == []
    names = db.table_names()
    for view in schema.VIEWS:
        assert view in names
    counts = {
        table: int(db.read_df(f"SELECT COUNT(*) AS n FROM {table}").iloc[0, 0])
        for table in ("instruments", "prices_intraday", "fills", "orders", "positions",
                      "pnl_daily", "pnl_intraday", "strategy_performance", "risk_limits",
                      "risk_events", "kill_switch_events", "kill_switch_requests", "alerts",
                      "logs", "system_health", "backtest_results", "system_mode")
    }
    for table, count in counts.items():
        assert count > 0, table
    meta = q.get_meta(db)
    assert meta["mode"] == "PAPER"
    assert meta["max_date"] is not None
    assert set(meta["strategies"]) == {"stat_arb", "mean_reversion", "stochastic_control",
                                       "ml_ensemble", "legacy"}
    assert len(meta["symbols"]) == 8


def test_seeded_data_is_coherent(db: Database):
    # Closing fills' net PnL sums to the daily portfolio net PnL.
    fill_pnl = float(db.read_df("SELECT COALESCE(SUM(pnl), 0) AS s FROM fills").iloc[0, 0])
    daily_pnl = float(db.read_df(
        "SELECT COALESCE(SUM(net_pnl), 0) AS s FROM pnl_daily WHERE strategy = 'ALL'"
    ).iloc[0, 0])
    assert fill_pnl == pytest.approx(daily_pnl, abs=0.05)
    # Per-strategy rows sum to the 'ALL' row for every day.
    sums = db.read_df(
        "SELECT session_date, SUM(CASE WHEN strategy = 'ALL' THEN net_pnl ELSE 0 END) AS all_pnl, "
        "SUM(CASE WHEN strategy <> 'ALL' THEN net_pnl ELSE 0 END) AS strat_pnl FROM pnl_daily "
        "GROUP BY session_date"
    )
    assert (sums["all_pnl"] - sums["strat_pnl"]).abs().max() < 0.05
    # Intraday curves finish at the daily totals.
    latest = q.latest_session_date_any(db, "PAPER")
    intraday = q.get_intraday_pnl(db, "PAPER", latest)
    daily_latest = float(db.read_df(
        "SELECT net_pnl FROM pnl_daily WHERE mode = 'PAPER' AND strategy = 'ALL' AND session_date = :d",
        {"d": latest.isoformat()},
    ).iloc[0, 0])
    assert float(intraday["day_pnl_cum"].iloc[-1]) == pytest.approx(daily_latest, abs=0.05)
    # Positions are marked at the latest intraday bar price.
    positions = q.get_positions(db, "PAPER")
    prices = q.get_prices_intraday(db, latest)
    last_prices = prices.sort_values("ts_utc").groupby("symbol")["price"].last()
    for row in positions.itertuples():
        assert float(row.market_price) == pytest.approx(float(last_prices[row.symbol]), abs=1e-4)
    # Backtest covers the same session dates; health heartbeat is fresh.
    bt_dates = set(db.read_df("SELECT DISTINCT session_date FROM backtest_results")["session_date"])
    live_dates = set(db.read_df("SELECT DISTINCT session_date FROM pnl_daily")["session_date"])
    assert bt_dates == live_dates
    health = q.get_health_latest(db)
    assert health["age_seconds"].max() < 300


def test_seed_is_deterministic():
    first = generate_dataset(days=20, seed=11)
    second = generate_dataset(days=20, seed=11)
    other = generate_dataset(days=20, seed=12)
    assert len(first["fills"]) == len(second["fills"]) > 0
    assert [r["pnl"] for r in first["fills"]] == [r["pnl"] for r in second["fills"]]
    assert [r["net_pnl"] for r in first["pnl_daily"]] == [r["net_pnl"] for r in second["pnl_daily"]]
    assert [r["net_pnl"] for r in first["pnl_daily"]] != [r["net_pnl"] for r in other["pnl_daily"]]


# ------------------------------------------------------------------------- read-only
def test_database_rejects_write_and_multi_statement_sql(db: Database):
    for bad in (
        "INSERT INTO fills (fill_id) VALUES ('x')",
        "UPDATE fills SET pnl = 0",
        "DELETE FROM fills",
        "DROP TABLE fills",
        "CREATE TABLE evil (x INT)",
        "PRAGMA table_info(fills)",
        "SELECT 1; DELETE FROM fills",
        "WITH x AS (SELECT 1) DELETE FROM fills",
    ):
        with pytest.raises(ReadOnlyViolation):
            db.read_df(bad)
    out = db.read_df("WITH x AS (SELECT 1 AS a) SELECT a FROM x")
    assert int(out.iloc[0, 0]) == 1


def test_read_only_engine_blocks_raw_writes(db: Database):
    before = int(db.read_df("SELECT COUNT(*) AS n FROM fills").iloc[0, 0])
    with pytest.raises(SQLAlchemyError):
        with db.engine.begin() as conn:
            conn.execute(text("DELETE FROM fills"))
    after = int(db.read_df("SELECT COUNT(*) AS n FROM fills").iloc[0, 0])
    assert before == after


def test_database_error_wraps_unreachable_url(tmp_path):
    bad = Database(f"sqlite:///{(tmp_path / 'missing' / 'none.sqlite').as_posix()}")
    with pytest.raises(DatabaseError):
        bad.healthcheck()


def test_queries_do_not_mutate_data(db: Database, cfg):
    counts_sql = "SELECT (SELECT COUNT(*) FROM fills) AS f, (SELECT COUNT(*) FROM orders) AS o, " \
                 "(SELECT COUNT(*) FROM positions) AS p, (SELECT COUNT(*) FROM kill_switch_events) AS k"
    before = db.read_df(counts_sql).to_dict("records")
    filters = q.Filters(start_date=q.get_meta(db)["max_date"] - timedelta(days=10),
                        end_date=q.get_meta(db)["max_date"], mode="PAPER")
    q.get_overview(db, filters)
    q.get_fills(db, filters)
    q.get_risk_events(db, filters)
    q.get_live_vs_backtest(db, filters)
    after = db.read_df(counts_sql).to_dict("records")
    assert before == after


# ------------------------------------------------------------------------ kill switch
def test_kill_switch_validation_and_status(cfg, db: Database):
    # Disabled by default in config.yaml.
    default_cfg = load_config()
    assert default_cfg.kill_switch_enabled is False
    assert validate_request(cfg, "TRIP KILL SWITCH", "feed stale")[0] is False  # disabled
    enabled = replace(cfg, kill_switch_enabled=True)
    assert validate_request(enabled, "wrong phrase", "feed stale")[0] is False
    assert validate_request(enabled, "TRIP KILL SWITCH", "abc")[0] is False
    assert validate_request(enabled, "TRIP KILL SWITCH", "feed is stale")[0] is True

    status = kill_switch_status(db, "PAPER")
    assert status["active"] is False
    assert status["pending_requests"] == 0


def test_kill_switch_request_inserts_only_request_row(cfg, db: Database):
    enabled = replace(cfg, kill_switch_enabled=True)
    before_counts = {
        t: int(db.read_df(f"SELECT COUNT(*) AS n FROM {t}").iloc[0, 0])
        for t in ("fills", "orders", "positions", "kill_switch_events", "kill_switch_requests")
    }
    # Wrong phrase writes nothing.
    ok, _ = submit_request(enabled, "nope", "feed stale for 40s", requested_by="pytest")
    assert ok is False
    mid_counts = {
        t: int(db.read_df(f"SELECT COUNT(*) AS n FROM {t}").iloc[0, 0])
        for t in before_counts
    }
    assert mid_counts == before_counts

    ok, message = submit_request(enabled, "TRIP KILL SWITCH", "feed stale for 40s", requested_by="pytest")
    assert ok is True and "PENDING" in message
    after_counts = {
        t: int(db.read_df(f"SELECT COUNT(*) AS n FROM {t}").iloc[0, 0])
        for t in before_counts
    }
    assert after_counts["kill_switch_requests"] == before_counts["kill_switch_requests"] + 1
    for table in ("fills", "orders", "positions", "kill_switch_events"):
        assert after_counts[table] == before_counts[table], table

    new_req = db.read_df(
        "SELECT * FROM kill_switch_requests WHERE requested_by = 'pytest' ORDER BY ts_utc DESC LIMIT 1"
    )
    assert len(new_req) == 1
    row = new_req.iloc[0]
    assert row["status"] == "PENDING"
    assert row["source"] == "dashboard"
    assert row["reason"] == "feed stale for 40s"
    assert kill_switch_status(db, "PAPER")["pending_requests"] == 1


# ------------------------------------------------------------------------------- auth
def test_password_hash_and_credentials(monkeypatch):
    encoded = hash_password("s3cret-pass", iterations=1000)
    assert encoded.startswith("pbkdf2_sha256$1000$")
    assert verify_password("s3cret-pass", encoded) is True
    assert verify_password("wrong", encoded) is False
    assert verify_password("x", "garbage") is False

    for name in ("DASHBOARD_PASSWORD", "DASHBOARD_PASSWORD_HASH", "DASHBOARD_ACCESS_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    assert credentials_configured() is False
    assert check_credentials("anything") is False  # fails closed

    monkeypatch.setenv("DASHBOARD_PASSWORD", "plain-password-123")
    assert check_credentials("plain-password-123") is True
    assert check_credentials("nope") is False

    monkeypatch.delenv("DASHBOARD_PASSWORD")
    monkeypatch.setenv("DASHBOARD_PASSWORD_HASH", encoded)
    assert check_credentials("s3cret-pass") is True
    monkeypatch.setenv("DASHBOARD_ACCESS_TOKEN", "tok-abc")
    assert check_credentials("tok-abc") is True


def test_auth_session_expiry():
    state: dict = {}
    assert session_valid(state) is False
    mark_session(state, minutes=5, now=1000.0)
    assert session_valid(state, now=1000.0 + 60) is True
    assert session_valid(state, now=1000.0 + 301) is False
    clear_session(state)
    assert session_valid(state, now=1001.0) is False


# ---------------------------------------------------------------------------- config
def test_config_env_expansion_clamping_and_masking(tmp_path, monkeypatch):
    yaml_path = tmp_path / "cfg.yaml"
    yaml_path.write_text(
        "app:\n  default_theme: neon\n  refresh_seconds: 5\n"
        "database:\n  url: \"${TEST_DB_URL:-sqlite:///data/fallback.sqlite}\"\n"
        "auth:\n  enabled: false\nkill_switch:\n  enabled: false\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("TEST_DB_URL", "postgresql+psycopg://ro:secret@db:5432/etf")
    cfg = load_config(yaml_path, load_dotenv_file=False)
    assert cfg.default_theme == "dark"           # invalid theme falls back to dark
    assert cfg.refresh_seconds == 10             # clamped to 10..30
    assert cfg.database_url == "postgresql+psycopg://ro:secret@db:5432/etf"
    assert cfg.masked_database_url == "postgresql+psycopg://ro:***@db:5432/etf"
    assert "secret" not in mask_url(cfg.database_url)

    monkeypatch.delenv("TEST_DB_URL")
    cfg2 = load_config(yaml_path, load_dotenv_file=False)
    assert cfg2.database_url == "sqlite:///data/fallback.sqlite"

    yaml_path.write_text("app:\n  refresh_seconds: 99\n", encoding="utf-8")
    assert load_config(yaml_path, load_dotenv_file=False).refresh_seconds == 30


def test_resolve_database_url_and_engine_creation(tmp_path):
    rel = resolve_database_url("sqlite:///data/x.sqlite", base_dir=tmp_path)
    assert rel == f"sqlite:///{(tmp_path / 'data' / 'x.sqlite').as_posix()}"
    absolute = resolve_database_url("sqlite:///C:/tmp/x.sqlite")
    assert absolute == "sqlite:///C:/tmp/x.sqlite"
    engine = make_engine(f"sqlite:///{(tmp_path / 'rw.sqlite').as_posix()}", read_only=False)
    schema.create_schema(engine)
    assert "fills" in schema.metadata.tables
    engine.dispose()


# --------------------------------------------------------------------------- helpers
def test_market_hours_and_decay_and_status(cfg):
    # 2026-12-21 is a Monday; 15:00 UTC = 10:00 EST (open), 13:00 UTC = 08:00 EST (closed).
    assert is_market_open(cfg, datetime(2026, 12, 21, 15, 0, tzinfo=timezone.utc)) is True
    assert is_market_open(cfg, datetime(2026, 12, 21, 13, 0, tzinfo=timezone.utc)) is False
    assert is_market_open(cfg, datetime(2026, 12, 21, 21, 30, tzinfo=timezone.utc)) is False
    assert is_market_open(cfg, datetime(2026, 12, 19, 15, 0, tzinfo=timezone.utc)) is False  # Saturday

    assert q.decay_flag(0.05, 0.05, 0.01, 0.025) == ("OK", 0.0)
    assert q.decay_flag(0.05, 0.04, 0.01, 0.025)[0] == "OK"  # outperforming
    assert q.decay_flag(0.05, 0.062, 0.01, 0.025)[0] == "WATCH"
    assert q.decay_flag(0.05, 0.08, 0.01, 0.025)[0] == "DECAY"
    assert q.decay_flag(0.05, 0.0625, 0.01, 0.025)[0] == "WATCH"    # 1.25% shortfall -> watch
    assert q.decay_flag(0.05, 0.0751, 0.01, 0.025)[0] == "DECAY"     # above 2.5% -> decay

    import plotly.graph_objects as go  # noqa: F401  (ensure views' chart lib importable)
    summary = q.system_status_summary(cfg, pd.DataFrame({
        "component": ["a"], "status": ["OK"], "ts_utc": [pd.Timestamp.now(tz="UTC")],
        "age_seconds": [1.0],
    }))
    assert summary[0] == "OK"
    stale = q.system_status_summary(cfg, pd.DataFrame({
        "component": ["a"], "status": ["OK"], "ts_utc": [pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=2)],
        "age_seconds": [7200.0],
    }))
    assert stale[0] == "ERROR"
    warn = q.system_status_summary(cfg, pd.DataFrame({
        "component": ["a"], "status": ["WARN"], "ts_utc": [pd.Timestamp.now(tz="UTC")], "age_seconds": [1.0],
    }))
    assert warn[0] == "WARN"


def test_ttl_cache_behaviour():
    cache.clear()
    cache.configure(60)
    calls = {"n": 0}

    @cache.cached(namespace="test")
    def compute(_db, x):
        calls["n"] += 1
        return {"x": x}

    class FakeDb:
        url = "sqlite:///fake"

    db = FakeDb()
    first = compute(db, 1)
    second = compute(db, 1)
    assert calls["n"] == 1
    first["x"] = 999
    assert compute(db, 1)["x"] == 1  # cache returns a defensive copy
    compute(db, 2)
    assert calls["n"] == 2
    cache.clear()
    assert cache.stats()["entries"] == 0
    compute(db, 1)
    assert calls["n"] == 3
    cache.configure(0)
    compute(db, 1)
    assert calls["n"] == 4  # TTL 0 disables caching


# --------------------------------------------------------------------------- queries
def test_filters_apply_across_queries(db: Database):
    meta = q.get_meta(db)
    end = meta["max_date"]
    start = end - timedelta(days=29)
    base = q.Filters(start_date=start, end_date=end, mode="PAPER")
    filtered = q.Filters(start_date=start, end_date=end, symbols=("SPY",), strategies=("stat_arb",), mode="PAPER")

    fills = q.get_fills(db, filtered)
    assert not fills.empty
    assert set(fills["symbol"]) == {"SPY"}
    assert set(fills["strategy"]) == {"stat_arb"}
    assert fills["session_date"].min() >= start and fills["session_date"].max() <= end

    positions = q.get_positions(db, "PAPER", ("stat_arb",), ("SPY",))
    assert len(positions) == 1
    assert positions.iloc[0]["symbol"] == "SPY"

    history = q.get_strategy_history(db, filtered)
    assert set(history["strategy"]) == {"stat_arb"}

    overview = q.get_overview(db, filtered)
    assert overview["kpis"]["all_time_net_pnl"] == pytest.approx(
        float(q.get_daily_portfolio(db, "PAPER", ("stat_arb",))["net_pnl"].sum()), abs=0.05
    )
    assert not overview["curve"].empty
    assert overview["curve"]["session_date"].min() >= start

    bt = q.get_live_vs_backtest(db, filtered)
    assert not bt["avg_backtest"].empty
    assert set(bt["backtest_strategy"]["strategy"]) == {"stat_arb"}


def test_overview_today_intraday_and_sessions(db: Database):
    meta = q.get_meta(db)
    today = q.latest_session_date_any(db, "PAPER")
    assert today == meta["max_date"]
    filters = q.Filters(start_date=meta["max_date"] - timedelta(days=29), end_date=meta["max_date"], mode="PAPER")
    data = q.get_overview(db, filters)
    k = data["kpis"]
    daily_all = q.get_daily_portfolio(db, "PAPER")
    assert k["today_net_pnl"] == pytest.approx(float(daily_all.loc[daily_all["session_date"] == today, "net_pnl"].iloc[0]), abs=0.05)
    assert k["all_time_net_pnl"] == pytest.approx(float(daily_all["net_pnl"].sum()), abs=0.05)
    assert 0.0 <= k["win_rate"] <= 1.0
    assert k["open_positions"] == 6
    assert k["open_gross_exposure"] > 0
    assert not data["curve"].empty

    intraday = q.get_intraday_pnl(db, "PAPER", today)
    assert len(intraday) == 78
    assert not q.get_prices_intraday(db, today, ("SPY",)).empty
    assert set(q.get_prices_intraday(db, today, ("SPY",))["symbol"]) == {"SPY"}

    filtered_intraday = q.get_intraday_pnl(db, "PAPER", today, ("stat_arb", "mean_reversion"))
    assert len(filtered_intraday) == 78
    expected_end = float(q.get_daily_portfolio(db, "PAPER", ("stat_arb", "mean_reversion"))["net_pnl"].iloc[-1])
    assert float(filtered_intraday["day_pnl_cum"].iloc[-1]) == pytest.approx(expected_end, abs=0.1)


def test_alerts_logs_health_and_risk_queries(db: Database):
    meta = q.get_meta(db)
    end = meta["max_date"]
    start = end - timedelta(days=29)
    alerts = q.get_alerts(db, "PAPER", start, end)
    assert not alerts.empty
    searched = q.get_alerts(db, "PAPER", start, end, search="latency")
    assert not searched.empty
    assert all("latency" in m.lower() for m in searched["message"])
    assert set(q.get_alerts(db, "PAPER", start, end, severity="WARN")["severity"]) == {"WARN"}

    logs = q.get_logs(db, "PAPER", start, end, search="risk", level="WARN")
    assert not logs.empty and set(logs["level"]) == {"WARN"}

    health = q.get_health_latest(db)
    assert set(health["component"]) >= {"data_feed", "broker", "heartbeat"}
    assert q.system_status_summary(__import__("etf_dashboard.config", fromlist=["load_config"]).load_config(), health)[0] in {"OK", "WARN", "ERROR"}

    activity = q.get_activity(db, "PAPER")
    assert activity["last_fill_ts"] is not None
    assert activity["last_fill_ts"].tzinfo is not None

    limits = q.get_risk_limits(db, "PAPER")
    assert set(limits["limit_key"]) >= {"daily_loss_limit", "max_drawdown_limit", "max_gross_exposure"}
    events = q.get_risk_events(db, q.Filters(start, end, mode="PAPER"))
    assert not events.empty
    sym_filtered = q.get_risk_events(db, q.Filters(start, end, symbols=("XLK",), mode="PAPER"))
    assert set(sym_filtered["symbol"].dropna()) <= {"XLK"}
    dd = q.get_drawdown_history(db, "PAPER", start, end)
    assert (dd["drawdown"] <= 1e-9).all()
    assert q.get_kill_switch_events(db, "PAPER").shape[0] >= 2


# ----------------------------------------------------------------------- UI smoke tests
streamlit_testing = pytest.importorskip("streamlit.testing.v1")
AppTest = streamlit_testing.AppTest


@pytest.fixture()
def app_env(seeded_db_url, monkeypatch):
    monkeypatch.setenv("DASHBOARD_DATABASE_URL", seeded_db_url)
    monkeypatch.setenv("DASHBOARD_AUTH_ENABLED", "false")
    monkeypatch.setenv("DASHBOARD_CACHE_TTL_SECONDS", "0")
    monkeypatch.delenv("DASHBOARD_PASSWORD", raising=False)
    monkeypatch.delenv("DASHBOARD_PASSWORD_HASH", raising=False)
    monkeypatch.delenv("DASHBOARD_ACCESS_TOKEN", raising=False)
    cache.clear()
    return seeded_db_url


def test_streamlit_pages_render_without_exceptions(app_env):
    at = AppTest.from_file(str(DASHBOARD_APP), default_timeout=60)
    at.run()
    assert not at.exception
    assert not at.error
    assert len(at.sidebar.multiselect) == 2  # ticker + strategy global filters
    for page in ("pages/today.py", "pages/strategies.py", "pages/trades.py", "pages/risk.py",
                 "pages/health.py", "pages/live_vs_backtest.py"):
        at.switch_page(page)
        at.run()
        assert not at.exception, page
        assert not at.error, (page, [e.value for e in at.error])
        assert not any("class='etf-empty'" in m.value for m in at.markdown), page
        at.switch_page("pages/overview.py")
        at.run()
        assert not at.exception
        assert not at.error


def test_streamlit_global_filters_and_theme_toggle(app_env):
    at = AppTest.from_file(str(DASHBOARD_APP), default_timeout=60)
    at.run()
    at.sidebar.multiselect[0].select("SPY")
    at.sidebar.multiselect[1].select("stat_arb")
    at.run()
    assert not at.exception and not at.error
    at.switch_page("pages/today.py")
    at.run()
    assert not at.exception and not at.error
    at.switch_page("pages/trades.py")
    at.run()
    assert not at.exception and not at.error
    # Switch to light theme and clear filters.
    at.sidebar.multiselect[0].set_value([])
    at.sidebar.multiselect[1].set_value([])
    at.sidebar.toggle[0].set_value(True)
    at.run()
    assert not at.exception and not at.error
    # The light palette CSS is present after toggling the theme.
    assert "#f6f8fa" in " ".join(m.value for m in at.markdown)


def test_streamlit_login_gate_fails_closed_without_credentials(app_env, monkeypatch):
    monkeypatch.setenv("DASHBOARD_AUTH_ENABLED", "true")
    at = AppTest.from_file(str(DASHBOARD_APP), default_timeout=60)
    at.run()
    assert not at.exception
    assert any("no credentials are configured" in e.value.lower() for e in at.error)
    assert len(at.sidebar.multiselect) == 0  # dashboard content not rendered


def test_streamlit_login_with_password(app_env, monkeypatch):
    monkeypatch.setenv("DASHBOARD_AUTH_ENABLED", "true")
    monkeypatch.setenv("DASHBOARD_PASSWORD", "correct-horse-battery")
    at = AppTest.from_file(str(DASHBOARD_APP), default_timeout=60)
    at.run()
    assert not at.exception
    assert len(at.sidebar.multiselect) == 0
    assert len(at.text_input) == 1
    at.text_input[0].input("wrong-password")
    at.button[0].click()
    at.run()
    assert any("invalid credentials" in e.value.lower() for e in at.error)
    assert len(at.sidebar.multiselect) == 0
    at.text_input[0].input("correct-horse-battery")
    at.button[0].click()
    at.run()
    assert not at.exception
    assert len(at.sidebar.multiselect) == 2  # now logged in and filters are visible


def test_streamlit_handles_missing_schema_gracefully(app_env, tmp_path, monkeypatch):
    empty_url = f"sqlite:///{(tmp_path / 'empty.sqlite').as_posix()}"
    monkeypatch.setenv("DASHBOARD_DATABASE_URL", empty_url)
    cache.clear()
    # Create the engine's target file but leave it without tables: schema is reported missing.
    make_engine(empty_url, read_only=False).dispose()
    at = AppTest.from_file(str(DASHBOARD_APP), default_timeout=60)
    at.run()
    assert not at.exception
    assert any("schema is not initialised" in w.value.lower() for w in at.warning)
