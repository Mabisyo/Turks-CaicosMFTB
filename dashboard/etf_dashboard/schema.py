"""Canonical dashboard schema (SQLAlchemy Core) and pre-aggregated views.

The dashboard expects a dedicated schema (SQLite, PostgreSQL or DuckDB).  Tables
use the same names/columns as the trading system where they overlap
(``fills``, ``orders``, ``positions``, ``risk_events``, ``kill_switch_events``,
``alerts``, ``logs``, ``mode`` -> ``system_mode``) and add dashboard-specific
tables (``pnl_intraday``, ``pnl_daily``, ``strategy_performance``,
``system_health``, ``backtest_results``, ``risk_limits``, ``prices_intraday``,
``instruments``, ``kill_switch_requests``).

All timestamps are stored in UTC.  ``session_date`` is the America/New_York
trading date and is used for every date-range filter.
"""

from __future__ import annotations

from sqlalchemy import (
    Boolean, Column, Date, DateTime, Float, Index, Integer, MetaData, String, Table,
    Text, UniqueConstraint, text,
)
from sqlalchemy.engine import Engine

metadata = MetaData()

# ------------------------------------------------------------------ instruments
instruments = Table(
    "instruments", metadata,
    Column("symbol", String(16), primary_key=True),
    Column("name", String(128), nullable=False),
    Column("asset_class", String(32), nullable=False, default="ETF"),
    Column("sector", String(64)),
)

# ---------------------------------------------------------------- prices (today)
prices_intraday = Table(
    "prices_intraday", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("session_date", Date, nullable=False, index=True),
    Column("symbol", String(16), nullable=False, index=True),
    Column("ts_utc", DateTime(timezone=True), nullable=False),
    Column("price", Float, nullable=False),
    Column("volume", Float, nullable=False, default=0.0),
    Index("ix_prices_date_symbol_ts", "session_date", "symbol", "ts_utc"),
)

# ------------------------------------------------------------------------- fills
fills = Table(
    "fills", metadata,
    Column("fill_id", String(64), primary_key=True),
    Column("order_id", String(64)),
    Column("ts_utc", DateTime(timezone=True), nullable=False),
    Column("session_date", Date, nullable=False, index=True),
    Column("symbol", String(16), nullable=False, index=True),
    Column("strategy", String(64), nullable=False, index=True),
    Column("side", String(8), nullable=False),
    Column("qty", Float, nullable=False),
    Column("price", Float, nullable=False),
    Column("commission", Float, nullable=False, default=0.0),
    Column("fees", Float, nullable=False, default=0.0),
    Column("slippage_bps", Float, nullable=False, default=0.0),
    # Net realized PnL for closing fills (NULL for opening fills). All PnL
    # aggregates assume fills.pnl already includes commission + fees.
    Column("pnl", Float),
    Column("holding_seconds", Float),
    Column("mode", String(8), nullable=False, default="PAPER", index=True),
    Index("ix_fills_date_strategy_symbol", "session_date", "strategy", "symbol"),
)

# ------------------------------------------------------------------------ orders
orders = Table(
    "orders", metadata,
    Column("order_id", String(64), primary_key=True),
    Column("ts_utc", DateTime(timezone=True), nullable=False),
    Column("session_date", Date, nullable=False, index=True),
    Column("strategy", String(64), nullable=False, index=True),
    Column("symbol", String(16), nullable=False, index=True),
    Column("side", String(8), nullable=False),
    Column("order_type", String(16), nullable=False, default="market"),
    Column("qty", Float, nullable=False),
    Column("status", String(16), nullable=False),
    Column("filled_qty", Float, nullable=False, default=0.0),
    Column("avg_fill_price", Float),
    Column("mode", String(8), nullable=False, default="PAPER", index=True),
    Column("reject_reason", String(128)),
)

# --------------------------------------------------------------------- positions
positions = Table(
    "positions", metadata,
    Column("snapshot_id", String(64), primary_key=True),
    Column("as_of_ts", DateTime(timezone=True), nullable=False),
    Column("session_date", Date, nullable=False, index=True),
    Column("mode", String(8), nullable=False, index=True),
    Column("strategy", String(64), nullable=False, index=True),
    Column("symbol", String(16), nullable=False, index=True),
    Column("qty", Float, nullable=False),
    Column("avg_price", Float, nullable=False),
    Column("market_price", Float, nullable=False),
    Column("market_value", Float, nullable=False),
    Column("unrealized_pnl", Float, nullable=False, default=0.0),
    Column("realized_pnl", Float, nullable=False, default=0.0),
    Column("exposure", Float, nullable=False, default=0.0),
    UniqueConstraint("as_of_ts", "mode", "strategy", "symbol", name="uq_positions_snapshot"),
)

# ------------------------------------------------------------------- PnL tables
pnl_intraday = Table(
    "pnl_intraday", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("ts_utc", DateTime(timezone=True), nullable=False),
    Column("session_date", Date, nullable=False, index=True),
    Column("mode", String(8), nullable=False, index=True),
    Column("strategy", String(64), nullable=False, index=True),
    Column("day_pnl_cum", Float, nullable=False, default=0.0),
    Column("equity", Float, nullable=False, default=0.0),
    Column("drawdown", Float, nullable=False, default=0.0),
    Index("ix_pnl_intraday_date_strategy_ts", "session_date", "strategy", "ts_utc"),
)

pnl_daily = Table(
    "pnl_daily", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("session_date", Date, nullable=False, index=True),
    Column("mode", String(8), nullable=False, index=True),
    Column("strategy", String(64), nullable=False, index=True),  # 'ALL' = portfolio
    Column("net_pnl", Float, nullable=False, default=0.0),
    Column("gross_pnl", Float, nullable=False, default=0.0),
    Column("costs", Float, nullable=False, default=0.0),
    Column("equity", Float, nullable=False, default=0.0),
    Column("drawdown", Float, nullable=False, default=0.0),
    Column("trades_count", Integer, nullable=False, default=0),
    Column("winning_trades", Integer, nullable=False, default=0),
    Column("losing_trades", Integer, nullable=False, default=0),
    Column("win_rate", Float, nullable=False, default=0.0),
    Column("gross_exposure", Float, nullable=False, default=0.0),
    Column("net_exposure", Float, nullable=False, default=0.0),
    UniqueConstraint("session_date", "mode", "strategy", name="uq_pnl_daily_day_mode_strategy"),
)

strategy_performance = Table(
    "strategy_performance", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("session_date", Date, nullable=False, index=True),
    Column("mode", String(8), nullable=False, index=True),
    Column("strategy", String(64), nullable=False, index=True),
    Column("daily_pnl", Float, nullable=False, default=0.0),
    Column("cumulative_pnl", Float, nullable=False, default=0.0),
    Column("win_rate", Float, nullable=False, default=0.0),
    Column("sharpe", Float, nullable=False, default=0.0),
    Column("max_drawdown", Float, nullable=False, default=0.0),
    Column("avg_trade", Float, nullable=False, default=0.0),
    Column("trade_count", Integer, nullable=False, default=0),
    Column("capital_weight", Float, nullable=False, default=0.0),
    UniqueConstraint("session_date", "mode", "strategy", name="uq_strategy_perf_day_mode_strategy"),
)

# ---------------------------------------------------------------- risk & limits
risk_limits = Table(
    "risk_limits", metadata,
    Column("limit_key", String(64), primary_key=True),
    Column("limit_value", Float, nullable=False),
    Column("unit", String(16), nullable=False, default="USD"),  # USD | fraction
    Column("description", String(255)),
    Column("mode", String(8), nullable=False, default="PAPER", index=True),
)

risk_events = Table(
    "risk_events", metadata,
    Column("event_id", String(64), primary_key=True),
    Column("ts_utc", DateTime(timezone=True), nullable=False),
    Column("session_date", Date, nullable=False, index=True),
    Column("mode", String(8), nullable=False, default="PAPER", index=True),
    Column("severity", String(16), nullable=False),  # INFO | WARN | ERROR | CRITICAL
    Column("rule", String(64), nullable=False),
    Column("symbol", String(16)),
    Column("message", Text, nullable=False),
    Column("action", String(64)),
    Column("details_json", Text),
)

kill_switch_events = Table(
    "kill_switch_events", metadata,
    Column("event_id", String(64), primary_key=True),
    Column("ts_utc", DateTime(timezone=True), nullable=False),
    Column("session_date", Date, nullable=False, index=True),
    Column("mode", String(8), nullable=False, default="PAPER", index=True),
    Column("source", String(32), nullable=False),
    Column("reason", Text, nullable=False),
    Column("active", Boolean, nullable=False, default=False),
    Column("resolved_ts", DateTime(timezone=True)),
    Column("resolved_by", String(64)),
)

kill_switch_requests = Table(
    "kill_switch_requests", metadata,
    Column("request_id", String(64), primary_key=True),
    Column("ts_utc", DateTime(timezone=True), nullable=False),
    Column("session_date", Date, nullable=False),
    Column("requested_by", String(64), nullable=False),
    Column("reason", Text, nullable=False),
    Column("status", String(16), nullable=False, default="PENDING"),
    Column("source", String(32), nullable=False, default="dashboard"),
    Index("ix_kill_switch_requests_ts", "ts_utc"),
)

# ----------------------------------------------------------------- alerts & logs
alerts = Table(
    "alerts", metadata,
    Column("alert_id", String(64), primary_key=True),
    Column("ts_utc", DateTime(timezone=True), nullable=False),
    Column("session_date", Date, nullable=False, index=True),
    Column("channel", String(32)),
    Column("severity", String(16), nullable=False),
    Column("category", String(32), nullable=False),
    Column("message", Text, nullable=False),
    Column("sent", Boolean, nullable=False, default=True),
    Column("error", Text),
    Column("mode", String(8), nullable=False, default="PAPER", index=True),
)

logs = Table(
    "logs", metadata,
    Column("log_id", String(64), primary_key=True),
    Column("ts_utc", DateTime(timezone=True), nullable=False),
    Column("session_date", Date, nullable=False, index=True),
    Column("level", String(16), nullable=False),
    Column("component", String(64), nullable=False),
    Column("message", Text, nullable=False),
    Column("mode", String(8), nullable=False, default="PAPER", index=True),
    Index("ix_logs_date_level_component", "session_date", "level", "component"),
)

# --------------------------------------------------------------- system health
system_health = Table(
    "system_health", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("component", String(64), nullable=False, index=True),
    Column("ts_utc", DateTime(timezone=True), nullable=False),
    Column("session_date", Date, nullable=False, index=True),
    Column("status", String(16), nullable=False),  # OK | WARN | ERROR
    Column("latency_ms", Float),
    Column("message", Text),
    Column("details_json", Text),
    Column("mode", String(8), nullable=False, default="PAPER", index=True),
    Index("ix_health_component_ts", "component", "ts_utc"),
)

# ------------------------------------------------------ backtest & system mode
backtest_results = Table(
    "backtest_results", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("run_id", String(64), nullable=False, index=True),
    Column("strategy", String(64), nullable=False, index=True),  # 'ALL' = portfolio
    Column("session_date", Date, nullable=False, index=True),
    # cumulative_return = expected cumulative PnL / starting capital (fraction)
    Column("cumulative_return", Float, nullable=False, default=0.0),
    Column("daily_return", Float, nullable=False, default=0.0),
    Column("slippage_bps", Float, nullable=False, default=0.0),
    Column("fill_rate", Float, nullable=False, default=1.0),
    UniqueConstraint("run_id", "strategy", "session_date", name="uq_backtest_run_strategy_day"),
)

system_mode = Table(
    "system_mode", metadata,
    Column("id", Integer, primary_key=True),
    Column("mode", String(8), nullable=False),  # BACKTEST | PAPER | LIVE
    Column("updated_ts", DateTime(timezone=True), nullable=False),
    Column("updated_by", String(64)),
)


# ---------------------------------------------------------------------- views
VIEWS: dict[str, str] = {
    "v_latest_positions": """
        SELECT * FROM (
            SELECT p.*, ROW_NUMBER() OVER (
                PARTITION BY p.mode, p.strategy, p.symbol
                ORDER BY p.as_of_ts DESC, p.snapshot_id DESC
            ) AS rn
            FROM positions p
        ) t WHERE rn = 1
    """,
    "v_latest_health": """
        SELECT * FROM (
            SELECT h.*, ROW_NUMBER() OVER (
                PARTITION BY h.component
                ORDER BY h.ts_utc DESC, h.id DESC
            ) AS rn
            FROM system_health h
        ) t WHERE rn = 1
    """,
    "v_strategy_latest": """
        SELECT * FROM (
            SELECT sp.*, ROW_NUMBER() OVER (
                PARTITION BY sp.mode, sp.strategy
                ORDER BY sp.session_date DESC, sp.id DESC
            ) AS rn
            FROM strategy_performance sp
        ) t WHERE rn = 1
    """,
    "v_daily_portfolio_pnl": """
        SELECT session_date, mode, net_pnl, gross_pnl, costs, equity, drawdown,
               trades_count, winning_trades, losing_trades, win_rate,
               gross_exposure, net_exposure
        FROM pnl_daily
        WHERE strategy = 'ALL'
    """,
    "v_daily_fill_rate": """
        SELECT session_date, mode, strategy,
               SUM(filled_qty) AS filled_qty,
               SUM(qty) AS order_qty,
               COUNT(*) AS order_count,
               SUM(CASE WHEN status IN ('FILLED', 'PARTIAL') THEN 1 ELSE 0 END) AS filled_orders
        FROM orders
        GROUP BY session_date, mode, strategy
    """,
}


def create_schema(engine: Engine) -> None:
    """Create missing tables, indexes and (re)create pre-aggregated views."""
    metadata.create_all(engine, checkfirst=True)
    with engine.begin() as conn:
        for name, select_sql in VIEWS.items():
            conn.execute(text(f"DROP VIEW IF EXISTS {name}"))
            conn.execute(text(f"CREATE VIEW {name} AS {select_sql}"))


def drop_schema(engine: Engine) -> None:
    """Drop dashboard views and tables (used by ``seed.py --reset`` and tests)."""
    with engine.begin() as conn:
        for name in VIEWS:
            conn.execute(text(f"DROP VIEW IF EXISTS {name}"))
    metadata.drop_all(engine, checkfirst=True)


__all__ = [
    "metadata", "create_schema", "drop_schema", "VIEWS", "instruments", "prices_intraday",
    "fills", "orders", "positions", "pnl_intraday", "pnl_daily", "strategy_performance",
    "risk_limits", "risk_events", "kill_switch_events", "kill_switch_requests", "alerts",
    "logs", "system_health", "backtest_results", "system_mode",
]
