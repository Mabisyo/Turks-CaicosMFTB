"""Read-only query layer for the dashboard pages.

Every function takes a :class:`~etf_dashboard.db.Database` first so results are
cached per database URL.  All SQL is single-statement ``SELECT`` / ``WITH`` and
uses ``:name`` bind parameters.

Assumptions (see ``dashboard/README.md`` for the full mapping):

* Dashboard schema timestamps are UTC; ``session_date`` is the New York trading
  date and all date-range filters use it.
* ``mode`` values are upper-case (``BACKTEST`` / ``PAPER`` / ``LIVE``).
* ``pnl_daily.strategy = 'ALL'`` holds portfolio rows; other rows are per
  strategy.  ``fills.pnl`` is net realised PnL (costs already deducted) and is
  NULL for opening fills.
* Symbol (ticker) filters apply to fills, orders, positions and prices; PnL
  tables carry no symbol dimension in the source schema.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any

import pandas as pd
from sqlalchemy import text

from . import cache
from .db import Database, coerce_dates, coerce_utc

STRATEGY_ALL = "ALL"

TS_COLUMNS = ("ts_utc", "as_of_ts", "updated_ts", "resolved_ts")
DATE_COLUMNS = ("session_date",)


@dataclass(frozen=True)
class Filters:
    start_date: date
    end_date: date
    symbols: tuple[str, ...] = ()
    strategies: tuple[str, ...] = ()
    mode: str = "PAPER"


def _date_params(start: date, end: date) -> dict[str, str]:
    return {"start": start.isoformat(), "end": end.isoformat()}


def _clean(df: pd.DataFrame, *, dates: bool = True) -> pd.DataFrame:
    if df.empty:
        return df
    coerce_utc(df, [c for c in TS_COLUMNS if c in df.columns])
    if dates and "session_date" in df.columns:
        coerce_dates(df, ["session_date"])
    return df


def _strategy_clause(column: str, strategies: tuple[str, ...]) -> tuple[str, dict[str, Any]]:
    if not strategies:
        return "", {}
    return f" AND {column} IN :strategies", {"strategies": list(strategies)}


def _symbol_clause(column: str, symbols: tuple[str, ...]) -> tuple[str, dict[str, Any]]:
    if not symbols:
        return "", {}
    return f" AND {column} IN :symbols", {"symbols": list(symbols)}


# --------------------------------------------------------------------- metadata
@cache.cached(ttl=60, namespace="meta")
def get_meta(db: Database) -> dict[str, Any]:
    """Instruments, known strategies, active mode and available date bounds."""
    instruments = db.read_df("SELECT symbol, name, asset_class, sector FROM instruments ORDER BY symbol")
    strategies = db.read_df(
        "SELECT DISTINCT strategy FROM pnl_daily WHERE strategy <> 'ALL' "
        "UNION SELECT DISTINCT strategy FROM strategy_performance ORDER BY 1"
    )
    latest_mode = db.read_df(
        "SELECT mode, updated_ts, updated_by FROM system_mode ORDER BY updated_ts DESC, id DESC LIMIT 1"
    )
    bounds = db.read_df("SELECT MIN(session_date) AS min_date, MAX(session_date) AS max_date FROM pnl_daily")
    mode = "PAPER"
    mode_ts = None
    mode_by = None
    if not latest_mode.empty:
        mode = str(latest_mode.loc[0, "mode"]).upper()
        ts = pd.to_datetime(latest_mode.loc[0, "updated_ts"], utc=True, errors="coerce")
        mode_ts = None if pd.isna(ts) else ts.to_pydatetime()
        mode_by = latest_mode.loc[0, "updated_by"]
    min_date = max_date = None
    if not bounds.empty and pd.notna(bounds.loc[0, "max_date"]):
        min_date = pd.to_datetime(bounds.loc[0, "min_date"]).date()
        max_date = pd.to_datetime(bounds.loc[0, "max_date"]).date()
    return {
        "instruments": instruments,
        "symbols": instruments["symbol"].astype(str).tolist() if not instruments.empty else [],
        "strategies": strategies["strategy"].astype(str).tolist() if not strategies.empty else [],
        "mode": mode,
        "mode_updated_ts": mode_ts,
        "mode_updated_by": mode_by,
        "min_date": min_date,
        "max_date": max_date,
    }


@cache.cached(ttl=10, namespace="session")
def get_latest_session_date(db: Database, mode: str) -> date | None:
    df = db.read_df(
        "SELECT MAX(session_date) AS d FROM pnl_daily WHERE mode = :mode", {"mode": mode}
    )
    if df.empty or pd.isna(df.loc[0, "d"]):
        return None
    return pd.to_datetime(df.loc[0, "d"]).date()


def latest_session_date_any(db: Database, mode: str) -> date | None:
    """Latest session with data; falls back to the unfiltered max if mode empty."""
    found = get_latest_session_date(db, mode)
    if found is not None:
        return found
    df = db.read_df("SELECT MAX(session_date) AS d FROM pnl_daily")
    if df.empty or pd.isna(df.loc[0, "d"]):
        return None
    return pd.to_datetime(df.loc[0, "d"]).date()


# ----------------------------------------------------------------------- system
@cache.cached(ttl=5, namespace="health")
def get_health_latest(db: Database) -> pd.DataFrame:
    df = db.read_df("SELECT * FROM v_latest_health ORDER BY component")
    df = _clean(df)
    if not df.empty:
        df["age_seconds"] = (pd.Timestamp.now(tz="UTC") - df["ts_utc"]).dt.total_seconds()
    return df


@cache.cached(ttl=5, namespace="health")
def get_health_history(db: Database, mode: str, start_date: date, end_date: date) -> pd.DataFrame:
    df = db.read_df(
        "SELECT component, ts_utc, session_date, status, latency_ms, message, mode "
        "FROM system_health WHERE mode = :mode AND session_date BETWEEN :start AND :end "
        "ORDER BY ts_utc",
        {"mode": mode, **_date_params(start_date, end_date)},
    )
    return _clean(df)


def system_status_summary(cfg: Any, health: pd.DataFrame) -> tuple[str, str]:
    """Return ``(status, explanation)`` with status in OK / WARN / ERROR."""
    if health.empty:
        return "ERROR", "No system health records found."
    now = datetime.now(timezone.utc)
    latest_ts = pd.to_datetime(health["ts_utc"], utc=True, errors="coerce").max()
    age = (now - latest_ts.to_pydatetime()).total_seconds() if pd.notna(latest_ts) else 1e9
    statuses = {str(s).upper() for s in health["status"].dropna()}
    stale_components = [str(r.component) for r in health.itertuples()
                        if pd.notna(getattr(r, "age_seconds", None))
                        and float(r.age_seconds) > float(cfg.stale_heartbeat_seconds)]
    if "ERROR" in statuses or age > float(cfg.stale_heartbeat_seconds):
        detail = "Stale heartbeat" if age > float(cfg.stale_heartbeat_seconds) and "ERROR" not in statuses else "A component reports ERROR"
        return "ERROR", f"{detail} (last update {int(age)}s ago)."
    if "WARN" in statuses or stale_components:
        return "WARN", "One or more components report WARN or stale data."
    return "OK", f"All {len(health)} components healthy (last update {int(age)}s ago)."


# ---------------------------------------------------------------------- overview
@cache.cached(ttl=10, namespace="overview")
def get_daily_portfolio(db: Database, mode: str, strategies: tuple[str, ...] = ()) -> pd.DataFrame:
    """Daily portfolio (or summed per-strategy) PnL series without a date filter."""
    if not strategies:
        df = db.read_df(
            "SELECT session_date, net_pnl, gross_pnl, costs, equity, drawdown, trades_count, "
            "winning_trades, losing_trades, win_rate, gross_exposure, net_exposure "
            "FROM pnl_daily WHERE mode = :mode AND strategy = 'ALL' ORDER BY session_date",
            {"mode": mode},
        )
    else:
        df = db.read_df(
            "SELECT session_date, SUM(net_pnl) AS net_pnl, SUM(gross_pnl) AS gross_pnl, "
            "SUM(costs) AS costs, SUM(trades_count) AS trades_count, "
            "SUM(winning_trades) AS winning_trades, SUM(losing_trades) AS losing_trades, "
            "SUM(gross_exposure) AS gross_exposure, SUM(net_exposure) AS net_exposure "
            "FROM pnl_daily WHERE mode = :mode AND strategy IN :strategies "
            "AND strategy <> 'ALL' GROUP BY session_date ORDER BY session_date",
            {"mode": mode, "strategies": list(strategies)},
            expanding=("strategies",),
        )
        if not df.empty:
            start_cap = float(getattr(db, "starting_capital", 100000.0))
            df["equity"] = start_cap + df["net_pnl"].cumsum()
            peak = df["equity"].cummax()
            df["drawdown"] = df["equity"] - peak
            total = df["trades_count"].replace(0, 1)
            df["win_rate"] = df["winning_trades"] / total
    df = _clean(df)
    if not df.empty:
        for col in ("net_pnl", "gross_pnl", "costs", "equity", "drawdown"):
            if col not in df.columns:
                df[col] = 0.0
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    return df


@cache.cached(ttl=10, namespace="overview")
def get_overview(db: Database, filters: Filters) -> dict[str, Any]:
    mode = filters.mode
    daily = get_daily_portfolio(db, mode, filters.strategies)
    today = latest_session_date_any(db, mode)
    kpis: dict[str, Any] = {
        "session_date": today,
        "today_net_pnl": 0.0,
        "week_net_pnl": 0.0,
        "month_net_pnl": 0.0,
        "all_time_net_pnl": 0.0,
        "all_time_costs": 0.0,
        "win_rate": 0.0,
        "trade_count": 0,
        "current_drawdown": 0.0,
        "max_drawdown": 0.0,
        "gross_exposure": 0.0,
        "net_exposure": 0.0,
    }
    if not daily.empty:
        daily = daily.copy()
        kpis["all_time_net_pnl"] = float(daily["net_pnl"].sum())
        kpis["all_time_costs"] = float(daily["costs"].sum())
        total_trades = int(daily["trades_count"].sum())
        wins = int(daily["winning_trades"].sum())
        kpis["trade_count"] = total_trades
        kpis["win_rate"] = (wins / total_trades) if total_trades else 0.0
        kpis["current_drawdown"] = float(daily.iloc[-1]["drawdown"])
        kpis["max_drawdown"] = min(0.0, float(daily["drawdown"].min()))
        kpis["gross_exposure"] = float(daily.iloc[-1].get("gross_exposure", 0.0) or 0.0)
        kpis["net_exposure"] = float(daily.iloc[-1].get("net_exposure", 0.0) or 0.0)
        session_dates = pd.to_datetime(daily["session_date"])
        latest = session_dates.max().date()
        kpis["session_date"] = latest
        latest_row = daily.loc[session_dates == pd.Timestamp(latest)]
        if not latest_row.empty:
            kpis["today_net_pnl"] = float(latest_row["net_pnl"].sum())
        week_start = latest - timedelta(days=6)
        month_start = latest - timedelta(days=29)
        kpis["week_net_pnl"] = float(daily.loc[session_dates >= pd.Timestamp(week_start), "net_pnl"].sum())
        kpis["month_net_pnl"] = float(daily.loc[session_dates >= pd.Timestamp(month_start), "net_pnl"].sum())

    curve = daily
    if not daily.empty:
        mask = (pd.to_datetime(daily["session_date"]) >= pd.Timestamp(filters.start_date)) & (
            pd.to_datetime(daily["session_date"]) <= pd.Timestamp(filters.end_date)
        )
        curve = daily.loc[mask].copy()
        if not curve.empty:
            start_cap = float(getattr(db, "starting_capital", 100000.0))
            prior = float(daily.loc[pd.to_datetime(daily["session_date"]) < pd.Timestamp(filters.start_date), "net_pnl"].sum())
            curve["range_equity"] = start_cap + prior + curve["net_pnl"].cumsum()
            peak = curve["range_equity"].cummax()
            curve["range_drawdown"] = curve["range_equity"] - peak

    positions = get_positions(db, mode, filters.strategies, filters.symbols)
    if not positions.empty:
        kpis["open_gross_exposure"] = float(positions["market_value"].abs().sum())
        kpis["open_net_exposure"] = float(positions["market_value"].sum())
        kpis["open_positions"] = int(len(positions))
    else:
        kpis["open_gross_exposure"] = 0.0
        kpis["open_net_exposure"] = 0.0
        kpis["open_positions"] = 0

    return {"kpis": kpis, "curve": curve, "daily": daily, "positions": positions}


# ------------------------------------------------------------------------ today
@cache.cached(ttl=10, namespace="intraday")
def get_intraday_pnl(db: Database, mode: str, session_date: date,
                     strategies: tuple[str, ...] = ()) -> pd.DataFrame:
    """Intraday cumulative PnL curve for one session."""
    if not strategies:
        df = db.read_df(
            "SELECT ts_utc, session_date, strategy, day_pnl_cum, equity, drawdown "
            "FROM pnl_intraday WHERE mode = :mode AND session_date = :day AND strategy = 'ALL' "
            "ORDER BY ts_utc",
            {"mode": mode, "day": session_date.isoformat()},
        )
    else:
        df = db.read_df(
            "SELECT ts_utc, SUM(day_pnl_cum) AS day_pnl_cum "
            "FROM pnl_intraday WHERE mode = :mode AND session_date = :day "
            "AND strategy IN :strategies GROUP BY ts_utc ORDER BY ts_utc",
            {"mode": mode, "day": session_date.isoformat(), "strategies": list(strategies)},
            expanding=("strategies",),
        )
        if not df.empty:
            prior = db.read_df(
                "SELECT COALESCE(SUM(net_pnl), 0) AS pnl FROM pnl_daily "
                "WHERE mode = :mode AND strategy <> 'ALL' AND session_date < :day "
                "AND strategy IN :strategies",
                {"mode": mode, "day": session_date.isoformat(), "strategies": list(strategies)},
                expanding=("strategies",),
            )
            base = float(getattr(db, "starting_capital", 100000.0))
            base += float(prior.loc[0, "pnl"]) if not prior.empty else 0.0
            df["equity"] = base + df["day_pnl_cum"].cumsum()
            df["drawdown"] = df["equity"] - df["equity"].cummax()
            df["strategy"] = "ALL"
            df["session_date"] = session_date
    return _clean(df)


@cache.cached(ttl=10, namespace="prices")
def get_prices_intraday(db: Database, session_date: date, symbols: tuple[str, ...] = ()) -> pd.DataFrame:
    clause, params = _symbol_clause("symbol", symbols)
    df = db.read_df(
        "SELECT session_date, symbol, ts_utc, price, volume FROM prices_intraday "
        f"WHERE session_date = :day{clause} ORDER BY ts_utc",
        {"day": session_date.isoformat(), **params},
        expanding=("symbols",),
    )
    return _clean(df)


@cache.cached(ttl=10, namespace="fills")
def get_fills(db: Database, filters: Filters, *, limit: int | None = None,
              side: str | None = None, only_session: date | None = None) -> pd.DataFrame:
    clause_sym, p_sym = _symbol_clause("f.symbol", filters.symbols)
    clause_str, p_str = _strategy_clause("f.strategy", filters.strategies)
    params: dict[str, Any] = {"mode": filters.mode, **_date_params(filters.start_date, filters.end_date),
                              **p_sym, **p_str}
    sql = (
        "SELECT f.fill_id, f.order_id, f.ts_utc, f.session_date, f.symbol, f.strategy, f.side, "
        "f.qty, f.price, f.commission, f.fees, f.slippage_bps, f.pnl, f.holding_seconds, f.mode "
        "FROM fills f WHERE f.mode = :mode AND f.session_date BETWEEN :start AND :end"
        f"{clause_sym}{clause_str}"
    )
    if only_session is not None:
        sql += " AND f.session_date = :day"
        params["day"] = only_session.isoformat()
    if side in {"BUY", "SELL"}:
        sql += " AND f.side = :side"
        params["side"] = side
    sql += " ORDER BY f.ts_utc DESC, f.fill_id DESC"
    if limit:
        sql += " LIMIT :limit"
        params["limit"] = int(limit)
    df = db.read_df(sql, params, expanding=("symbols", "strategies"))
    return _clean(df)


@cache.cached(ttl=10, namespace="positions")
def get_positions(db: Database, mode: str, strategies: tuple[str, ...] = (),
                  symbols: tuple[str, ...] = ()) -> pd.DataFrame:
    clause_str, p_str = _strategy_clause("strategy", strategies)
    clause_sym, p_sym = _symbol_clause("symbol", symbols)
    df = db.read_df(
        "SELECT * FROM v_latest_positions WHERE mode = :mode AND qty <> 0"
        f"{clause_str}{clause_sym} ORDER BY ABS(market_value) DESC",
        {"mode": mode, **p_str, **p_sym},
        expanding=("strategies", "symbols"),
    )
    return _clean(df)


# -------------------------------------------------------------------- strategies
@cache.cached(ttl=30, namespace="strategy")
def get_strategy_latest(db: Database, mode: str) -> pd.DataFrame:
    df = db.read_df(
        "SELECT strategy, session_date, daily_pnl, cumulative_pnl, win_rate, sharpe, "
        "max_drawdown, avg_trade, trade_count, capital_weight "
        "FROM v_strategy_latest WHERE mode = :mode ORDER BY cumulative_pnl DESC",
        {"mode": mode},
    )
    return _clean(df)


@cache.cached(ttl=30, namespace="strategy")
def get_strategy_history(db: Database, filters: Filters) -> pd.DataFrame:
    clause_str, p_str = _strategy_clause("strategy", filters.strategies)
    df = db.read_df(
        "SELECT session_date, strategy, daily_pnl, cumulative_pnl, win_rate, sharpe, "
        "max_drawdown, avg_trade, trade_count, capital_weight "
        "FROM strategy_performance WHERE mode = :mode AND session_date BETWEEN :start AND :end"
        f"{clause_str} ORDER BY session_date, strategy",
        {"mode": filters.mode, **_date_params(filters.start_date, filters.end_date), **p_str},
        expanding=("strategies",),
    )
    return _clean(df)


@cache.cached(ttl=30, namespace="strategy")
def get_strategy_daily_pnl(db: Database, filters: Filters) -> pd.DataFrame:
    clause_str, p_str = _strategy_clause("strategy", filters.strategies)
    df = db.read_df(
        "SELECT session_date, strategy, net_pnl, costs, trades_count, winning_trades, "
        "losing_trades, win_rate FROM pnl_daily WHERE mode = :mode AND strategy <> 'ALL' "
        "AND session_date BETWEEN :start AND :end"
        f"{clause_str} ORDER BY session_date, strategy",
        {"mode": filters.mode, **_date_params(filters.start_date, filters.end_date), **p_str},
        expanding=("strategies",),
    )
    return _clean(df)


# -------------------------------------------------------------------------- risk
@cache.cached(ttl=30, namespace="risk")
def get_risk_limits(db: Database, mode: str) -> pd.DataFrame:
    df = db.read_df(
        "SELECT limit_key, limit_value, unit, description, mode FROM risk_limits "
        "WHERE mode = :mode ORDER BY limit_key",
        {"mode": mode},
    )
    if df.empty:
        df = db.read_df(
            "SELECT limit_key, limit_value, unit, description, mode FROM risk_limits ORDER BY limit_key"
        )
    return df


@cache.cached(ttl=10, namespace="risk")
def get_drawdown_history(db: Database, mode: str, start_date: date, end_date: date) -> pd.DataFrame:
    df = db.read_df(
        "SELECT session_date, net_pnl, equity, drawdown FROM pnl_daily "
        "WHERE mode = :mode AND strategy = 'ALL' AND session_date BETWEEN :start AND :end "
        "ORDER BY session_date",
        {"mode": mode, **_date_params(start_date, end_date)},
    )
    return _clean(df)


@cache.cached(ttl=10, namespace="risk")
def get_risk_events(db: Database, filters: Filters, limit: int = 200) -> pd.DataFrame:
    clause_sym, p_sym = _symbol_clause("symbol", filters.symbols)
    df = db.read_df(
        "SELECT event_id, ts_utc, session_date, mode, severity, rule, symbol, message, action, details_json "
        "FROM risk_events WHERE mode = :mode AND session_date BETWEEN :start AND :end"
        f"{clause_sym} ORDER BY ts_utc DESC LIMIT :limit",
        {"mode": filters.mode, **_date_params(filters.start_date, filters.end_date),
         **p_sym, "limit": int(limit)},
        expanding=("symbols",),
    )
    return _clean(df)


@cache.cached(ttl=10, namespace="risk")
def get_kill_switch_events(db: Database, mode: str, limit: int = 50) -> pd.DataFrame:
    df = db.read_df(
        "SELECT event_id, ts_utc, session_date, mode, source, reason, active, resolved_ts, resolved_by "
        "FROM kill_switch_events WHERE mode = :mode ORDER BY ts_utc DESC LIMIT :limit",
        {"mode": mode, "limit": int(limit)},
    )
    return _clean(df)


@cache.cached(ttl=10, namespace="risk")
def get_kill_switch_requests(db: Database, limit: int = 20) -> pd.DataFrame:
    df = db.read_df(
        "SELECT request_id, ts_utc, session_date, requested_by, reason, status, source "
        "FROM kill_switch_requests ORDER BY ts_utc DESC LIMIT :limit",
        {"limit": int(limit)},
    )
    return _clean(df)


# ------------------------------------------------------------------ alerts/health
@cache.cached(ttl=10, namespace="alerts")
def get_alerts(db: Database, mode: str, start_date: date, end_date: date,
               search: str = "", severity: str = "") -> pd.DataFrame:
    params: dict[str, Any] = {"mode": mode, **_date_params(start_date, end_date)}
    sql = (
        "SELECT alert_id, ts_utc, session_date, channel, severity, category, message, sent, error, mode "
        "FROM alerts WHERE mode = :mode AND session_date BETWEEN :start AND :end"
    )
    if search:
        sql += " AND (LOWER(message) LIKE :search OR LOWER(category) LIKE :search)"
        params["search"] = f"%{search.lower()}%"
    if severity in {"INFO", "WARN", "ERROR", "CRITICAL"}:
        sql += " AND severity = :severity"
        params["severity"] = severity
    sql += " ORDER BY ts_utc DESC LIMIT 300"
    return _clean(db.read_df(sql, params))


@cache.cached(ttl=10, namespace="logs")
def get_logs(db: Database, mode: str, start_date: date, end_date: date,
             search: str = "", level: str = "") -> pd.DataFrame:
    params: dict[str, Any] = {"mode": mode, **_date_params(start_date, end_date)}
    sql = (
        "SELECT log_id, ts_utc, session_date, level, component, message, mode FROM logs "
        "WHERE mode = :mode AND session_date BETWEEN :start AND :end"
    )
    if search:
        sql += " AND (LOWER(message) LIKE :search OR LOWER(component) LIKE :search)"
        params["search"] = f"%{search.lower()}%"
    if level in {"DEBUG", "INFO", "WARN", "ERROR", "CRITICAL"}:
        sql += " AND level = :level"
        params["level"] = level
    sql += " ORDER BY ts_utc DESC LIMIT 300"
    return _clean(db.read_df(sql, params))


@cache.cached(ttl=5, namespace="activity")
def get_activity(db: Database, mode: str) -> dict[str, Any]:
    """Last trade / order / alert timestamps and stagnation durations."""
    out: dict[str, Any] = {"last_fill_ts": None, "last_order_ts": None, "last_alert_ts": None}
    for key, table in (("last_fill_ts", "fills"), ("last_order_ts", "orders"), ("last_alert_ts", "alerts")):
        df = db.read_df(f"SELECT MAX(ts_utc) AS ts FROM {table} WHERE mode = :mode", {"mode": mode})
        if not df.empty and pd.notna(df.loc[0, "ts"]):
            out[key] = pd.to_datetime(df.loc[0, "ts"], utc=True).to_pydatetime()
    return out


# ----------------------------------------------------------- live vs backtest
@cache.cached(ttl=30, namespace="vs")
def get_live_vs_backtest(db: Database, filters: Filters) -> dict[str, pd.DataFrame]:
    daily = db.read_df(
        "SELECT session_date, net_pnl, costs, trades_count, equity, drawdown FROM pnl_daily "
        "WHERE mode = :mode AND strategy = 'ALL' AND session_date BETWEEN :start AND :end "
        "ORDER BY session_date",
        {"mode": filters.mode, **_date_params(filters.start_date, filters.end_date)},
    )
    backtest = db.read_df(
        "SELECT session_date, strategy, cumulative_return, daily_return, slippage_bps, fill_rate "
        "FROM backtest_results WHERE strategy = 'ALL' AND session_date BETWEEN :start AND :end "
        "ORDER BY session_date",
        _date_params(filters.start_date, filters.end_date),
    )
    clause_str, p_str = _strategy_clause("strategy", filters.strategies)
    bt_strategy_sql = (
        "SELECT session_date, strategy, cumulative_return, daily_return, slippage_bps, fill_rate "
        "FROM backtest_results WHERE strategy <> 'ALL' AND session_date BETWEEN :start AND :end"
    )
    bt_params: dict[str, Any] = _date_params(filters.start_date, filters.end_date)
    if filters.strategies:
        bt_strategy_sql += " AND strategy IN :strategies"
        bt_params["strategies"] = list(filters.strategies)
    backtest_strategy = db.read_df(
        bt_strategy_sql + " ORDER BY session_date, strategy", bt_params, expanding=("strategies",)
    )
    if filters.strategies:
        avg_backtest = db.read_df(
            "SELECT session_date, AVG(slippage_bps) AS backtest_slippage_bps, "
            "AVG(fill_rate) AS backtest_fill_rate FROM backtest_results "
            "WHERE strategy IN :strategies AND session_date BETWEEN :start AND :end "
            "GROUP BY session_date ORDER BY session_date",
            {"strategies": list(filters.strategies), **_date_params(filters.start_date, filters.end_date)},
            expanding=("strategies",),
        )
    else:
        avg_backtest = db.read_df(
            "SELECT session_date, AVG(slippage_bps) AS backtest_slippage_bps, "
            "AVG(fill_rate) AS backtest_fill_rate FROM backtest_results "
            "WHERE strategy <> 'ALL' AND session_date BETWEEN :start AND :end "
            "GROUP BY session_date ORDER BY session_date",
            _date_params(filters.start_date, filters.end_date),
        )

    clause_sym, p_sym = _symbol_clause("symbol", filters.symbols)
    live_slip = db.read_df(
        "SELECT session_date, AVG(slippage_bps) AS live_slippage_bps, COUNT(*) AS fill_count "
        "FROM fills WHERE mode = :mode AND session_date BETWEEN :start AND :end"
        f"{clause_str}{clause_sym} GROUP BY session_date ORDER BY session_date",
        {"mode": filters.mode, **_date_params(filters.start_date, filters.end_date), **p_str, **p_sym},
        expanding=("strategies", "symbols"),
    )
    live_fill = db.read_df(
        "SELECT session_date, SUM(filled_qty) AS filled_qty, SUM(qty) AS order_qty, "
        "COUNT(*) AS order_count FROM orders WHERE mode = :mode AND session_date BETWEEN :start AND :end"
        f"{clause_str}{clause_sym} GROUP BY session_date ORDER BY session_date",
        {"mode": filters.mode, **_date_params(filters.start_date, filters.end_date), **p_str, **p_sym},
        expanding=("strategies", "symbols"),
    )
    result = {
        "daily": _clean(daily),
        "backtest": _clean(backtest),
        "backtest_strategy": _clean(backtest_strategy),
        "avg_backtest": _clean(avg_backtest),
        "live_slippage": _clean(live_slip),
        "live_fill": _clean(live_fill),
    }
    return result


def decay_flag(live_return: float, backtest_return: float, watch_pct: float,
               alert_pct: float) -> tuple[str, float]:
    """Classify performance decay by comparing cumulative returns."""
    diff = float(backtest_return) - float(live_return)
    if diff >= alert_pct:
        return "DECAY", diff
    if diff >= watch_pct:
        return "WATCH", diff
    return "OK", diff
