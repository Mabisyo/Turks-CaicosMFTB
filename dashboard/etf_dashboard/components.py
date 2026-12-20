"""Shared Streamlit UI components: sidebar, theme toggle, badges, KPI cards.

Importing this module requires Streamlit (installed via
``dashboard/requirements.txt``).  Pure helpers such as market-hours logic remain
importable for tests.
"""

from __future__ import annotations

import html
import time
from dataclasses import dataclass
from datetime import date, datetime, time as dt_time, timedelta, timezone
from typing import Any, Callable
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from . import cache
from .config import DashboardConfig, mask_url
from .db import Database, DatabaseError
from .queries import Filters, get_health_latest, get_meta, system_status_summary
from .theme import (  # re-exported for page views
    PALETTES, STRATEGY_COLORS, apply_css, fmt_duration, fmt_money, fmt_num, fmt_pct, fmt_ts,
    palette, split_timestamps, style_figure,
)


@dataclass(frozen=True)
class UiState:
    theme: str
    filters: Filters
    auto_refresh: bool
    refresh_seconds: int
    live_interval: int | None  # seconds for st.fragment(run_every), None = off


# ------------------------------------------------------------------ db lifecycle
@st.cache_resource(show_spinner=False)
def _cached_db(url: str, read_only: bool, timeout_seconds: int, starting_capital: float) -> Database:
    db = Database(url, read_only=read_only, timeout_seconds=timeout_seconds)
    db.starting_capital = starting_capital  # type: ignore[attr-defined]
    db.healthcheck()
    return db


def connect_database(cfg: DashboardConfig) -> Database:
    """Create/caches the read-only database facade or raises DatabaseError."""
    return _cached_db(cfg.database_url, cfg.read_only, cfg.query_timeout_seconds, cfg.starting_capital)


def ensure_database(cfg: DashboardConfig) -> Database:
    """Return a ready database or render a helpful error state and stop."""
    try:
        db = connect_database(cfg)
    except DatabaseError as exc:
        st.error(f"Database unavailable: {exc}")
        st.markdown(
            "Check `DASHBOARD_DATABASE_URL` (or `database.url` in `dashboard/config.yaml`). "
            "To try the dashboard locally with demo data run:\n\n"
            "```bash\ncd dashboard\npython -m etf_dashboard.seed --reset\n```"
        )
        st.stop()
        raise  # pragma: no cover
    try:
        missing = db.missing_core_tables()
    except DatabaseError as exc:
        st.error(str(exc))
        st.stop()
        raise  # pragma: no cover
    if missing:
        st.warning(
            "Dashboard schema is not initialised (missing: " + ", ".join(missing) + "). "
            "Seed demo data or create the tables with:\n\n"
            "```bash\ncd dashboard\npython -m etf_dashboard.seed --reset\n```"
        )
        st.stop()
    return db


# ----------------------------------------------------------------- market hours
def _parse_hhmm(value: str, default: dt_time) -> dt_time:
    try:
        hour, minute = value.split(":", 1)
        return dt_time(int(hour), int(minute))
    except Exception:
        return default


def is_market_open(cfg: DashboardConfig, now: datetime | None = None) -> bool:
    """True during configured US equity hours on weekdays (New York time)."""
    try:
        tz = ZoneInfo(cfg.timezone)
    except Exception:
        tz = ZoneInfo("America/New_York")
    local = (now or datetime.now(timezone.utc)).astimezone(tz)
    if local.weekday() >= 5:
        return False
    open_t = _parse_hhmm(cfg.market_open, dt_time(9, 30))
    close_t = _parse_hhmm(cfg.market_close, dt_time(16, 0))
    return open_t <= local.time() <= close_t


# -------------------------------------------------------------------- UI helpers
def mode_badge_html(mode: str) -> str:
    mode = str(mode or "UNKNOWN").upper()
    cls = {"LIVE": "etf-badge-live", "PAPER": "etf-badge-paper", "BACKTEST": "etf-badge-backtest"}.get(
        mode, "etf-badge-info"
    )
    return f"<span class='etf-badge {cls}'>&#9679; {html.escape(mode)} MODE</span>"


def status_badge_html(status: str, label: str | None = None) -> str:
    status = str(status or "WARN").upper()
    cls = {"OK": "etf-badge-ok", "WARN": "etf-badge-warn", "ERROR": "etf-badge-error",
           "CRITICAL": "etf-badge-error", "INFO": "etf-badge-info"}.get(status, "etf-badge-info")
    text = label or {"OK": "System healthy", "WARN": "System warning", "ERROR": "System error"}.get(status, status)
    return f"<span class='etf-badge {cls}'>&#9679; {html.escape(text)}</span>"


def badge_html(text: str, kind: str = "info") -> str:
    return f"<span class='etf-badge etf-badge-{kind}'>{html.escape(str(text))}</span>"


def kpi_card(label: str, value: str, sub: str | None = None, tone: str | None = None) -> str:
    tone_cls = {"gain": "etf-gain", "loss": "etf-loss", "warn": "etf-badge-warn"}.get(tone or "", "")
    sub_html = f"<div class='etf-card-sub'>{sub}</div>" if sub else ""
    return (
        "<div class='etf-card'>"
        f"<div class='etf-card-label'>{html.escape(str(label))}</div>"
        f"<div class='etf-card-value {tone_cls}'>{html.escape(str(value))}</div>"
        f"{sub_html}</div>"
    )


def render_kpis(cards: list[dict[str, Any]], columns: int | None = None) -> None:
    """Render KPI cards in a responsive grid (wraps on mobile)."""
    if not cards:
        return
    per_row = columns or min(4, len(cards))
    for start in range(0, len(cards), per_row):
        chunk = cards[start:start + per_row]
        cols = st.columns(len(chunk))
        for col, card in zip(cols, chunk):
            with col:
                st.markdown(
                    kpi_card(card.get("label", ""), card.get("value", "—"),
                             card.get("sub"), card.get("tone")),
                    unsafe_allow_html=True,
                )


def section_title(text: str) -> None:
    st.markdown(f"<div class='etf-section-title'>{html.escape(text)}</div>", unsafe_allow_html=True)


def chart_caption(text: str) -> None:
    st.markdown(f"<div class='etf-caption'>{text}</div>", unsafe_allow_html=True)


def empty_state(message: str = "No data for the selected filters.") -> None:
    st.markdown(f"<div class='etf-empty'>{html.escape(message)}</div>", unsafe_allow_html=True)


def error_state(message: str) -> None:
    st.error(message or "Unexpected error while loading data.")


def plotly(fig: Any, theme: str, caption: str | None = None, *, key: str | None = None) -> None:
    from .theme import PLOTLY_CONFIG

    st.plotly_chart(fig, theme=None, config=PLOTLY_CONFIG, width="stretch", key=key)
    if caption:
        chart_caption(caption)


def table(df: pd.DataFrame, *, column_config: dict[str, Any] | None = None,
          height: int | None = None, key: str | None = None) -> None:
    kwargs: dict[str, Any] = {"hide_index": True, "width": "stretch"}
    if column_config:
        kwargs["column_config"] = column_config
    if height:
        kwargs["height"] = height
    if key:
        kwargs["key"] = key
    st.dataframe(df, **kwargs)


def mark_refreshed() -> None:
    st.session_state["etf_last_refreshed"] = datetime.now(timezone.utc)


def last_refreshed_text() -> str:
    ts = st.session_state.get("etf_last_refreshed")
    if ts is None:
        return "Not yet refreshed"
    return f"Last updated {fmt_ts(ts, fmt='%H:%M:%S')} ET"


def render_live_fragment(body: Callable[[], None], interval: int | None, *, key: str) -> None:
    """Run ``body`` inside an auto-refreshing Streamlit fragment when enabled."""

    def wrapped() -> None:
        mark_refreshed()
        body()

    if interval:
        fragment = st.fragment(run_every=interval, key=key)(wrapped)
        fragment()
    else:
        wrapped()


# ------------------------------------------------------------------------ sidebar
def _clamp(value: date, low: date, high: date) -> date:
    return max(low, min(high, value))


def build_sidebar(cfg: DashboardConfig, db: Database, meta: dict[str, Any]) -> UiState:
    """Render global sidebar filters and return the resolved UI state."""
    max_date: date = meta.get("max_date") or date.today()
    min_date: date = meta.get("min_date") or (max_date - timedelta(days=cfg.default_range_days))
    if min_date > max_date:
        min_date = max_date

    with st.sidebar:
        st.markdown(f"### {html.escape(cfg.title)}")
        st.caption("Read-only monitoring")

        light = st.toggle("Light theme", value=(cfg.default_theme == "light"), key="flt_theme_light")
        theme = "light" if light else "dark"
        apply_css(theme)

        st.markdown("---")
        st.markdown("**Global filters**")

        # Initialise date range defaults once.
        if "flt_start" not in st.session_state:
            st.session_state["flt_start"] = max(min_date, max_date - timedelta(days=cfg.default_range_days - 1))
        if "flt_end" not in st.session_state:
            st.session_state["flt_end"] = max_date
        st.session_state["flt_start"] = _clamp(st.session_state["flt_start"], min_date, max_date)
        st.session_state["flt_end"] = _clamp(st.session_state["flt_end"], min_date, max_date)

        col_start, col_end = st.columns(2)
        with col_start:
            start_date = st.date_input("From", min_value=min_date, max_value=max_date, key="flt_start")
        with col_end:
            end_date = st.date_input("To", min_value=min_date, max_value=max_date, key="flt_end")
        if start_date > end_date:
            st.caption("Start date is after end date; swapping.")
            start_date, end_date = end_date, start_date

        symbols_all: list[str] = meta.get("symbols", [])
        strategies_all: list[str] = meta.get("strategies", [])

        if "flt_symbols" not in st.session_state:
            st.session_state["flt_symbols"] = []
        if "flt_strategies" not in st.session_state:
            st.session_state["flt_strategies"] = []
        st.session_state["flt_symbols"] = [s for s in st.session_state["flt_symbols"] if s in symbols_all]
        st.session_state["flt_strategies"] = [s for s in st.session_state["flt_strategies"] if s in strategies_all]

        symbols = st.multiselect(
            "Ticker(s)", options=symbols_all, key="flt_symbols",
            placeholder="All tickers", help="Applies to trades, positions and prices.",
        )
        strategies = st.multiselect(
            "Strategy(ies)", options=strategies_all, key="flt_strategies",
            placeholder="All strategies",
        )

        st.markdown("---")
        st.markdown("**Refresh**")
        auto_refresh = st.toggle("Auto-refresh", value=True, key="flt_auto_refresh")
        refresh_seconds = st.slider(
            "Interval (seconds)", min_value=10, max_value=30, value=int(cfg.refresh_seconds), step=5,
            key="flt_refresh_seconds",
        )
        market_open = is_market_open(cfg)
        active_refresh = bool(auto_refresh and (market_open or not cfg.market_hours_only))
        if auto_refresh and not active_refresh:
            st.caption("Market closed — auto-refresh paused.")
        live_interval = int(refresh_seconds) if active_refresh else None

        mode = str(meta.get("mode", "PAPER")).upper()
        filters = Filters(
            start_date=start_date,
            end_date=end_date,
            symbols=tuple(symbols),
            strategies=tuple(strategies),
            mode=mode,
        )

        st.markdown("---")
        st.markdown(mode_badge_html(mode), unsafe_allow_html=True)
        mode_ts = meta.get("mode_updated_ts")
        if mode_ts:
            st.caption(f"Mode set {fmt_ts(mode_ts)} ET")
        st.caption(f"Database: `{mask_url(db.url)}` (read-only)")

        from .auth import logout_button

        if cfg.auth_enabled:
            logout_button()

    return UiState(theme=theme, filters=filters, auto_refresh=auto_refresh,
                   refresh_seconds=int(refresh_seconds), live_interval=live_interval)


# ------------------------------------------------------------------------- header
def render_header(cfg: DashboardConfig, db: Database, ui: UiState, meta: dict[str, Any],
                  *, subtitle: str | None = None) -> tuple[str, str]:
    """Render the page header with mode/system badges and refresh button.

    Returns ``(system_status, status_detail)`` so pages can reuse it.
    """
    st.session_state.setdefault("etf_last_refreshed", datetime.now(timezone.utc))
    try:
        health = get_health_latest(db)
        status, detail = system_status_summary(cfg, health)
    except DatabaseError as exc:
        status, detail = "ERROR", f"Health query failed: {exc}"

    left, right = st.columns([0.78, 0.22], vertical_alignment="center")
    with left:
        st.markdown(
            "<div class='etf-header'><div>"
            f"<div class='etf-title'>{html.escape(cfg.title)}</div>"
            "</div>"
            f"<div class='etf-pill-row'>{mode_badge_html(ui.filters.mode)}"
            f"{status_badge_html(status)}</div></div>",
            unsafe_allow_html=True,
        )
        sub = subtitle or "Read-only view of paper/live trading results, risk and system health."
        st.markdown(f"<div class='etf-subtitle'>{html.escape(sub)}</div>", unsafe_allow_html=True)
    with right:
        if st.button("Refresh now", key="etf_refresh_now", width="stretch"):
            cache.clear()
            mark_refreshed()
            st.rerun()
        st.markdown(
            f"<div class='etf-timestamp' style='text-align:right'>{html.escape(last_refreshed_text())}</div>",
            unsafe_allow_html=True,
        )
    return status, detail


def refresh_stamp() -> None:
    """Small caption rendered inside auto-refreshing fragments."""
    st.markdown(
        f"<div class='etf-timestamp'>{html.escape(last_refreshed_text())}</div>",
        unsafe_allow_html=True,
    )


def prepare_page() -> tuple[DashboardConfig, Database, dict[str, Any], UiState]:
    """Common page bootstrap: config, DB, schema check, sidebar and theme."""
    from .config import load_config

    cfg = load_config()
    cache.configure(cfg.cache_ttl_seconds)
    db = ensure_database(cfg)
    try:
        meta = get_meta(db)
    except DatabaseError as exc:
        st.error(f"Could not read dashboard metadata: {exc}")
        st.stop()
        raise  # pragma: no cover
    ui = build_sidebar(cfg, db, meta)
    return cfg, db, meta, ui


def load_section(loader: Callable[[], Any]) -> tuple[Any, bool]:
    """Run a query loader; on failure render an inline error and return (None, False)."""
    try:
        return loader(), True
    except DatabaseError as exc:
        error_state(f"Could not load data from the database: {exc}")
        return None, False
