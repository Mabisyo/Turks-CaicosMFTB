"""Alerts & Health page: component status, latency, stagnation, alerts and logs."""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ..components import (
    fmt_duration, is_market_open, load_section, plotly, prepare_page, refresh_stamp,
    render_header, render_kpis, render_live_fragment, table,
)
from ..queries import (
    get_activity, get_alerts, get_health_history, get_health_latest, get_logs,
    system_status_summary,
)
from ..theme import STRATEGY_COLORS, fmt_ts, palette, style_figure


def render() -> None:
    cfg, db, meta, ui = prepare_page()
    filters = ui.filters
    render_header(cfg, db, ui, meta, subtitle="System health, feed/broker latency, stagnation checks, alerts and searchable logs.")
    mode = filters.mode

    def body() -> None:
        theme = ui.theme
        p = palette(theme)
        health, ok1 = load_section(lambda: get_health_latest(db))
        history, ok2 = load_section(lambda: get_health_history(db, mode, filters.start_date, filters.end_date))
        activity, ok3 = load_section(lambda: get_activity(db, mode))
        if not (ok1 and ok2 and ok3):
            return
        assert health is not None and history is not None and activity is not None
        status, detail = system_status_summary(cfg, health)
        market_open = is_market_open(cfg)
        now = datetime.now(timezone.utc)

        def age_of(ts) -> float | None:
            if ts is None:
                return None
            try:
                t = pd.to_datetime(ts, utc=True).to_pydatetime()
            except Exception:
                return None
            return max(0.0, (now - t).total_seconds())

        def component_row(name: str):
            if health.empty:
                return None
            sub = health.loc[health["component"].astype(str) == name]
            return sub.iloc[0] if not sub.empty else None

        hb_row = component_row("heartbeat")
        hb_age = age_of(hb_row["ts_utc"]) if hb_row is not None else None
        if hb_age is None:
            hb_age = age_of(health["ts_utc"].max()) if not health.empty else None
        feed_row = component_row("data_feed")
        broker_row = component_row("broker")
        fill_age = age_of(activity.get("last_fill_ts"))
        stagnation_threshold = 25 * 60.0

        render_kpis([
            {"label": "System status", "value": {"OK": "HEALTHY", "WARN": "WARNING", "ERROR": "ERROR"}.get(status, status),
             "sub": detail, "tone": "gain" if status == "OK" else ("warn" if status == "WARN" else "loss")},
            {"label": "Last heartbeat", "value": f"{fmt_duration(hb_age)} ago" if hb_age is not None else "—",
             "sub": fmt_ts(activity.get("last_fill_ts")) + " last fill" if activity.get("last_fill_ts") else "No fills recorded"},
            {"label": "Feed latency", "value": f"{float(feed_row['latency_ms']):.0f} ms" if feed_row is not None and pd.notna(feed_row.get("latency_ms")) else "—",
             "sub": f"data_feed · {str(feed_row['status'])}" if feed_row is not None else "No feed telemetry"},
            {"label": "Broker latency", "value": f"{float(broker_row['latency_ms']):.0f} ms" if broker_row is not None and pd.notna(broker_row.get("latency_ms")) else "—",
             "sub": f"broker · {str(broker_row['status'])}" if broker_row is not None else "No broker telemetry",
             "tone": "warn" if broker_row is not None and str(broker_row["status"]).upper() == "WARN" else None},
        ])
        st.write("")

        # -------------------------------------------------------- stagnation check
        if not market_open:
            st.info(
                f"Market is closed ({cfg.timezone}: {cfg.market_open}–{cfg.market_close} weekdays), so auto-refresh "
                "and the no-trades stagnation check are paused. The latest stored session is still shown below."
            )
        elif fill_age is not None and fill_age > stagnation_threshold:
            st.warning(
                f"Stagnation warning: no trades for {fmt_duration(fill_age)} (threshold "
                f"{fmt_duration(stagnation_threshold)}). Check the strategy engine and data feed."
            )
        elif fill_age is not None:
            st.success(f"Trading activity is healthy: last fill {fmt_duration(fill_age)} ago (threshold {fmt_duration(stagnation_threshold)}).")

        # ------------------------------------------------------- component status
        st.markdown("#### Component health (latest sample)")
        if health.empty:
            st.info("No system_health records found.")
        else:
            show = pd.DataFrame({
                "Component": health["component"].astype(str),
                "Status": health["status"].astype(str),
                "Latency (ms)": health["latency_ms"].astype(float),
                "Age (s)": health["age_seconds"].astype(float).round(1),
                "Last sample (ET)": health["ts_utc"].map(lambda v: fmt_ts(v)),
                "Message": health["message"].fillna("").astype(str),
            })
            stale = health["age_seconds"].astype(float) > float(cfg.stale_heartbeat_seconds)
            show.loc[stale.values, "Status"] = show.loc[stale.values, "Status"].astype(str) + " (STALE)"
            table(
                show, height=38 + 35 * len(show), key="health_table",
                column_config={
                    "Latency (ms)": st.column_config.NumberColumn(format="%.1f"),
                    "Age (s)": st.column_config.NumberColumn(format="%.1f"),
                },
            )
            st.caption(
                "Latest sample for each component. STALE marks a component whose last update is older than "
                f"{int(cfg.stale_heartbeat_seconds)}s. WARN means degraded but running; ERROR means failing."
            )

        st.markdown("#### Latency over time")
        if history.empty or history["latency_ms"].isna().all():
            st.info("No latency samples in the selected date range.")
        else:
            lat = history.dropna(subset=["latency_ms"]).copy()
            lat["local_ts"] = pd.to_datetime(lat["ts_utc"], utc=True).dt.tz_convert("America/New_York")
            fig = go.Figure()
            for i, (component, sub) in enumerate(sorted(lat.groupby("component"), key=lambda kv: str(kv[0]))):
                sub = sub.sort_values("local_ts")
                fig.add_trace(go.Scatter(
                    x=sub["local_ts"], y=sub["latency_ms"], mode="lines", name=str(component),
                    line=dict(width=1.8, color=STRATEGY_COLORS[i % len(STRATEGY_COLORS)]),
                    hovertemplate=f"{component}<br>%{{x|%d %b %H:%M}} ET<br>Latency %{{y:.1f}} ms<extra></extra>",
                ))
            fig.update_yaxes(title_text="ms", rangemode="tozero")
            fig.update_xaxes(tickformat="%d %b %H:%M")
            style_figure(fig, theme, height=320, show_legend=True, hovermode="closest")
            plotly(fig, theme, caption=(
                "Feed, broker and internal component latency in milliseconds (New York time). Spikes above the "
                "broker latency threshold trigger warnings; flat lines near the bottom are healthy internal components."
            ), key="health_latency")

        st.write("")
        # ------------------------------------------------------------------ alerts
        st.markdown("#### Alerts")
        c1, c2, c3 = st.columns([2, 1, 2])
        with c1:
            alert_search = st.text_input("Search alerts (message or category)", key="health_alert_search")
        with c2:
            alert_sev = st.selectbox("Severity", ["ALL", "CRITICAL", "ERROR", "WARN", "INFO"], key="health_alert_sev")
        with c3:
            st.caption("Alerts are shown newest first (up to 300) for the sidebar date range. Unsent alerts show the channel error.")
        alerts, ok_a = load_section(lambda: get_alerts(
            db, mode, filters.start_date, filters.end_date, alert_search.strip(),
            "" if alert_sev == "ALL" else alert_sev,
        ))
        if not ok_a or alerts is None:
            pass
        elif alerts.empty:
            st.info("No alerts match the search and selected date range.")
        else:
            out = pd.DataFrame({
                "Time (ET)": alerts["ts_utc"].map(lambda v: fmt_ts(v)),
                "Severity": alerts["severity"].astype(str),
                "Category": alerts["category"].astype(str),
                "Channel": alerts["channel"].fillna("—").astype(str),
                "Sent": alerts["sent"].astype(bool).map(lambda v: "yes" if v else "NO"),
                "Message": alerts["message"].astype(str),
                "Error": alerts["error"].fillna("").astype(str),
            })
            table(out, height=min(360, 38 + 35 * len(out)), key="alerts_table")
            st.caption(f"{len(out):,} alert(s) shown.")

        st.write("")
        # -------------------------------------------------------------------- logs
        st.markdown("#### Searchable logs")
        d1, d2, d3 = st.columns([2, 1, 2])
        with d1:
            log_search = st.text_input("Search logs (message or component)", key="health_log_search")
        with d2:
            log_level = st.selectbox("Level", ["ALL", "DEBUG", "INFO", "WARN", "ERROR", "CRITICAL"], key="health_log_level")
        with d3:
            st.caption("Logs are shown newest first (up to 300) for the sidebar date range.")
        logs, ok_l = load_section(lambda: get_logs(
            db, mode, filters.start_date, filters.end_date, log_search.strip(),
            "" if log_level == "ALL" else log_level,
        ))
        if not ok_l or logs is None:
            pass
        elif logs.empty:
            st.info("No log entries match the search and selected date range.")
        else:
            out = pd.DataFrame({
                "Time (ET)": logs["ts_utc"].map(lambda v: fmt_ts(v)),
                "Level": logs["level"].astype(str),
                "Component": logs["component"].astype(str),
                "Message": logs["message"].astype(str),
            })
            table(out, height=min(360, 38 + 35 * len(out)), key="logs_table")
            st.caption(f"{len(out):,} log line(s) shown.")
        refresh_stamp()

    render_live_fragment(body, ui.live_interval, key="health_live")
