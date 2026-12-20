"""Overview page: portfolio PnL today/week/month/all-time, equity, drawdown."""

from __future__ import annotations

from datetime import date

import plotly.graph_objects as go
import streamlit as st

from ..components import (
    empty_state, fmt_money, fmt_pct, load_section, plotly, prepare_page, refresh_stamp,
    render_header, render_kpis, render_live_fragment,
)
from ..db import DatabaseError
from ..queries import Filters, get_intraday_pnl, get_overview
from ..theme import fmt_ts, palette, style_figure


def _ny_local(series):
    import pandas as pd

    return pd.to_datetime(series, utc=True).dt.tz_convert("America/New_York")


def _pnl_tone(value: float) -> str | None:
    if value > 0:
        return "gain"
    if value < 0:
        return "loss"
    return None


def render() -> None:
    cfg, db, meta, ui = prepare_page()
    render_header(cfg, db, ui, meta, subtitle="Portfolio performance at a glance: PnL, win rate, drawdown and exposure.")
    filters = ui.filters

    def body() -> None:
        theme = ui.theme
        p = palette(theme)
        data, ok = load_section(lambda: get_overview(db, filters))
        if not ok or data is None:
            return
        k = data["kpis"]
        currency = cfg.currency
        session_date: date | None = k["session_date"]
        session_label = session_date.strftime("%a %d %b %Y") if session_date else "no sessions yet"

        render_kpis([
            {"label": "Today's net PnL (after costs)", "value": fmt_money(k["today_net_pnl"], currency, signed=True),
             "sub": f"Latest session: {session_label}", "tone": _pnl_tone(k["today_net_pnl"])},
            {"label": "This week", "value": fmt_money(k["week_net_pnl"], currency, signed=True),
             "sub": "Last 7 calendar days", "tone": _pnl_tone(k["week_net_pnl"])},
            {"label": "This month", "value": fmt_money(k["month_net_pnl"], currency, signed=True),
             "sub": "Last 30 calendar days", "tone": _pnl_tone(k["month_net_pnl"])},
            {"label": "All-time net PnL", "value": fmt_money(k["all_time_net_pnl"], currency, signed=True),
             "sub": f"After {fmt_money(k['all_time_costs'], currency)} costs", "tone": _pnl_tone(k["all_time_net_pnl"])},
        ])
        st.write("")
        render_kpis([
            {"label": "Win rate", "value": fmt_pct(k["win_rate"]),
             "sub": f"{int(k['trade_count']):,} closed trades"},
            {"label": "Current drawdown", "value": fmt_money(k["current_drawdown"], currency),
             "sub": f"Max drawdown {fmt_money(k['max_drawdown'], currency)}",
             "tone": "loss" if k["current_drawdown"] < 0 else None},
            {"label": "Open exposure", "value": fmt_money(k["open_gross_exposure"], currency),
             "sub": f"Net {fmt_money(k['open_net_exposure'], currency, signed=True)} · {int(k['open_positions'])} positions"},
            {"label": "Active mode", "value": str(filters.mode),
             "sub": "Read-only dashboard" if not cfg.kill_switch_enabled else "Read-only + request-only kill switch"},
        ])

        st.write("")
        col_left, col_right = st.columns([1.35, 1.0])
        curve = data["curve"]
        with col_left:
            st.markdown("#### Equity curve")
            if curve.empty:
                empty_state("No daily PnL data in the selected date range.")
            else:
                baseline = 0.0
                x = curve["session_date"]
                y_col = "range_equity" if "range_equity" in curve.columns else "equity"
                y = curve[y_col]
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=x, y=y, mode="lines", name="Equity",
                    line=dict(color=p["accent"], width=2.4),
                    fill="tozeroy", fillcolor="rgba(59,130,246,0.10)",
                    customdata=curve["net_pnl"],
                    hovertemplate="%{x|%a %d %b %Y}<br>Equity $%{y:,.2f}<br>Net PnL $%{customdata:,.2f}<extra></extra>",
                ))
                if y_col == "range_equity":
                    lo, hi = float(y.min()), float(y.max())
                    pad = max(100.0, (hi - lo) * 0.35)
                    fig.update_yaxes(range=[lo - pad * 1.8, hi + pad])
                    # explicit baseline not drawn to avoid distorting the scale
                    fig.data[0].update(fill=None)
                fig.update_yaxes(tickprefix="$", tickformat=",.0f")
                fig.update_xaxes(tickformat="%d %b")
                style_figure(fig, theme, height=330, hovermode="x")
                plotly(fig, theme, caption=(
                    "Portfolio equity in the selected range, after costs. Starts from the "
                    f"configured starting capital ({fmt_money(cfg.starting_capital, currency)}) plus prior PnL. "
                    "Hover a point to see the day's net PnL."
                ), key="ov_equity")

        with col_right:
            st.markdown("#### Today's intraday PnL")
            intraday = None
            if session_date is not None:
                intraday, ok_intra = load_section(
                    lambda: get_intraday_pnl(db, filters.mode, session_date, filters.strategies)
                )
                if not ok_intra:
                    intraday = None
            if intraday is None or intraday.empty:
                empty_state("No intraday PnL data for the latest session.")
            else:
                color = p["gain"] if float(intraday["day_pnl_cum"].iloc[-1]) >= 0 else p["loss"]
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=_ny_local(intraday["ts_utc"]), y=intraday["day_pnl_cum"], mode="lines",
                    line=dict(color=color, width=2.4),
                    fill="tozeroy", fillcolor=("rgba(34,197,94,0.12)" if color == p["gain"] else "rgba(248,81,73,0.12)"),
                    hovertemplate="%{x|%H:%M} ET<br>Cumulative PnL $%{y:,.2f}<extra></extra>",
                ))
                fig.add_hline(y=0, line_width=1, line_color=p["border"])
                fig.update_yaxes(tickprefix="$", tickformat=",.0f")
                fig.update_xaxes(tickformat="%H:%M")
                style_figure(fig, theme, height=330, hovermode="x")
                plotly(fig, theme, caption=(
                    f"Cumulative net PnL after costs for {session_label} (New York time). "
                    "The line turns green when the session finishes positive and red when negative."
                ), key="ov_intraday")

        refresh_stamp()

    render_live_fragment(body, ui.live_interval, key="overview_live")
