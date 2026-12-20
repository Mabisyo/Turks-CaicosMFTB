"""Trades page: filterable/sortable fills table, CSV export and PnL distributions."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ..components import (
    empty_state, fmt_money, fmt_pct, load_section, plotly, prepare_page, refresh_stamp,
    render_header, render_kpis, render_live_fragment, table,
)
from ..queries import get_fills
from ..theme import fmt_ts, palette, style_figure


def render() -> None:
    cfg, db, meta, ui = prepare_page()
    filters = ui.filters
    render_header(cfg, db, ui, meta, subtitle="Explore every fill, export trades to CSV and inspect PnL, holding time and timing patterns.")
    currency = cfg.currency

    def body() -> None:
        theme = ui.theme
        p = palette(theme)
        fills, ok = load_section(lambda: get_fills(db, filters))
        if not ok or fills is None:
            return
        if fills.empty:
            empty_state("No fills match the selected global date range, ticker and strategy filters.")
            return

        st.markdown("#### Narrow the trades")
        c1, c2, c3 = st.columns([1, 1, 2])
        with c1:
            side = st.selectbox("Side", ["All sides", "BUY", "SELL"], key="trades_side")
        with c2:
            result = st.selectbox("Result", ["All fills", "Winners", "Losers", "Opening fills (no PnL)"], key="trades_result")
        with c3:
            st.caption(
                "Global date range, ticker and strategy filters are in the sidebar. The table below is sortable by "
                "clicking a column header; use the CSV button to export exactly the rows currently shown."
            )

        view = fills.copy()
        if side != "All sides":
            view = view.loc[view["side"].astype(str).str.upper() == side]
        if result == "Winners":
            view = view.loc[view["pnl"].notna() & (view["pnl"] > 0)]
        elif result == "Losers":
            view = view.loc[view["pnl"].notna() & (view["pnl"] < 0)]
        elif result == "Opening fills (no PnL)":
            view = view.loc[view["pnl"].isna()]

        closed_all = fills.dropna(subset=["pnl"])
        if not closed_all.empty:
            pnls = closed_all["pnl"].astype(float)
            wins = int((pnls > 0).sum())
            win_rate = wins / len(pnls)
            avg_pnl = float(pnls.mean())
            total_pnl = float(pnls.sum())
        else:
            win_rate = avg_pnl = total_pnl = 0.0

        closed_view = view.dropna(subset=["pnl"])
        render_kpis([
            {"label": "Closed trades (current filters)", "value": f"{len(closed_view):,}",
             "sub": f"{len(view):,} rows shown (incl. entries)", "tone": None},
            {"label": "Realized net PnL", "value": fmt_money(total_pnl, currency, signed=True),
             "sub": "After costs (selected global filters)", "tone": "gain" if total_pnl > 0 else ("loss" if total_pnl < 0 else None)},
            {"label": "Win rate", "value": fmt_pct(win_rate), "sub": f"{wins:,} winners of {len(closed_all):,} closed trades"},
            {"label": "Average PnL per trade", "value": fmt_money(avg_pnl, currency, signed=True, decimals=2),
             "sub": "Net of costs", "tone": "gain" if avg_pnl > 0 else ("loss" if avg_pnl < 0 else None)},
        ])
        st.write("")

        # ------------------------------------------------------------- table
        st.markdown("#### Trades table")
        if view.empty:
            empty_state("No fills match these page filters. Try a different side or result filter.")
        else:
            display = pd.DataFrame({
                "Time (ET)": view["ts_utc"].map(lambda v: fmt_ts(v)),
                "Session": view["session_date"].map(lambda v: v.isoformat() if hasattr(v, "isoformat") else str(v)),
                "Ticker": view["symbol"].astype(str),
                "Strategy": view["strategy"].astype(str),
                "Side": view["side"].astype(str),
                "Qty": view["qty"].astype(float),
                "Price": view["price"].astype(float),
                "Commission": view["commission"].astype(float),
                "Fees": view["fees"].astype(float),
                "Slippage (bps)": view["slippage_bps"].astype(float),
                "Net PnL": view["pnl"].astype(float),
                "Holding (min)": (view["holding_seconds"].astype(float) / 60.0),
                "Fill ID": view["fill_id"].astype(str),
            })
            table(
                display,
                height=420,
                key="trades_table",
                column_config={
                    "Qty": st.column_config.NumberColumn(format="%.0f"),
                    "Price": st.column_config.NumberColumn(format="%.2f"),
                    "Commission": st.column_config.NumberColumn(format="%.2f"),
                    "Fees": st.column_config.NumberColumn(format="%.2f"),
                    "Slippage (bps)": st.column_config.NumberColumn(format="%.2f"),
                    "Net PnL": st.column_config.NumberColumn(format="%.2f", help="Net realized PnL after costs (closing fills only)"),
                    "Holding (min)": st.column_config.NumberColumn(format="%.1f"),
                },
            )
            csv_bytes = view.drop(columns=["mode"], errors="ignore").to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download shown trades as CSV",
                data=csv_bytes,
                file_name=f"trades_{filters.start_date.isoformat()}_{filters.end_date.isoformat()}.csv",
                mime="text/csv",
                key="trades_download",
            )
            st.caption(
                "One row per fill. BUY fills open a position (Net PnL blank); SELL fills close it and carry the "
                "realized net PnL after commission and fees. Holding time is shown in minutes for closing fills."
            )

        st.write("")
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("#### PnL per trade distribution")
            if closed_all.empty:
                empty_state("No closed trades (with realized PnL) in the selected range.")
            else:
                pnls = closed_all["pnl"].astype(float)
                fig = go.Figure()
                fig.add_trace(go.Histogram(
                    x=pnls, nbinsx=40, marker=dict(color=p["accent"], line=dict(width=0)),
                    name="Closed trades", hovertemplate="PnL $%{x:,.0f}<br>%{y} trades<extra></extra>",
                ))
                fig.add_vline(x=0, line_width=1, line_color=p["border"])
                fig.add_vline(x=float(pnls.mean()), line_width=1.2, line_dash="dash", line_color=p["warn"],
                              annotation_text="avg", annotation_position="top right")
                fig.update_xaxes(tickprefix="$", tickformat=",.0f")
                fig.update_yaxes(title_text="Trades")
                style_figure(fig, theme, height=300, hovermode="closest")
                plotly(fig, theme, caption=(
                    "How many closed trades made or lost each dollar amount. Bars right of zero are winners, left "
                    f"are losers; the dashed line marks the average trade ({fmt_money(float(pnls.mean()), currency, signed=True, decimals=2)})."
                ), key="trades_pnl_hist")
        with col_b:
            st.markdown("#### Holding time distribution")
            if closed_all.empty:
                empty_state("No closed trades in the selected range.")
            else:
                hold = closed_all["holding_seconds"].dropna().astype(float) / 60.0
                if hold.empty:
                    empty_state("No holding-time data for closed trades.")
                else:
                    fig = go.Figure()
                    fig.add_trace(go.Histogram(
                        x=hold, nbinsx=36, marker=dict(color=p["purple"], line=dict(width=0)),
                        hovertemplate="Holding %{x:.0f} min<br>%{y} trades<extra></extra>",
                    ))
                    fig.update_xaxes(title_text="Minutes held")
                    fig.update_yaxes(title_text="Trades")
                    style_figure(fig, theme, height=300, hovermode="closest")
                    plotly(fig, theme, caption=(
                        "How long winning and losing trades were held before closing. A long right tail means a few "
                        "trades stayed open much longer than usual."
                    ), key="trades_hold_hist")

        st.write("")
        st.markdown("#### Trade activity heatmap (weekday × hour, New York time)")
        local = pd.to_datetime(fills["ts_utc"], utc=True).dt.tz_convert("America/New_York")
        heat = pd.DataFrame({"weekday": local.dt.dayofweek, "hour": local.dt.hour})
        heat = heat.loc[heat["weekday"] < 5]
        if heat.empty:
            empty_state("No fills for the heatmap in the selected range.")
        else:
            days = ["Mon", "Tue", "Wed", "Thu", "Fri"]
            hours = sorted(int(h) for h in heat["hour"].unique())
            pivot = heat.pivot_table(index="weekday", columns="hour", aggfunc="size", fill_value=0)
            pivot = pivot.reindex(index=range(5), columns=hours, fill_value=0)
            z = pivot.values
            text = [[str(int(v)) if v else "" for v in row] for row in z]
            fig = go.Figure(go.Heatmap(
                z=z, x=[f"{h:02d}:00" for h in hours], y=days, text=text, texttemplate="%{text}",
                textfont=dict(size=10, color=p["text"]),
                colorscale=[[0, p["card"]], [0.05, "rgba(59,130,246,0.25)"], [1, p["accent"]]],
                showscale=False, xgap=3, ygap=3,
                hovertemplate="%{y} %{x} ET<br>%{z} fills<extra></extra>",
            ))
            fig.update_yaxes(autorange="reversed")
            style_figure(fig, theme, height=260, hovermode="closest")
            plotly(fig, theme, caption=(
                "Number of fills placed in each weekday/hour slot. Brighter cells show busier trading periods; "
                "quiet slots (like the lunch hour) can be compared at a glance."
            ), key="trades_heatmap")
        refresh_stamp()

    render_live_fragment(body, ui.live_interval, key="trades_live")
