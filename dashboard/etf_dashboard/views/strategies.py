"""Strategies page: per-strategy performance and capital allocation over time."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ..components import (
    empty_state, fmt_money, fmt_pct, load_section, plotly, prepare_page, refresh_stamp,
    render_header, render_kpis, render_live_fragment, table,
)
from ..queries import get_strategy_daily_pnl, get_strategy_history, get_strategy_latest
from ..theme import STRATEGY_COLORS, palette, style_figure


def render() -> None:
    cfg, db, meta, ui = prepare_page()
    filters = ui.filters
    render_header(cfg, db, ui, meta, subtitle="How each strategy is performing and how capital is allocated across them.")
    currency = cfg.currency

    def body() -> None:
        theme = ui.theme
        p = palette(theme)
        latest, ok1 = load_section(lambda: get_strategy_latest(db, filters.mode))
        history, ok2 = load_section(lambda: get_strategy_history(db, filters))
        daily, ok3 = load_section(lambda: get_strategy_daily_pnl(db, filters))
        if not (ok1 and ok2 and ok3):
            return
        assert latest is not None and history is not None and daily is not None
        if not filters.strategies:
            latest_view = latest
        else:
            latest_view = latest.loc[latest["strategy"].isin(filters.strategies)]
        if latest_view.empty and history.empty:
            empty_state("No strategy performance data for the selected filters.")
            return

        top = latest_view.sort_values("cumulative_pnl", ascending=False).iloc[0] if not latest_view.empty else None
        best_sharpe = latest_view.sort_values("sharpe", ascending=False).iloc[0] if not latest_view.empty else None
        range_pnl = float(daily["net_pnl"].sum()) if not daily.empty else 0.0
        render_kpis([
            {"label": "Strategies", "value": f"{len(latest_view):,}",
             "sub": "Selected by sidebar filter" if filters.strategies else "All configured strategies"},
            {"label": "Top strategy (all-time)", "value": str(top["strategy"]) if top is not None else "—",
             "sub": fmt_money(float(top["cumulative_pnl"]), currency, signed=True) if top is not None else "",
             "tone": "gain" if top is not None and float(top["cumulative_pnl"]) > 0 else (
                 "loss" if top is not None and float(top["cumulative_pnl"]) < 0 else None)},
            {"label": "Best Sharpe", "value": str(best_sharpe["strategy"]) if best_sharpe is not None else "—",
             "sub": f"Sharpe {float(best_sharpe['sharpe']):.2f}" if best_sharpe is not None else ""},
            {"label": "Net PnL in selected range", "value": fmt_money(range_pnl, currency, signed=True),
             "sub": "Sum of daily strategy PnL after costs",
             "tone": "gain" if range_pnl > 0 else ("loss" if range_pnl < 0 else None)},
        ])
        st.write("")

        st.markdown("#### Latest performance snapshot")
        if latest_view.empty:
            empty_state("No latest performance snapshot for the selected filters.")
        else:
            out = pd.DataFrame({
                "Strategy": latest_view["strategy"].astype(str),
                "Cumulative PnL": latest_view["cumulative_pnl"].astype(float).map(lambda v: fmt_money(v, currency, signed=True)),
                "Daily PnL": latest_view["daily_pnl"].astype(float).map(lambda v: fmt_money(v, currency, signed=True)),
                "Win rate": latest_view["win_rate"].astype(float).map(fmt_pct),
                "Sharpe": latest_view["sharpe"].astype(float).map(lambda v: f"{v:.2f}"),
                "Max drawdown": latest_view["max_drawdown"].astype(float).map(lambda v: fmt_money(v, currency)),
                "Avg trade": latest_view["avg_trade"].astype(float).map(lambda v: fmt_money(v, currency, signed=True, decimals=2)),
                "Trades": latest_view["trade_count"].astype(int).map(lambda v: f"{v:,}"),
                "Capital weight": latest_view["capital_weight"].astype(float).map(lambda v: fmt_pct(v)),
            })
            table(out, height=38 + 35 * len(out))
            st.caption(
                "Latest snapshot per strategy (all-time cumulative PnL, expanding win rate and Sharpe, max drawdown "
                "from the strategy's PnL peak, average net PnL per closed trade, cumulative trade count and current "
                "capital allocation weight)."
            )

        st.write("")
        col_a, col_b = st.columns([1.25, 1.0])
        with col_a:
            st.markdown("#### Cumulative PnL by strategy")
            if daily.empty:
                empty_state("No per-strategy daily PnL in the selected range.")
            else:
                grouped = daily.sort_values("session_date").copy()
                grouped["range_cum"] = grouped.groupby("strategy")["net_pnl"].cumsum()
                fig = go.Figure()
                for i, (strategy, sub) in enumerate(grouped.groupby("strategy", sort=True)):
                    color = STRATEGY_COLORS[i % len(STRATEGY_COLORS)]
                    fig.add_trace(go.Scatter(
                        x=sub["session_date"], y=sub["range_cum"], mode="lines", name=str(strategy),
                        line=dict(color=color, width=2.0),
                        hovertemplate=f"{strategy}<br>%{{x|%d %b %Y}}<br>Cumulative PnL $%{{y:,.2f}}<extra></extra>",
                    ))
                fig.add_hline(y=0, line_width=1, line_color=p["border"])
                fig.update_yaxes(tickprefix="$", tickformat=",.0f")
                fig.update_xaxes(tickformat="%d %b")
                style_figure(fig, theme, height=340, show_legend=True, hovermode="closest")
                plotly(fig, theme, caption=(
                    "Cumulative net PnL after costs for each strategy, rebased to zero at the start of the selected "
                    "date range. Lines above zero are profitable; diverging lines show which strategies drive results."
                ), key="strat_cum")
        with col_b:
            st.markdown("#### Capital allocation weights over time")
            if history.empty:
                empty_state("No capital allocation history in the selected range.")
            else:
                pivot = history.pivot_table(index="session_date", columns="strategy",
                                            values="capital_weight", aggfunc="last").sort_index()
                fig = go.Figure()
                for i, strategy in enumerate(sorted(pivot.columns)):
                    color = STRATEGY_COLORS[i % len(STRATEGY_COLORS)]
                    fig.add_trace(go.Scatter(
                        x=pivot.index, y=pivot[strategy] * 100.0, mode="lines", name=str(strategy),
                        stackgroup="weights", line=dict(color=color, width=1.2),
                        hovertemplate=f"{strategy}<br>%{{x|%d %b %Y}}<br>Weight %{{y:.1f}}%<extra></extra>",
                    ))
                fig.update_yaxes(ticksuffix="%", rangemode="tozero")
                fig.update_xaxes(tickformat="%d %b")
                style_figure(fig, theme, height=340, show_legend=True, hovermode="closest")
                plotly(fig, theme, caption=(
                    "Share of capital assigned to each strategy over time (100% stacked). A widening band means "
                    "the allocator is giving that strategy more risk budget."
                ), key="strat_weights")
        refresh_stamp()

    render_live_fragment(body, ui.live_interval, key="strategies_live")
