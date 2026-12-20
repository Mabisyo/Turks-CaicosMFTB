"""Live vs Backtest page: cumulative returns, slippage, fill rates and decay flags."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ..components import (
    badge_html, empty_state, fmt_money, fmt_pct, load_section, plotly, prepare_page, refresh_stamp,
    render_header, render_kpis, render_live_fragment, table,
)
from ..queries import decay_flag, get_live_vs_backtest, get_strategy_daily_pnl, get_strategy_history
from ..theme import palette, style_figure

FLAG_KIND = {"OK": "ok", "WATCH": "warn", "DECAY": "error"}


def render() -> None:
    cfg, db, meta, ui = prepare_page()
    filters = ui.filters
    render_header(cfg, db, ui, meta, subtitle="Are paper/live results tracking the backtest? Returns, slippage, fill rates and decay flags.")
    currency = cfg.currency

    def body() -> None:
        theme = ui.theme
        p = palette(theme)
        data, ok = load_section(lambda: get_live_vs_backtest(db, filters))
        strat_live, ok2 = load_section(lambda: get_strategy_daily_pnl(db, filters))
        strat_hist, ok3 = load_section(lambda: get_strategy_history(db, filters))
        if not ok or data is None:
            return
        daily = data["daily"]
        backtest = data["backtest"]
        if not ok2 or strat_live is None:
            return
        if daily.empty:
            empty_state("No live/paper PnL data in the selected date range.")
            return

        start_cap = float(cfg.starting_capital)
        live = daily.sort_values("session_date").copy()
        live["live_return"] = live["net_pnl"].astype(float).cumsum() / start_cap
        bt = backtest.sort_values("session_date").copy() if not backtest.empty else pd.DataFrame()
        if not bt.empty:
            bt["bt_return"] = bt["daily_return"].astype(float).cumsum()
        live_total = float(live["live_return"].iloc[-1])
        bt_total = float(bt["bt_return"].iloc[-1]) if not bt.empty else 0.0
        flag, shortfall = decay_flag(live_total, bt_total, cfg.decay_watch_pct, cfg.decay_alert_pct)

        render_kpis([
            {"label": "Live / paper return (range)", "value": fmt_pct(live_total, signed=True, decimals=2),
             "sub": f"Net PnL {fmt_money(float(live['net_pnl'].sum()), currency, signed=True)} / {fmt_money(start_cap, currency)} capital",
             "tone": "gain" if live_total > 0 else ("loss" if live_total < 0 else None)},
            {"label": "Backtest return (range)", "value": fmt_pct(bt_total, signed=True, decimals=2) if not bt.empty else "—",
             "sub": "Rebased to the selected date range" if not bt.empty else "No backtest rows in range"},
            {"label": "Shortfall (backtest − live)", "value": fmt_pct(shortfall, signed=True, decimals=2) if not bt.empty else "—",
             "sub": "Positive = live is underperforming the backtest",
             "tone": "loss" if not bt.empty and flag != "OK" else None},
            {"label": "Performance-decay flag", "value": flag,
             "sub": f"WATCH ≥ {cfg.decay_watch_pct * 100:.1f}% · DECAY ≥ {cfg.decay_alert_pct * 100:.1f}% shortfall",
             "tone": "gain" if flag == "OK" else ("warn" if flag == "WATCH" else "loss")},
        ])
        st.write("")

        # -------------------------------------------- slippage & fill rate cards
        live_slip = data["live_slippage"]
        live_fill = data["live_fill"]
        avg_bt = data["avg_backtest"]
        live_slip_avg = float(live_slip["live_slippage_bps"].mean()) if not live_slip.empty else None
        bt_slip_avg = float(avg_bt["backtest_slippage_bps"].mean()) if not avg_bt.empty else None
        if not live_fill.empty and float(live_fill["order_qty"].sum()) > 0:
            live_fill_rate = float(live_fill["filled_qty"].sum() / live_fill["order_qty"].sum())
        else:
            live_fill_rate = None
        bt_fill_rate = float(avg_bt["backtest_fill_rate"].mean()) if not avg_bt.empty else None
        render_kpis([
            {"label": "Live slippage (avg)", "value": f"{live_slip_avg:.2f} bps" if live_slip_avg is not None else "—",
             "sub": "Execution slippage on fills in range"},
            {"label": "Backtest slippage assumption", "value": f"{bt_slip_avg:.2f} bps" if bt_slip_avg is not None else "—",
             "sub": "Average modelled slippage"},
            {"label": "Live fill rate", "value": fmt_pct(live_fill_rate) if live_fill_rate is not None else "—",
             "sub": "Filled quantity / ordered quantity (orders)"},
            {"label": "Backtest fill rate", "value": fmt_pct(bt_fill_rate) if bt_fill_rate is not None else "—",
             "sub": "Average modelled fill rate"},
        ])
        st.write("")

        # ------------------------------------------------------ cumulative returns
        st.markdown("#### Cumulative returns: live vs backtest")
        if bt.empty:
            empty_state("No backtest results for the selected date range, so no comparison can be drawn.")
        else:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=live["session_date"], y=live["live_return"] * 100.0, mode="lines", name="Live / paper",
                line=dict(color=p["accent"], width=2.4),
                hovertemplate="Live · %{x|%d %b %Y}<br>Return %{y:.2f}%<extra></extra>",
            ))
            fig.add_trace(go.Scatter(
                x=bt["session_date"], y=bt["bt_return"] * 100.0, mode="lines", name="Backtest",
                line=dict(color=p["muted"], width=2.0, dash="dash"),
                hovertemplate="Backtest · %{x|%d %b %Y}<br>Return %{y:.2f}%<extra></extra>",
            ))
            fig.add_hline(y=0, line_width=1, line_color=p["border"])
            fig.update_yaxes(ticksuffix="%", title_text="Cumulative return")
            fig.update_xaxes(tickformat="%d %b")
            style_figure(fig, theme, height=340, show_legend=True, hovermode="x unified")
            plotly(fig, theme, caption=(
                "Cumulative return (% of starting capital) from the start of the selected range. Both lines are "
                "rebased to 0% on day one so the shapes are directly comparable. The live line below the dashed "
                "backtest line means real results are lagging expectations."
            ), key="vs_returns")

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("#### Slippage: live vs backtest expectation")
            if live_slip.empty or avg_bt.empty:
                empty_state("No slippage data for the selected range.")
            else:
                slip = pd.merge(
                    live_slip[["session_date", "live_slippage_bps"]],
                    avg_bt[["session_date", "backtest_slippage_bps"]], on="session_date", how="inner",
                )
                if slip.empty:
                    empty_state("No overlapping dates between live fills and backtest results.")
                else:
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=slip["session_date"], y=slip["live_slippage_bps"], mode="lines", name="Live",
                        line=dict(color=p["accent"], width=2.0),
                        hovertemplate="Live · %{x|%d %b}<br>%{y:.2f} bps<extra></extra>",
                    ))
                    fig.add_trace(go.Scatter(
                        x=slip["session_date"], y=slip["backtest_slippage_bps"], mode="lines", name="Backtest",
                        line=dict(color=p["muted"], width=2.0, dash="dash"),
                        hovertemplate="Backtest · %{x|%d %b}<br>%{y:.2f} bps<extra></extra>",
                    ))
                    fig.update_yaxes(ticksuffix=" bps", rangemode="tozero")
                    fig.update_xaxes(tickformat="%d %b")
                    style_figure(fig, theme, height=300, show_legend=True, hovermode="x unified")
                    plotly(fig, theme, caption=(
                        "Average slippage per fill (basis points) each day, live versus the backtest assumption. "
                        "Live consistently above the dashed line means trading is costlier than modelled."
                    ), key="vs_slippage")
        with col_b:
            st.markdown("#### Fill rate: live vs backtest expectation")
            if live_fill.empty or avg_bt.empty:
                empty_state("No order/fill data for the selected range.")
            else:
                lf = live_fill.copy()
                lf["live_fill_rate"] = lf["filled_qty"] / lf["order_qty"].replace(0, float("nan"))
                ff = pd.merge(
                    lf[["session_date", "live_fill_rate"]],
                    avg_bt[["session_date", "backtest_fill_rate"]], on="session_date", how="inner",
                )
                if ff.empty:
                    empty_state("No overlapping dates between live orders and backtest results.")
                else:
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=ff["session_date"], y=ff["live_fill_rate"] * 100.0, mode="lines", name="Live",
                        line=dict(color=p["accent"], width=2.0),
                        hovertemplate="Live · %{x|%d %b}<br>Fill rate %{y:.1f}%<extra></extra>",
                    ))
                    fig.add_trace(go.Scatter(
                        x=ff["session_date"], y=ff["backtest_fill_rate"] * 100.0, mode="lines", name="Backtest",
                        line=dict(color=p["muted"], width=2.0, dash="dash"),
                        hovertemplate="Backtest · %{x|%d %b}<br>Fill rate %{y:.1f}%<extra></extra>",
                    ))
                    fig.update_yaxes(ticksuffix="%", title_text="Fill rate")
                    fig.update_xaxes(tickformat="%d %b")
                    style_figure(fig, theme, height=300, show_legend=True, hovermode="x unified")
                    plotly(fig, theme, caption=(
                        "Share of ordered quantity that actually filled each day (filled qty ÷ ordered qty). A live "
                        "line below the backtest assumption means more orders are cancelled, rejected or partially filled."
                    ), key="vs_fill")

        st.write("")
        st.markdown("#### Performance-decay flags by strategy")
        if strat_live.empty or bt.empty:
            empty_state("No per-strategy live or backtest data for the selected range.")
        else:
            bt_strat = data["backtest_strategy"]
            weight_map: dict[str, float] = {}
            if ok3 and strat_hist is not None and not strat_hist.empty:
                weight_map = {
                    str(k): float(v)
                    for k, v in strat_hist.groupby("strategy")["capital_weight"].mean().items()
                }
            rows = []
            if not bt_strat.empty:
                for strategy in sorted(strat_live["strategy"].astype(str).unique()):
                    live_sub = strat_live.loc[strat_live["strategy"].astype(str) == strategy].sort_values("session_date")
                    bt_sub = bt_strat.loc[bt_strat["strategy"].astype(str) == strategy].sort_values("session_date")
                    # Compare both on the strategy's allocated capital: live PnL divided by
                    # its average capital allocation over the range, and the backtest return
                    # is already measured on allocation.
                    weight = weight_map.get(strategy) or 1.0
                    allocated = max(1.0, start_cap * weight)
                    live_ret = float(live_sub["net_pnl"].astype(float).sum()) / allocated
                    bt_ret = float(bt_sub["daily_return"].astype(float).sum()) if not bt_sub.empty else 0.0
                    s_flag, s_short = decay_flag(live_ret, bt_ret, cfg.decay_watch_pct, cfg.decay_alert_pct)
                    rows.append({"strategy": strategy, "live": live_ret, "bt": bt_ret,
                                 "shortfall": s_short, "flag": s_flag, "has_bt": not bt_sub.empty})
            if not rows:
                empty_state("No matching backtest strategy rows for the selected filters.")
            else:
                badges = "".join(
                    badge_html(f"{r['strategy']}: {r['flag']}", FLAG_KIND.get(r["flag"], "info"))
                    for r in rows
                )
                st.markdown(f"<div class='etf-pill-row' style='margin-bottom:10px'>{badges}</div>", unsafe_allow_html=True)
                out = pd.DataFrame({
                    "Strategy": [r["strategy"] for r in rows],
                    "Live return": [fmt_pct(r["live"], signed=True, decimals=2) for r in rows],
                    "Backtest return": [fmt_pct(r["bt"], signed=True, decimals=2) if r["has_bt"] else "—" for r in rows],
                    "Shortfall": [fmt_pct(r["shortfall"], signed=True, decimals=2) if r["has_bt"] else "—" for r in rows],
                    "Flag": [r["flag"] for r in rows],
                })
                table(out, height=38 + 35 * len(out), key="vs_flags_table")
                st.caption(
                    "Each strategy's cumulative return in the selected range, measured on its average "
                    "allocated capital (live PnL ÷ average allocated capital, versus the backtest return on "
                    "allocation), is compared with its backtest expectation. "
                    f"OK: shortfall below {cfg.decay_watch_pct * 100:.1f}% · WATCH: {cfg.decay_watch_pct * 100:.1f}–"
                    f"{cfg.decay_alert_pct * 100:.1f}% · DECAY: at or above {cfg.decay_alert_pct * 100:.1f}%. "
                    "Shortfall = backtest return minus live return. The top cards compare the whole portfolio "
                    "(net PnL ÷ total starting capital)."
                )
        refresh_stamp()

    render_live_fragment(body, ui.live_interval, key="vs_live")
