"""Today page: latest session intraday PnL, price chart with fills, positions, feed."""

from __future__ import annotations

from dataclasses import replace

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ..components import (
    empty_state, fmt_money, fmt_pct, load_section, plotly, prepare_page, refresh_stamp,
    render_header, render_kpis, render_live_fragment, table,
)
from ..queries import (
    Filters, get_daily_portfolio, get_fills, get_intraday_pnl, get_meta, get_positions,
    get_prices_intraday, latest_session_date_any,
)
from ..theme import fmt_num, fmt_ts, palette, split_timestamps, style_figure


def _ny_local(series):
    return pd.to_datetime(series, utc=True).dt.tz_convert("America/New_York")


def _tone(value: float) -> str | None:
    return "gain" if value > 0 else ("loss" if value < 0 else None)


def render() -> None:
    cfg, db, meta, ui = prepare_page()
    filters = ui.filters
    session_date, ok = load_section(lambda: latest_session_date_any(db, filters.mode))
    if not ok:
        return
    label = session_date.strftime("%A %d %B %Y") if session_date else "no session"
    render_header(cfg, db, ui, meta, subtitle=f"Latest session: {label} (all times shown in New York time).")
    if session_date is None:
        empty_state("No sessions found for the active mode.")
        return

    currency = cfg.currency

    def body() -> None:
        theme = ui.theme
        p = palette(theme)
        day_filters = replace(filters, start_date=session_date, end_date=session_date)

        # --- data -----------------------------------------------------------
        daily, ok_d = load_section(lambda: get_daily_portfolio(db, filters.mode, filters.strategies))
        fills_today, ok_f = load_section(lambda: get_fills(db, day_filters))
        positions, ok_p = load_section(
            lambda: get_positions(db, filters.mode, filters.strategies, filters.symbols)
        )
        intraday, ok_i = load_section(
            lambda: get_intraday_pnl(db, filters.mode, session_date, filters.strategies)
        )
        prices, ok_pr = load_section(lambda: get_prices_intraday(db, session_date, filters.symbols))
        if not (ok_d and ok_f and ok_p and ok_i and ok_pr):
            return
        assert daily is not None and fills_today is not None and positions is not None
        assert intraday is not None and prices is not None

        today_rows = daily.loc[daily["session_date"] == session_date] if not daily.empty else daily
        today_net = float(today_rows["net_pnl"].sum()) if not today_rows.empty else 0.0
        today_trades = int(today_rows["trades_count"].sum()) if not today_rows.empty else 0
        today_wins = int(today_rows["winning_trades"].sum()) if not today_rows.empty else 0
        today_wr = (today_wins / today_trades) if today_trades else 0.0
        gross_exp = float(positions["market_value"].abs().sum()) if not positions.empty else 0.0
        net_exp = float(positions["market_value"].sum()) if not positions.empty else 0.0

        render_kpis([
            {"label": "Today's net PnL (after costs)", "value": fmt_money(today_net, currency, signed=True),
             "sub": label, "tone": _tone(today_net)},
            {"label": "Closed trades today", "value": f"{today_trades:,}",
             "sub": f"Win rate {fmt_pct(today_wr)}"},
            {"label": "Open positions", "value": f"{len(positions):,}",
             "sub": f"Gross {fmt_money(gross_exp, currency)} · Net {fmt_money(net_exp, currency, signed=True)}"},
            {"label": "Intraday data points", "value": f"{len(intraday):,}",
             "sub": f"{len(fills_today):,} fills today"},
        ])
        st.write("")

        # --- intraday PnL ---------------------------------------------------
        st.markdown("#### Intraday PnL")
        if intraday.empty:
            empty_state("No intraday PnL snapshots for the latest session.")
        else:
            last = float(intraday["day_pnl_cum"].iloc[-1])
            color = p["gain"] if last >= 0 else p["loss"]
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=_ny_local(intraday["ts_utc"]), y=intraday["day_pnl_cum"], mode="lines",
                line=dict(color=color, width=2.4), fill="tozeroy",
                fillcolor=("rgba(34,197,94,0.12)" if last >= 0 else "rgba(248,81,73,0.12)"),
                hovertemplate="%{x|%H:%M} ET<br>Cumulative PnL $%{y:,.2f}<extra></extra>",
            ))
            fig.add_hline(y=0, line_width=1, line_color=p["border"])
            fig.update_yaxes(tickprefix="$", tickformat=",.0f")
            fig.update_xaxes(tickformat="%H:%M")
            style_figure(fig, theme, height=300, hovermode="x")
            plotly(fig, theme, caption=(
                "Cumulative net PnL since the open, after costs. Hover to see the running total at each "
                "5-minute snapshot; the line ends at the session's final PnL."
            ), key="today_pnl")

        # --- price chart with entry/exit markers -----------------------------
        st.markdown("#### ETF price and entry / exit markers")
        available_symbols = sorted(set(prices["symbol"].astype(str))) if not prices.empty else []
        if not available_symbols:
            empty_state("No intraday prices for the selected ticker filter on the latest session.")
        else:
            default_idx = 0
            if len(available_symbols) > 1 and filters.symbols:
                default_idx = 0
            symbol = st.selectbox(
                "Ticker", options=available_symbols, index=default_idx, key="today_symbol_select",
                help="Choose which ETF to plot; markers show today's BUY (entry) and SELL (exit) fills.",
            )
            sym_prices = prices.loc[prices["symbol"] == symbol].sort_values("ts_utc")
            sym_fills = fills_today.loc[fills_today["symbol"] == symbol].sort_values("ts_utc") if not fills_today.empty else fills_today
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=_ny_local(sym_prices["ts_utc"]), y=sym_prices["price"], mode="lines", name="Price",
                line=dict(color=p["accent"], width=2.2),
                hovertemplate="%{x|%H:%M} ET<br>Price $%{y:,.2f}<extra></extra>",
            ))
            if not sym_fills.empty:
                for side, marker_symbol, color, name in (
                    ("BUY", "triangle-up", p["gain"], "BUY (entry)"),
                    ("SELL", "triangle-down", p["loss"], "SELL (exit)"),
                ):
                    sub = sym_fills.loc[sym_fills["side"].astype(str).str.upper() == side]
                    if sub.empty:
                        continue
                    custom = list(zip(sub["strategy"].astype(str), sub["qty"].astype(float),
                                      sub["pnl"].fillna(0.0).astype(float)))
                    fig.add_trace(go.Scatter(
                        x=_ny_local(sub["ts_utc"]), y=sub["price"], mode="markers", name=name,
                        marker=dict(symbol=marker_symbol, size=12, color=color,
                                    line=dict(width=1, color=p["bg"])),
                        customdata=custom,
                        hovertemplate=(
                            f"{side} · %{{customdata[0]}}<br>%{{x|%H:%M}} ET<br>"
                            "Price $%{y:,.2f} · Qty %{customdata[1]:,.0f}<br>"
                            "Realized PnL $%{customdata[2]:,.2f}<extra></extra>"
                        ),
                    ))
            fig.update_yaxes(tickprefix="$", tickformat=",.2f")
            fig.update_xaxes(tickformat="%H:%M")
            style_figure(fig, theme, height=340, show_legend=True, hovermode="closest")
            caption = (
                f"{symbol} intraday price on {label} with today's fills: green triangles are BUY entries, "
                "red triangles are SELL exits. Closing fills show realized PnL on hover."
            )
            if not sym_fills.empty and sym_fills["pnl"].notna().any():
                pts = sym_fills.dropna(subset=["pnl"])
                caption += f" Closed PnL shown for {len(pts)} exit fill(s) on {symbol}."
            plotly(fig, theme, caption=caption, key="today_price")

        # --- positions + feed ------------------------------------------------
        st.markdown("#### Open positions and live trade feed")
        pos_col, feed_col = st.columns([1.0, 1.25])
        with pos_col:
            st.markdown("**Open positions (latest snapshot)**")
            if positions.empty:
                empty_state("No open positions for the selected filters.")
            else:
                pos = pd.DataFrame({
                    "Symbol": positions["symbol"].astype(str),
                    "Strategy": positions["strategy"].astype(str),
                    "Qty": positions["qty"].astype(float).map(lambda v: f"{v:,.0f}"),
                    "Avg": positions["avg_price"].astype(float).map(lambda v: f"{v:,.2f}"),
                    "Mark": positions["market_price"].astype(float).map(lambda v: f"{v:,.2f}"),
                    "Mkt value": positions["market_value"].astype(float).map(lambda v: fmt_money(v, currency, signed=True)),
                    "Unrealized": positions["unrealized_pnl"].astype(float).map(lambda v: fmt_money(v, currency, signed=True)),
                })
                table(pos, height=min(360, 38 + 35 * len(pos)))
                st.caption(
                    "Latest position snapshot for each strategy/symbol. Market value is signed (negative = short); "
                    "unrealized PnL is measured against the average entry price."
                )
        with feed_col:
            st.markdown("**Live trade feed (today's fills, newest first)**")
            if fills_today.empty:
                empty_state("No fills today for the selected filters.")
            else:
                feed = split_timestamps(fills_today.head(30).copy(), ("ts_utc",))
                feed_out = pd.DataFrame({
                    "Time (ET)": feed["ts_utc"].map(lambda v: fmt_ts(v, fmt="%H:%M:%S")),
                    "Symbol": feed["symbol"].astype(str),
                    "Strategy": feed["strategy"].astype(str),
                    "Side": feed["side"].astype(str),
                    "Qty": feed["qty"].astype(float).map(lambda v: f"{v:,.0f}"),
                    "Price": feed["price"].astype(float).map(lambda v: f"{v:,.2f}"),
                    "PnL": feed["pnl"].map(lambda v: "—" if pd.isna(v) else fmt_money(v, currency, signed=True)),
                    "Hold": feed["holding_seconds"].map(
                        lambda v: "—" if pd.isna(v) else f"{float(v) / 60.0:.0f}m"
                    ),
                })
                table(feed_out, height=min(420, 38 + 35 * len(feed_out)))
                st.caption(
                    "Every fill for the latest session: BUY rows are entries, SELL rows close a trade and "
                    "show realized PnL after costs. Holding time is shown in minutes."
                )
        refresh_stamp()

    render_live_fragment(body, ui.live_interval, key="today_live")
