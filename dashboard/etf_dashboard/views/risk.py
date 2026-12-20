"""Risk page: exposure vs limits, drawdown, risk-event timeline and kill-switch status."""

from __future__ import annotations

import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ..components import (
    badge_html, empty_state, fmt_duration, fmt_money, fmt_pct, load_section, plotly, prepare_page,
    refresh_stamp, render_header, render_kpis, render_live_fragment, table,
)
from ..killswitch import kill_switch_status, submit_request
from ..queries import (
    get_daily_portfolio, get_drawdown_history, get_kill_switch_events, get_positions,
    get_risk_events, get_risk_limits,
)
from ..theme import fmt_ts, palette, split_timestamps, style_figure

# limit key -> (label, usage attribute)
LIMIT_LABELS = {
    "daily_loss_limit": "Daily loss",
    "weekly_loss_limit": "Weekly loss",
    "max_drawdown_limit": "Drawdown",
    "max_notional_per_symbol": "Largest position notional",
    "max_gross_exposure": "Gross exposure",
    "max_net_exposure": "Net exposure",
}

SEVERITY_COLORS = {"INFO": "#3b82f6", "WARN": "#d29922", "ERROR": "#f85149", "CRITICAL": "#f85149"}


def _usage_status(util: float) -> tuple[str, str, str]:
    """Return (label, badge kind, css color key) for a utilization fraction."""
    if util >= 1.0:
        return "BREACH", "error", "loss"
    if util >= 0.70:
        return "NEAR LIMIT", "warn", "warn"
    return "OK", "ok", "gain"


def _limit_card_html(label: str, current: float, limit: float, description: str,
                     currency: str, p: dict[str, str]) -> str:
    util = (current / limit) if limit > 0 else 0.0
    status, badge_kind, color_key = _usage_status(util)
    width = max(0.0, min(100.0, util * 100.0))
    color = p[color_key]
    return (
        "<div class='etf-card' style='margin-bottom:10px'>"
        "<div style='display:flex;justify-content:space-between;gap:10px;align-items:center;flex-wrap:wrap'>"
        f"<div><div class='etf-card-label'>{html.escape(label)}</div>"
        f"<div class='etf-card-value' style='font-size:1.15rem'>{fmt_money(current, currency)} "
        f"<span class='etf-muted' style='font-size:0.78rem;font-weight:400'>of {fmt_money(limit, currency)} "
        f"({util * 100:.0f}%)</span></div></div>"
        f"<div>{badge_html(status, badge_kind)}</div></div>"
        f"<div style='height:8px;background:{p['grid']};border-radius:999px;margin:8px 0 6px 0;overflow:hidden'>"
        f"<div style='height:8px;width:{width:.1f}%;background:{color};border-radius:999px'></div></div>"
        f"<div class='etf-card-sub'>{html.escape(description)}</div></div>"
    )


def render() -> None:
    cfg, db, meta, ui = prepare_page()
    filters = ui.filters
    render_header(cfg, db, ui, meta, subtitle="Risk-limit utilization, drawdown history, risk events and kill-switch state.")
    currency = cfg.currency

    def body() -> None:
        theme = ui.theme
        p = palette(theme)
        mode = filters.mode
        limits, ok1 = load_section(lambda: get_risk_limits(db, mode))
        daily, ok2 = load_section(lambda: get_daily_portfolio(db, mode))
        positions, ok3 = load_section(lambda: get_positions(db, mode))
        dd_hist, ok4 = load_section(lambda: get_drawdown_history(db, mode, filters.start_date, filters.end_date))
        events, ok5 = load_section(lambda: get_risk_events(db, filters))
        if not (ok1 and ok2 and ok3 and ok4 and ok5):
            return
        assert limits is not None and daily is not None and positions is not None
        assert dd_hist is not None and events is not None
        try:
            ks = kill_switch_status(db, mode)
        except Exception as exc:  # keep the page usable if the optional table is missing
            ks = {"active": False, "latest_event": None, "events": pd.DataFrame(),
                  "requests": pd.DataFrame(), "pending_requests": 0}
            st.warning(f"Kill-switch status unavailable: {exc}")

        limit_map = {str(r.limit_key): r for r in limits.itertuples()} if not limits.empty else {}

        def lim(key: str, default: float = 0.0) -> float:
            row = limit_map.get(key)
            return float(row.limit_value) if row is not None else default

        # ------------------------------------------------------------ usage math
        if not daily.empty:
            latest = daily.iloc[-1]
            latest_date = pd.to_datetime(latest["session_date"]).date()
            today_loss = max(0.0, -float(latest["net_pnl"]))
            week = daily.loc[pd.to_datetime(daily["session_date"]) >= pd.Timestamp(latest_date) - pd.Timedelta(days=6)]
            week_loss = max(0.0, -float(week["net_pnl"].sum()))
            cur_dd = abs(min(0.0, float(latest["drawdown"])))
            fallback_gross = float(latest.get("gross_exposure", 0.0) or 0.0)
            fallback_net = abs(float(latest.get("net_exposure", 0.0) or 0.0))
            today_net = float(latest["net_pnl"])
        else:
            today_loss = week_loss = cur_dd = fallback_gross = fallback_net = today_net = 0.0

        if not positions.empty:
            gross_exp = float(positions["market_value"].abs().sum())
            net_exp = abs(float(positions["market_value"].sum()))
            largest_pos = float(positions["market_value"].abs().max())
        else:
            gross_exp, net_exp, largest_pos = fallback_gross, fallback_net, 0.0

        usages = {
            "daily_loss_limit": (today_loss, lim("daily_loss_limit")),
            "weekly_loss_limit": (week_loss, lim("weekly_loss_limit")),
            "max_drawdown_limit": (cur_dd, lim("max_drawdown_limit")),
            "max_notional_per_symbol": (largest_pos, lim("max_notional_per_symbol")),
            "max_gross_exposure": (gross_exp, lim("max_gross_exposure")),
            "max_net_exposure": (net_exp, lim("max_net_exposure")),
        }
        breached = sum(1 for cur, lm in usages.values() if lm > 0 and cur / lm >= 1.0)
        near = sum(1 for cur, lm in usages.values() if lm > 0 and 0.70 <= cur / lm < 1.0)

        render_kpis([
            {"label": "Kill switch", "value": "ACTIVE" if ks["active"] else "INACTIVE",
             "sub": "Trading halted" if ks["active"] else "No active kill-switch event",
             "tone": "loss" if ks["active"] else "gain"},
            {"label": "Kill-switch requests pending", "value": f"{ks['pending_requests']:,}",
             "sub": "Consumed by the trading system's risk process"},
            {"label": "Limits breached / near limit", "value": f"{breached} / {near}",
             "sub": "BREACH ≥100% · NEAR LIMIT ≥70%", "tone": "loss" if breached else ("warn" if near else "gain")},
            {"label": "Today's net PnL", "value": fmt_money(today_net, currency, signed=True),
             "sub": "Used for the daily loss limit", "tone": "gain" if today_net > 0 else ("loss" if today_net < 0 else None)},
        ])
        st.write("")

        # ----------------------------------------------------- exposure vs limits
        st.markdown("#### Exposure vs risk limits")
        if limits.empty:
            empty_state("No risk limits configured in the database for this mode.")
        else:
            cards_html = []
            for key, (current, limit_val) in usages.items():
                if limit_val <= 0:
                    continue
                row = limit_map.get(key)
                description = str(getattr(row, "description", "") or LIMIT_LABELS.get(key, "")) if row is not None else ""
                label = LIMIT_LABELS.get(key, key)
                cards_html.append(_limit_card_html(label, current, limit_val, description, currency, p))
            st.markdown("".join(cards_html), unsafe_allow_html=True)
            st.caption(
                "Current usage measured against the limits stored in `risk_limits` (seeded from `configs/risk.yaml`). "
                "Green is below 70% of the limit, amber is 70–99%, red is a breach. Loss limits use today's / trailing-week / "
                "current drawdown as positive loss amounts; exposure cards use open positions."
            )

        st.write("")
        col_dd, col_ev = st.columns([1.1, 1.0])
        with col_dd:
            st.markdown("#### Drawdown history")
            if dd_hist.empty:
                empty_state("No drawdown history in the selected date range.")
            else:
                dd = dd_hist.copy()
                dd["dd_pct_of_limit"] = dd["drawdown"].astype(float).abs() / max(1.0, lim("max_drawdown_limit", 10000.0)) * 100.0
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=dd["session_date"], y=dd["drawdown"], mode="lines", name="Drawdown",
                    line=dict(color=p["loss"], width=2.2), fill="tozeroy", fillcolor="rgba(248,81,73,0.15)",
                    customdata=dd["equity"],
                    hovertemplate="%{x|%d %b %Y}<br>Drawdown $%{y:,.2f}<br>Equity $%{customdata:,.2f}<extra></extra>",
                ))
                limit_dd = -lim("max_drawdown_limit")
                if limit_dd < 0:
                    fig.add_hline(y=limit_dd, line_width=1.2, line_dash="dash", line_color=p["warn"],
                                  annotation_text=f"Limit {fmt_money(-limit_dd, currency)}", annotation_position="bottom right")
                fig.update_yaxes(tickprefix="$", tickformat=",.0f")
                fig.update_xaxes(tickformat="%d %b")
                style_figure(fig, theme, height=320, hovermode="x")
                plotly(fig, theme, caption=(
                    "How far equity is below its previous high (negative values). A deeper trough means a longer or "
                    "larger losing streak; the dashed line is the maximum drawdown limit."
                ), key="risk_dd")
        with col_ev:
            st.markdown("#### Risk-event timeline")
            if events.empty:
                empty_state("No risk events in the selected date range.")
            else:
                ev = events.copy()
                sev = ev["severity"].astype(str).str.upper()
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=pd.to_datetime(ev["ts_utc"], utc=True).dt.tz_convert("America/New_York"),
                    y=ev["rule"].astype(str), mode="markers",
                    marker=dict(size=12, color=[SEVERITY_COLORS.get(s, p["accent"]) for s in sev],
                                line=dict(width=1, color=p["bg"])),
                    text=sev + " · " + ev["message"].astype(str),
                    hovertemplate="%{x|%d %b %H:%M} ET<br>%{y}<br>%{text}<extra></extra>",
                ))
                fig.update_xaxes(tickformat="%d %b")
                fig.update_yaxes(automargin=True)
                style_figure(fig, theme, height=320, hovermode="closest")
                plotly(fig, theme, caption=(
                    "Each dot is a risk event: blue = info, amber = warning, red = error/critical. "
                    "Hover for the message and time (New York)."
                ), key="risk_timeline")

        if not events.empty:
            st.markdown("**Recent risk events (newest first)**")
            rows_html = []
            for r in events.sort_values("ts_utc", ascending=False).head(8).itertuples():
                sev_cls = str(r.severity).upper()
                action = f" · action: <b>{html.escape(str(r.action))}</b>" if r.action else ""
                symbol = f" · {html.escape(str(r.symbol))}" if r.symbol else ""
                rows_html.append(
                    f"<div class='etf-alert-row {html.escape(sev_cls)}'>"
                    f"<b>{fmt_ts(r.ts_utc)}</b> · {badge_html(str(r.severity).upper(), 'error' if sev_cls in ('ERROR', 'CRITICAL') else ('warn' if sev_cls == 'WARN' else 'info'))} "
                    f"<b>{html.escape(str(r.rule))}</b>{symbol}{action}"
                    f"<div style='margin-top:3px'>{html.escape(str(r.message))}</div></div>"
                )
            st.markdown("".join(rows_html), unsafe_allow_html=True)
        st.write("")

        # ------------------------------------------------------------ kill switch
        st.markdown("#### Kill switch")
        ks_events = ks.get("events")
        ks_requests = ks.get("requests")
        latest_ev = ks.get("latest_event")
        status_badge = badge_html("ACTIVE — trading halted", "error") if ks["active"] else badge_html("INACTIVE — trading allowed", "ok")
        st.markdown(f"<div class='etf-pill-row'>{status_badge}{badge_html('Pending requests: ' + str(ks['pending_requests']), 'info')}</div>", unsafe_allow_html=True)
        if latest_ev:
            st.caption(
                f"Latest kill-switch event: {fmt_ts(latest_ev.get('ts_utc'))} ET · source {latest_ev.get('source')} · "
                f"{latest_ev.get('reason')}"
            )
        col_ev, col_req = st.columns(2)
        with col_ev:
            if isinstance(ks_events, pd.DataFrame) and not ks_events.empty:
                out = pd.DataFrame({
                    "Time (ET)": ks_events["ts_utc"].map(lambda v: fmt_ts(v)),
                    "Source": ks_events["source"].astype(str),
                    "Reason": ks_events["reason"].astype(str),
                    "Active": ks_events["active"].astype(bool).map(lambda v: "YES" if v else "no"),
                    "Resolved by": ks_events["resolved_by"].fillna("—").astype(str),
                })
                table(out, height=min(240, 38 + 35 * len(out)))
            else:
                empty_state("No kill-switch events recorded.")
        with col_req:
            if isinstance(ks_requests, pd.DataFrame) and not ks_requests.empty:
                req_out = pd.DataFrame({
                    "Time (ET)": ks_requests["ts_utc"].map(lambda v: fmt_ts(v)),
                    "Requested by": ks_requests["requested_by"].astype(str),
                    "Status": ks_requests["status"].astype(str),
                    "Reason": ks_requests["reason"].astype(str),
                })
                table(req_out, height=min(240, 38 + 35 * len(req_out)))
            else:
                empty_state("No kill-switch requests recorded.")

        st.markdown("##### Emergency kill-switch request")
        if not cfg.kill_switch_enabled:
            st.caption(
                "The optional request-only kill switch is disabled (`kill_switch.enabled: false` in "
                "`dashboard/config.yaml`). The dashboard is read-only and cannot stop trading in this configuration."
            )
        else:
            st.warning(
                "This control does NOT place orders or close positions. It only inserts one PENDING row into "
                "`kill_switch_requests`; a separate risk process in the trading system must consume it."
            )
            with st.form("kill_switch_request_form", clear_on_submit=False):
                reason = st.text_area("Reason (required, min 5 characters)", key="ks_reason")
                phrase = st.text_input(
                    f"Type '{cfg.kill_switch_confirm_phrase}' to confirm", key="ks_phrase",
                    type="password",
                )
                submitted = st.form_submit_button("Submit kill-switch request", type="primary")
            if submitted:
                ok, message = submit_request(cfg, phrase, reason, requested_by="dashboard_user")
                if ok:
                    st.success(message)
                    st.rerun()
                else:
                    st.error(message)
        refresh_stamp()

    render_live_fragment(body, ui.live_interval, key="risk_live")
