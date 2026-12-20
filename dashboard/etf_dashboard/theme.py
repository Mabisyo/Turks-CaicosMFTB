"""Visual theme: CSS, Plotly styling and number formatting helpers.

Dark theme is the default; a light toggle is available in the sidebar.  Charts
are styled explicitly so they match the selected dashboard theme regardless of
the Streamlit theme.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd
import plotly.graph_objects as go

PALETTES: dict[str, dict[str, str]] = {
    "dark": {
        "bg": "#0e1117",
        "card": "#161b22",
        "border": "#30363d",
        "text": "#e6edf3",
        "muted": "#8b949e",
        "grid": "#21262d",
        "gain": "#22c55e",
        "loss": "#f85149",
        "neutral": "#58a6ff",
        "warn": "#d29922",
        "accent": "#3b82f6",
        "purple": "#a371f7",
        "teal": "#2dd4bf",
        "sidebar": "#0b0f14",
        "input": "#0d1117",
    },
    "light": {
        "bg": "#f6f8fa",
        "card": "#ffffff",
        "border": "#d0d7de",
        "text": "#1f2328",
        "muted": "#59636e",
        "grid": "#e6e9ed",
        "gain": "#1a7f37",
        "loss": "#cf222e",
        "neutral": "#0969da",
        "warn": "#9a6700",
        "accent": "#0969da",
        "purple": "#8250df",
        "teal": "#0f766e",
        "sidebar": "#eef1f5",
        "input": "#ffffff",
    },
}

STRATEGY_COLORS = ["#3b82f6", "#22c55e", "#a371f7", "#f59e0b", "#2dd4bf", "#f85149", "#ec4899"]


def palette(theme: str) -> dict[str, str]:
    return PALETTES.get(theme, PALETTES["dark"])


def build_css(theme: str) -> str:
    p = palette(theme)
    return f"""
<style>
:root {{
  --etf-bg: {p['bg']};
  --etf-card: {p['card']};
  --etf-border: {p['border']};
  --etf-text: {p['text']};
  --etf-muted: {p['muted']};
  --etf-gain: {p['gain']};
  --etf-loss: {p['loss']};
  --etf-warn: {p['warn']};
  --etf-accent: {p['accent']};
  --etf-sidebar: {p['sidebar']};
  --etf-input: {p['input']};
}}
.stApp, [data-testid="stAppViewContainer"] {{
  background-color: var(--etf-bg);
  color: var(--etf-text);
}}
[data-testid="stSidebar"] {{
  background-color: var(--etf-sidebar);
  border-right: 1px solid var(--etf-border);
}}
[data-testid="stSidebar"] * {{ color: var(--etf-text); }}
[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1400px; }}
h1, h2, h3, h4, p, label, .stMarkdown {{ color: var(--etf-text); }}
.etf-header {{
  display: flex; flex-wrap: wrap; align-items: center; gap: 10px;
  justify-content: space-between; margin-bottom: 4px;
}}
.etf-title {{ font-size: 1.55rem; font-weight: 700; letter-spacing: -0.01em; }}
.etf-subtitle {{ color: var(--etf-muted); font-size: 0.85rem; margin-top: -6px; margin-bottom: 10px; }}
.etf-badge {{
  display: inline-flex; align-items: center; gap: 5px; padding: 2px 10px;
  border-radius: 999px; font-size: 0.74rem; font-weight: 700; letter-spacing: 0.03em;
  border: 1px solid transparent; white-space: nowrap;
}}
.etf-badge-ok {{ background: rgba(34,197,94,0.15); color: var(--etf-gain); border-color: rgba(34,197,94,0.4); }}
.etf-badge-warn {{ background: rgba(210,153,34,0.16); color: var(--etf-warn); border-color: rgba(210,153,34,0.45); }}
.etf-badge-error {{ background: rgba(248,81,73,0.16); color: var(--etf-loss); border-color: rgba(248,81,73,0.45); }}
.etf-badge-info {{ background: rgba(59,130,246,0.16); color: var(--etf-accent); border-color: rgba(59,130,246,0.4); }}
.etf-badge-live {{ background: rgba(248,81,73,0.2); color: var(--etf-loss); border-color: rgba(248,81,73,0.55); }}
.etf-badge-paper {{ background: rgba(210,153,34,0.18); color: var(--etf-warn); border-color: rgba(210,153,34,0.5); }}
.etf-badge-backtest {{ background: rgba(139,148,158,0.18); color: var(--etf-muted); border-color: rgba(139,148,158,0.45); }}
.etf-card {{
  background: var(--etf-card); border: 1px solid var(--etf-border); border-radius: 12px;
  padding: 14px 16px; min-height: 92px; height: 100%;
}}
.etf-card-label {{ font-size: 0.76rem; color: var(--etf-muted); text-transform: uppercase; letter-spacing: 0.04em; }}
.etf-card-value {{ font-size: 1.55rem; font-weight: 700; margin-top: 4px; line-height: 1.15; }}
.etf-card-sub {{ font-size: 0.78rem; color: var(--etf-muted); margin-top: 4px; }}
.etf-gain {{ color: var(--etf-gain); }}
.etf-loss {{ color: var(--etf-loss); }}
.etf-muted {{ color: var(--etf-muted); }}
.etf-caption {{
  font-size: 0.8rem; color: var(--etf-muted); margin-top: -6px; margin-bottom: 16px; line-height: 1.4;
}}
.etf-section-title {{ font-size: 1.05rem; font-weight: 650; margin: 14px 0 4px 0; }}
.etf-pill-row {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }}
.etf-empty {{
  background: var(--etf-card); border: 1px dashed var(--etf-border); border-radius: 12px;
  padding: 26px 18px; text-align: center; color: var(--etf-muted); font-size: 0.9rem;
}}
.etf-login {{
  max-width: 420px; margin: 9vh auto 0 auto; background: var(--etf-card);
  border: 1px solid var(--etf-border); border-radius: 16px; padding: 26px 28px;
}}
.etf-alert-row {{
  background: var(--etf-card); border: 1px solid var(--etf-border);
  border-left: 4px solid var(--etf-accent); border-radius: 8px;
  padding: 10px 12px; margin-bottom: 8px; font-size: 0.85rem;
}}
.etf-alert-row.ERROR, .etf-alert-row.CRITICAL {{ border-left-color: var(--etf-loss); }}
.etf-alert-row.WARN {{ border-left-color: var(--etf-warn); }}
.etf-timestamp {{ font-size: 0.78rem; color: var(--etf-muted); }}
/* Streamlit widgets: keep inputs readable in the active theme */
.stTextInput input, .stNumberInput input, .stDateInput input, .stMultiSelect [data-baseweb="select"] > div {{
  background-color: var(--etf-input) !important; color: var(--etf-text) !important;
  border-color: var(--etf-border) !important;
}}
[data-testid="stDataFrame"] {{ border: 1px solid var(--etf-border); border-radius: 10px; }}
@media (max-width: 760px) {{
  .block-container {{ padding-left: 0.8rem; padding-right: 0.8rem; padding-top: 1.2rem; }}
  .etf-card-value {{ font-size: 1.25rem; }}
  .etf-title {{ font-size: 1.25rem; }}
  .etf-card {{ min-height: 80px; padding: 10px 12px; }}
}}
</style>
"""


def apply_css(theme: str) -> None:
    import streamlit as st

    st.markdown(build_css(theme), unsafe_allow_html=True)


def style_figure(fig: go.Figure, theme: str, *, height: int = 320,
                 show_legend: bool = False, hovermode: str = "x unified") -> go.Figure:
    p = palette(theme)
    fig.update_layout(
        template="plotly_dark" if theme == "dark" else "plotly_white",
        paper_bgcolor=p["card"],
        plot_bgcolor=p["card"],
        font=dict(color=p["text"], size=12, family="Inter, Segoe UI, sans-serif"),
        height=height,
        margin=dict(l=10, r=12, t=28, b=10),
        showlegend=show_legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode=hovermode,
        colorway=STRATEGY_COLORS,
        hoverlabel=dict(bgcolor=p["card"], bordercolor=p["border"], font=dict(color=p["text"])),
    )
    fig.update_xaxes(gridcolor=p["grid"], linecolor=p["border"], zerolinecolor=p["border"], color=p["muted"])
    fig.update_yaxes(gridcolor=p["grid"], linecolor=p["border"], zerolinecolor=p["border"], color=p["muted"])
    return fig


PLOTLY_CONFIG: dict[str, Any] = {
    "displaylogo": False,
    "displayModeBar": False,
    "responsive": True,
}


# ------------------------------------------------------------------- formatting
def fmt_money(value: Any, currency: str = "$", *, signed: bool = False,
              decimals: int = 0) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if pd.isna(number):
        return "—"
    sign = "-" if number < 0 else ("+" if signed and number > 0 else "")
    body = f"{abs(number):,.{decimals}f}"
    return f"{sign}{currency}{body}"


def fmt_pct(value: Any, *, signed: bool = False, decimals: int = 1) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if pd.isna(number):
        return "—"
    sign = "+" if signed and number > 0 else ""
    return f"{sign}{number * 100:.{decimals}f}%"


def fmt_num(value: Any, decimals: int = 2) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if pd.isna(number):
        return "—"
    return f"{number:,.{decimals}f}"


def fmt_duration(seconds: Any) -> str:
    try:
        total = float(seconds)
    except (TypeError, ValueError):
        return "—"
    if pd.isna(total) or total < 0:
        return "—"
    total = int(total)
    if total < 60:
        return f"{total}s"
    if total < 3600:
        return f"{total // 60}m {total % 60}s"
    if total < 86400:
        return f"{total // 3600}h {(total % 3600) // 60}m"
    return f"{total // 86400}d {(total % 86400) // 3600}h"


def fmt_ts(value: Any, tz: str = "America/New_York", fmt: str = "%Y-%m-%d %H:%M:%S") -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "—"
    try:
        ts = pd.to_datetime(value, utc=True)
    except Exception:
        return "—"
    if pd.isna(ts):
        return "—"
    try:
        ts = ts.tz_convert(tz)
    except Exception:
        pass
    return ts.strftime(fmt)


def tone_color(value: Any, theme: str, *, neutral_text: bool = False) -> str:
    p = palette(theme)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return p["muted"]
    if pd.isna(number) or abs(number) < 1e-12:
        return p["muted"] if neutral_text else p["text"]
    return p["gain"] if number > 0 else p["loss"]


def split_timestamps(df: pd.DataFrame, columns: tuple[str, ...] = ("ts_utc",)) -> pd.DataFrame:
    """Local display helper: convert UTC timestamps to New York time strings."""
    out = df.copy()
    for col in columns:
        if col in out.columns:
            out[col] = [fmt_ts(v) for v in out[col]]
    return out


def utc_now() -> datetime:
    from datetime import timezone

    return datetime.now(timezone.utc)
