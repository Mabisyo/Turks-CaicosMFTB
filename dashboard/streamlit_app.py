"""Streamlit entrypoint for the read-only ETF trading monitoring dashboard.

Run from the ``dashboard/`` directory::

    streamlit run streamlit_app.py

The sidebar navigation is built with ``st.navigation`` so login can be enforced
before any page script runs.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # type: ignore[reportMissingImports]

st.set_page_config(
    page_title="ETF Trading Monitor",
    page_icon=":material/monitoring:",
    layout="wide",
    initial_sidebar_state="expanded",
)

from etf_dashboard import cache  # noqa: E402
from etf_dashboard.auth import require_login  # noqa: E402
from etf_dashboard.config import load_config  # noqa: E402

cfg = load_config()
cache.configure(cfg.cache_ttl_seconds)
require_login(cfg)

PAGES = [
    st.Page("pages/overview.py", title="Overview", icon=":material/dashboard:", default=True),
    st.Page("pages/today.py", title="Today", icon=":material/schedule:"),
    st.Page("pages/strategies.py", title="Strategies", icon=":material/insights:"),
    st.Page("pages/trades.py", title="Trades", icon=":material/receipt_long:"),
    st.Page("pages/risk.py", title="Risk", icon=":material/shield:"),
    st.Page("pages/health.py", title="Alerts & Health", icon=":material/monitor_heart:"),
    st.Page("pages/live_vs_backtest.py", title="Live vs Backtest", icon=":material/compare_arrows:"),
]

navigation = st.navigation(PAGES, position="sidebar")
navigation.run()
