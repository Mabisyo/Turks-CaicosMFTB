"""Backtesting: C++-backed simulated broker, event-driven engine, metrics."""

from .broker import FillOutcome, MarketSnapshot, SimBroker, build_risk_limits
from .engine import BacktestEngine, BacktestResult, DataBundle, load_backtest_inputs, make_cost_model, resolve_symbols, run_backtest
from .metrics import build_round_trips, compute_metrics, json_safe

__all__ = [
    "FillOutcome", "MarketSnapshot", "SimBroker", "build_risk_limits",
    "BacktestEngine", "BacktestResult", "DataBundle", "load_backtest_inputs", "make_cost_model",
    "resolve_symbols", "run_backtest", "build_round_trips", "compute_metrics", "json_safe",
]
