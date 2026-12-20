"""Thin numpy-facing bridge to the compiled C++ core (``etf_core``).

Every research, backtest and live component imports heavy math, the order book,
risk checks, the OMS and the execution planner from here so the same compiled
code runs everywhere. Build the extension with ``python scripts/build_cpp.py``.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

try:  # pragma: no cover - import error path is exercised manually
    from . import etf_core as _c
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "The compiled C++ core 'etf_core' is not available. Build it with "
        "`python scripts/build_cpp.py` (requires a C++17 compiler and CMake)."
    ) from exc


def _f(x: Iterable[float]) -> list[float]:
    return np.asarray(x, dtype=np.float64).ravel().tolist()


def _arr(x) -> np.ndarray:
    return np.asarray(x, dtype=np.float64)


# --------------------------------------------------------------------- indicators
def sma(x, n: int) -> np.ndarray:
    """Simple moving average (NaN during warm-up)."""
    return _arr(_c.sma(_f(x), int(n)))


def rolling_mean(x, n: int) -> np.ndarray:
    return _arr(_c.rolling_mean(_f(x), int(n)))


def rolling_sum(x, n: int) -> np.ndarray:
    return _arr(_c.rolling_sum(_f(x), int(n)))


def rolling_std(x, n: int, ddof: int = 0) -> np.ndarray:
    return _arr(_c.rolling_std(_f(x), int(n), int(ddof)))


def rolling_max(x, n: int) -> np.ndarray:
    return _arr(_c.rolling_max(_f(x), int(n)))


def rolling_min(x, n: int) -> np.ndarray:
    return _arr(_c.rolling_min(_f(x), int(n)))


def rolling_zscore(x, n: int, ddof: int = 0) -> np.ndarray:
    return _arr(_c.rolling_zscore(_f(x), int(n), int(ddof)))


def ema(x, n: int) -> np.ndarray:
    """Exponential moving average seeded with the first valid observation."""
    return _arr(_c.ema(_f(x), int(n)))


def ewm_mean(x, alpha: float) -> np.ndarray:
    return _arr(_c.ewm_mean(_f(x), float(alpha)))


def rsi(x, n: int = 14) -> np.ndarray:
    """Wilder's RSI."""
    return _arr(_c.rsi(_f(x), int(n)))


def macd(x, fast: int = 12, slow: int = 26, signal: int = 9) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """MACD line, signal line and histogram."""
    m, s, h = _c.macd(_f(x), int(fast), int(slow), int(signal))
    return _arr(m), _arr(s), _arr(h)


def bollinger(x, n: int = 20, k: float = 2.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bollinger mid, upper, lower, %B and bandwidth (population std)."""
    mid, up, lo, pb, bw = _c.bollinger(_f(x), int(n), float(k))
    return _arr(mid), _arr(up), _arr(lo), _arr(pb), _arr(bw)


def rolling_vwap(price, volume, n: int) -> np.ndarray:
    return _arr(_c.rolling_vwap(_f(price), _f(volume), int(n)))


def session_vwap(price, volume, reset_flags) -> np.ndarray:
    return _arr(_c.session_vwap(_f(price), _f(volume), [int(v) for v in reset_flags]))


def log_returns(price) -> np.ndarray:
    return _arr(_c.log_returns(_f(price)))


def realized_vol(log_ret, n: int, periods_per_year: float = 252.0 * 390.0, ddof: int = 1) -> np.ndarray:
    return _arr(_c.realized_vol(_f(log_ret), int(n), float(periods_per_year), int(ddof)))


def volume_ratio(volume, n: int) -> np.ndarray:
    return _arr(_c.volume_ratio(_f(volume), int(n)))


def rolling_corr(x, y, n: int) -> np.ndarray:
    return _arr(_c.rolling_corr(_f(x), _f(y), int(n)))


def rolling_ols_slope(y, x, n: int) -> np.ndarray:
    return _arr(_c.rolling_ols_slope(_f(y), _f(x), int(n)))


def rolling_quantile(x, n: int, q: float) -> np.ndarray:
    return _arr(_c.rolling_quantile(_f(x), int(n), float(q)))


# ------------------------------------------------------------------------- stats
def ols(y, x):
    return _c.ols(_f(y), _f(x))


def adf_test(series, lags: int = 0):
    return _c.adf_test(_f(series), int(lags))


def calibrate_ou(x, dt: float = 1.0):
    return _c.calibrate_ou(_f(x), float(dt))


def cointegration_test(y, x, lags: int = 0):
    return _c.cointegration_test(_f(y), _f(x), int(lags))


def kalman_hedge_ratio(y, x, delta: float = 1e-4, ve: float = 1e-3, initial_beta: float = 1.0) -> dict[str, np.ndarray]:
    r = _c.kalman_hedge_ratio(_f(y), _f(x), float(delta), float(ve), float(initial_beta))
    return {"beta": _arr(r.beta), "intercept": _arr(r.intercept), "spread": _arr(r.spread)}


def hurst_exponent(x, max_lag: int = 20) -> float:
    return float(_c.hurst_exponent(_f(x), int(max_lag)))


def sharpe_ratio(returns, periods_per_year: float) -> float:
    return float(_c.sharpe_ratio(_f(returns), float(periods_per_year)))


def max_drawdown(equity) -> float:
    return float(_c.max_drawdown(_f(equity)))


def sortino_ratio(returns, periods_per_year: float) -> float:
    return float(_c.sortino_ratio(_f(returns), float(periods_per_year)))


# -------------------------------------------------------------------- stochastic
def ou_optimal_thresholds(theta: float, cost_z: float, max_entry: float = 4.0, min_entry: float = 0.25,
                          stop_width: float = 2.0):
    return _c.ou_optimal_thresholds(float(theta), float(cost_z), float(max_entry), float(min_entry), float(stop_width))


def avellaneda_stoikov(s: float, q: float, gamma: float, kappa: float, sigma: float, tau: float):
    return _c.avellaneda_stoikov(float(s), float(q), float(gamma), float(kappa), float(sigma), float(tau))


def hjb_solve(gamma: float, sigma: float, A: float, kappa: float, horizon: float, q_max: int, n_steps: int = 100):
    return _c.hjb_solve(float(gamma), float(sigma), float(A), float(kappa), float(horizon), int(q_max), int(n_steps))


def hjb_quotes(s: float, q: int, remaining_time: float, solution):
    return _c.hjb_quotes(float(s), int(q), float(remaining_time), solution)


def hjb_inventory_target(raw_target: float, current_qty: float, max_qty: float, gamma: float, sigma: float,
                         horizon: float, A: float, kappa: float, q_max: int) -> float:
    return float(
        _c.hjb_inventory_target(float(raw_target), float(current_qty), float(max_qty), float(gamma), float(sigma),
                                float(horizon), float(A), float(kappa), int(q_max))
    )


def cap_to_participation(desired_qty: float, adv: float, max_participation: float) -> float:
    return float(_c.cap_to_participation(float(desired_qty), float(adv), float(max_participation)))


# ----------------------------------------------------- shared C++ classes / types
OrderBook = _c.OrderBook
RiskLimits = _c.RiskLimits
RiskEngine = _c.RiskEngine
AccountView = _c.AccountView
MarketView = _c.MarketView
OrderCheckRequest = _c.OrderCheckRequest
OrderManager = _c.OrderManager
ExecutionEngine = _c.ExecutionEngine
Side = _c.Side
OrderType = _c.OrderType
OrderStatus = _c.OrderStatus
status_to_string = _c.status_to_string

SIDE_BUY = 0
SIDE_SELL = 1
ORDER_MARKET = 0
ORDER_LIMIT = 1

__all__ = [name for name in dir() if not name.startswith("_")]
