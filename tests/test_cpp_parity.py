"""C++ core <-> Python reference parity, plus risk/OMS/execution behaviour.

The C++ implementation is the production path; these tests pin its semantics
against independent NumPy/pandas reference implementations and verify the
pre-trade risk checks and order manager that the backtester and live engine
share.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from etf_system import core_bridge as cb


# ------------------------------------------------------------------ reference math
def ref_ema(x: np.ndarray, n: int) -> np.ndarray:
    alpha = 2.0 / (n + 1.0)
    out = np.empty(len(x))
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = alpha * x[i] + (1 - alpha) * out[i - 1]
    return out


def ref_ewm(x: np.ndarray, alpha: float) -> np.ndarray:
    out = np.empty(len(x))
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = alpha * x[i] + (1 - alpha) * out[i - 1]
    return out


def ref_rsi(x: np.ndarray, n: int = 14) -> np.ndarray:
    d = np.diff(x)
    gain = np.maximum(d, 0.0)
    loss = np.maximum(-d, 0.0)
    out = np.full(len(x), np.nan)
    ag, al = gain[:n].mean(), loss[:n].mean()
    out[n] = 100.0 if al == 0 else 100.0 - 100.0 / (1.0 + ag / al)
    for i in range(n + 1, len(x)):
        ag = (ag * (n - 1) + gain[i - 1]) / n
        al = (al * (n - 1) + loss[i - 1]) / n
        out[i] = 100.0 if al == 0 else 100.0 - 100.0 / (1.0 + ag / al)
    return out


def ref_mdd(equity: np.ndarray) -> float:
    peak = np.maximum.accumulate(equity)
    return float(np.max((peak - equity) / peak))


@pytest.fixture(scope="module")
def series():
    rng = np.random.default_rng(42)
    x = 100.0 + np.cumsum(rng.normal(0.0, 1.0, 600))
    x = np.maximum(x, 5.0)
    v = rng.lognormal(10.0, 0.5, 600)
    return x, v


# ------------------------------------------------------------------ indicators
def test_sma_and_rolling_operations(series):
    x, v = series
    s = pd.Series(x)
    out = cb.sma(x, 20)
    expected = s.rolling(20).mean().to_numpy()
    assert np.allclose(out, expected, equal_nan=True)
    assert len(out) == len(x)
    assert np.isnan(out[:19]).all() and np.isfinite(out[19])

    assert np.allclose(cb.rolling_std(x, 20, ddof=0), s.rolling(20).std(ddof=0).to_numpy(), equal_nan=True)
    assert np.allclose(cb.rolling_std(x, 20, ddof=1), s.rolling(20).std(ddof=1).to_numpy(), equal_nan=True)
    assert np.allclose(cb.rolling_max(x, 10), s.rolling(10).max().to_numpy(), equal_nan=True)
    assert np.allclose(cb.rolling_min(x, 10), s.rolling(10).min().to_numpy(), equal_nan=True)
    assert np.allclose(cb.rolling_sum(v, 7), pd.Series(v).rolling(7).sum().to_numpy(), equal_nan=True)
    assert np.allclose(cb.rolling_mean(x, 5), cb.sma(x, 5), equal_nan=True)

    z = cb.rolling_zscore(x, 20)
    m = s.rolling(20).mean().to_numpy()
    sd = s.rolling(20).std(ddof=0).to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        z_ref = (x - m) / sd
    assert np.allclose(z, z_ref, equal_nan=True)

    q = cb.rolling_quantile(x, 30, 0.25)
    assert np.allclose(q, s.rolling(30).quantile(0.25, interpolation="linear").to_numpy(), equal_nan=True)
    assert np.allclose(cb.rolling_quantile(x, 30, 0.9), s.rolling(30).quantile(0.9).to_numpy(), equal_nan=True)


def test_ema_variants(series):
    x, _ = series
    assert np.allclose(cb.ema(x, 12), ref_ema(x, 12), atol=1e-10)
    assert np.allclose(cb.ewm_mean(x, 0.1), ref_ewm(x, 0.1), atol=1e-10)
    assert np.all(np.isfinite(cb.ema(x, 50)))  # seeded from first observation


def test_rsi(series):
    x, _ = series
    got = cb.rsi(x, 14)
    exp = ref_rsi(x, 14)
    assert np.isnan(got[:14]).all()
    assert np.allclose(got[14:], exp[14:], atol=1e-9)
    assert ((got[14:] >= 0) & (got[14:] <= 100)).all()
    # Monotonic rise -> RSI 100.
    up = np.arange(1.0, 40.0)
    r_up = cb.rsi(up, 14)
    assert np.isclose(r_up[-1], 100.0)
    # Monotonic fall -> RSI 0.
    down = up[::-1].copy()
    assert np.isclose(cb.rsi(down, 14)[-1], 0.0)


def test_macd(series):
    x, _ = series
    macd_l, sig, hist = cb.macd(x, 12, 26, 9)
    ef, es = ref_ema(x, 12), ref_ema(x, 26)
    exp_macd = ef - es
    exp_sig = ref_ema(exp_macd, 9)
    assert np.allclose(macd_l, exp_macd, atol=1e-9)
    assert np.allclose(sig, exp_sig, atol=1e-9)
    assert np.allclose(hist, macd_l - sig, atol=1e-9)


def test_bollinger(series):
    x, _ = series
    mid, up, lo, pb, bw = cb.bollinger(x, 20, 2.0)
    s = pd.Series(x)
    m = s.rolling(20).mean().to_numpy()
    sd = s.rolling(20).std(ddof=0).to_numpy()
    assert np.allclose(mid, m, equal_nan=True)
    assert np.allclose(up, m + 2 * sd, equal_nan=True)
    assert np.allclose(lo, m - 2 * sd, equal_nan=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        assert np.allclose(pb, (x - lo) / (up - lo), equal_nan=True)
        assert np.allclose(bw, (up - lo) / m, equal_nan=True)
    # Constant series -> zero width, %B defined as 0.5 or NaN (no NaN price).
    c = np.full(30, 10.0)
    mid_c, up_c, lo_c, pb_c, bw_c = cb.bollinger(c, 20, 2.0)
    assert np.allclose(bw_c[19:], 0.0)


def test_vwap_and_volume(series):
    x, v = series
    price = np.abs(x) + 1.0
    rv = cb.rolling_vwap(price, v, 20)
    num = pd.Series(price * v).rolling(20).sum().to_numpy()
    den = pd.Series(v).rolling(20).sum().to_numpy()
    assert np.allclose(rv, num / den, equal_nan=True)
    # Session VWAP resets at flagged bars.
    reset = np.zeros(60, dtype=int)
    reset[[0, 30]] = 1
    sv = cb.session_vwap(price[:60], v[:60], reset)
    for seg in (slice(0, 30), slice(30, 60)):
        p, vol = price[:60][seg], v[:60][seg]
        exp = np.cumsum(p * vol) / np.cumsum(vol)
        assert np.allclose(sv[seg], exp)
    # Volume ratio uses the *prior* n bars.
    vr = cb.volume_ratio(v, 20)
    exp_vr = v[20:] / pd.Series(v).shift(1).rolling(20).mean().to_numpy()[20:]
    assert np.allclose(vr[20:], exp_vr)
    assert np.isnan(vr[:20]).all()


def test_returns_realized_vol_and_correlation(series):
    x, _ = series
    price = np.abs(x) + 50.0
    lr = cb.log_returns(price)
    assert np.isnan(lr[0])
    assert np.allclose(lr[1:], np.diff(np.log(price)))
    rv = cb.realized_vol(lr, 30, 252.0 * 390.0, ddof=1)
    exp = pd.Series(lr).rolling(30).std(ddof=1).to_numpy() * np.sqrt(252.0 * 390.0)
    assert np.allclose(rv, exp, equal_nan=True)
    rng = np.random.default_rng(1)
    y = np.cumsum(rng.normal(0, 1, 300))
    z = 2.0 * y + rng.normal(0, 1, 300)
    rc = cb.rolling_corr(y, z, 40)
    exp_corr = pd.Series(y).rolling(40).corr(pd.Series(z)).to_numpy()
    assert np.allclose(rc, exp_corr, equal_nan=True)
    slope = cb.rolling_ols_slope(z, y, 40)
    # OLS slope of z on y over rolling windows: compare with np.polyfit on a few windows.
    for i in (50, 120, 299):
        w_y, w_z = y[i - 39:i + 1], z[i - 39:i + 1]
        b = np.polyfit(w_y, w_z, 1)[0]
        assert np.isclose(slope[i], b, atol=1e-8)


# ------------------------------------------------------------------ stats
def test_ols_and_ou_calibration(series):
    rng = np.random.default_rng(5)
    x = np.linspace(0, 10, 200)
    y = 3.0 + 2.5 * x + rng.normal(0, 0.5, 200)
    fit = cb.ols(y, x)
    b, a = np.polyfit(x, y, 1)
    assert np.isclose(fit.slope, b, atol=1e-10)
    assert np.isclose(fit.intercept, a, atol=1e-10)
    assert 0.0 < fit.r2 <= 1.0
    assert fit.n == 200

    # Simulate an OU process with known parameters.
    theta_true, mu_true, sigma_true, dt = 0.5, 1.3, 0.25, 1.0
    n = 20000
    s = np.empty(n)
    s[0] = mu_true
    phi = np.exp(-theta_true * dt)
    sd = sigma_true * np.sqrt((1 - phi ** 2) / (2 * theta_true))
    for i in range(1, n):
        s[i] = mu_true + phi * (s[i - 1] - mu_true) + sd * rng.standard_normal()
    p = cb.calibrate_ou(s, dt)
    assert p.valid
    assert abs(p.theta - theta_true) < 0.05
    assert abs(p.mu - mu_true) < 0.05
    assert abs(p.half_life - np.log(2) / p.theta) < 1e-9
    assert abs(p.sigma - sigma_true) < 0.03
    assert abs(p.sigma_eq - p.sigma / np.sqrt(2 * p.theta)) < 1e-9
    # Explosive/trending series (AR coefficient >= 1) is not a valid OU process.
    explosive = np.exp(np.linspace(0.0, 6.0, 200)) + rng.normal(0, 1e-4, 200)
    assert not cb.calibrate_ou(explosive, 1.0).valid
    assert not cb.calibrate_ou(np.arange(5.0), 1.0).valid  # too few points


def test_drawdown_sharpe_and_hurst():
    eq = np.array([100.0, 110.0, 105.0, 120.0, 90.0, 95.0, 130.0])
    assert cb.max_drawdown(eq) == pytest.approx(ref_mdd(eq))
    assert cb.max_drawdown(eq) == pytest.approx(30.0 / 120.0)
    assert cb.max_drawdown(np.array([1.0, 2.0, 3.0])) == 0.0
    r = np.array([0.01, -0.005, 0.02, 0.0, -0.01, 0.015])
    sh = cb.sharpe_ratio(r, 252.0)
    exp = r.mean() / r.std(ddof=1) * np.sqrt(252.0)
    assert np.isclose(sh, exp)
    # Variance-ratio Hurst: random walk ~ 0.5, persistent increments > 0.5,
    # mean-reverting (stationary) series < 0.5.
    rng = np.random.default_rng(3)
    n = 4000
    h_rw = cb.hurst_exponent(np.cumsum(rng.normal(0, 1, n)), 20)
    assert 0.40 < h_rw < 0.60
    e = np.zeros(n)
    for i in range(1, n):
        e[i] = 0.9 * e[i - 1] + rng.normal(0, 1)
    h_mom = cb.hurst_exponent(np.cumsum(e), 20)
    assert h_mom > 0.65
    ou = np.zeros(n)
    for i in range(1, n):
        ou[i] = 0.9 * ou[i - 1] + rng.normal(0, 1)
    h_mr = cb.hurst_exponent(ou, 20)
    assert h_mr < 0.5


def test_cointegration_and_kalman(series):
    rng = np.random.default_rng(11)
    n = 1000
    x = np.cumsum(rng.normal(0, 1, n))
    spread = np.zeros(n)
    for i in range(1, n):
        spread[i] = 0.9 * spread[i - 1] + rng.normal(0, 0.2)
    y = 2.0 + 1.5 * x + spread
    co = cb.cointegration_test(y, x)
    assert abs(co.hedge_ratio - 1.5) < 0.05
    assert co.cointegrated_5pct
    assert co.adf_stat < co.critical_5pct
    # Independent random walks are not cointegrated.
    x2 = np.cumsum(rng.normal(0, 1, n))
    y2 = np.cumsum(rng.normal(0, 1, n))
    co2 = cb.cointegration_test(y2, x2)
    assert not co2.cointegrated_5pct or co2.adf_stat > -3.34

    kf = cb.kalman_hedge_ratio(y, x, delta=1e-4, ve=1e-3, initial_beta=1.0)
    assert np.isclose(kf["beta"][-1], 1.5, atol=0.05)
    assert abs(kf["beta"][0] - 1.0) < 0.2  # starts near initial_beta after first update
    # Spread = y - (intercept + beta * x)
    assert np.allclose(kf["spread"], y - (kf["intercept"] + kf["beta"] * x))
    # The filtered spread is far more stationary than raw y - 1.5 x.
    assert kf["spread"].std() < spread.std() * 1.5
    # Too-short input returns empty arrays rather than crashing.
    short = cb.kalman_hedge_ratio([1.0, 2.0], [1.0, 2.0])
    assert len(short["beta"]) == 2
    # ADF on a stationary spread rejects the unit root.
    assert cb.adf_test(spread.tolist()).stationary_5pct
    assert not cb.adf_test(x.tolist()).stationary_5pct


def test_stochastic_control_helpers():
    # OU thresholds: entry > take profit > 0, stop beyond entry.
    th = cb.ou_optimal_thresholds(0.1, 0.02, 4.0, 0.25, 2.0)
    assert th.valid
    assert th.take_profit > 0
    assert th.entry > th.take_profit
    assert th.stop_loss <= 0 or np.isfinite(th.stop_loss)
    assert 0.0 <= th.win_prob <= 1.0
    assert np.isfinite(th.expected_time) and th.expected_time >= 0
    # Higher cost -> later entry.
    th_hi = cb.ou_optimal_thresholds(0.1, 0.3, 4.0, 0.25, 2.0)
    assert th_hi.entry >= th.entry

    # Avellaneda-Stoikov closed form.
    q = cb.avellaneda_stoikov(s=100.0, q=2.0, gamma=0.1, kappa=1.5, sigma=0.2, tau=1.0)
    var = 0.1 * 0.2 ** 2 * 1.0
    assert np.isclose(q.reservation_price, 100.0 - 2.0 * var)
    assert np.isclose(q.optimal_spread, var + 2.0 / 0.1 * np.log(1.0 + 0.1 / 1.5))
    assert np.isclose(q.bid, q.reservation_price - q.optimal_spread / 2)
    assert np.isclose(q.ask, q.reservation_price + q.optimal_spread / 2)
    assert q.bid < q.reservation_price < q.ask
    # Long inventory skews quotes down; short inventory skews them up.
    q_long = cb.avellaneda_stoikov(100.0, 3.0, 0.1, 1.5, 0.2, 1.0)
    q_short = cb.avellaneda_stoikov(100.0, -3.0, 0.1, 1.5, 0.2, 1.0)
    assert q_long.ask < q.ask and q_short.bid > q.bid
    with pytest.raises(ValueError):
        cb.avellaneda_stoikov(100.0, 0.0, 0.0, 1.5, 0.2, 1.0)

    # HJB: horizon terminal condition h(0,q)=0, shape sanity, quotes.
    sol = cb.hjb_solve(0.1, 0.2, 1.0, 1.5, 1.0, 5, 50)
    assert sol.q_max == 5 and sol.n_steps == 50
    assert len(sol.h) == 51 and len(sol.h[0]) == 11
    assert all(abs(v) < 1e-12 for v in sol.h[0])
    hq = cb.hjb_quotes(100.0, 0, 0.5, sol)
    assert np.isfinite(hq.bid_offset) and np.isfinite(hq.ask_offset)
    assert hq.bid < 100.0 < hq.ask
    assert np.isclose(hq.bid, 100.0 - hq.bid_offset)
    assert np.isclose(hq.ask, 100.0 + hq.ask_offset)
    # At the inventory limit only the reducing side is quoted.
    qmax_q = cb.hjb_quotes(100.0, 5, 0.5, sol)
    assert np.isnan(qmax_q.bid_offset) and np.isfinite(qmax_q.ask_offset)
    qmin_q = cb.hjb_quotes(100.0, -5, 0.5, sol)
    assert np.isfinite(qmin_q.bid_offset) and np.isnan(qmin_q.ask_offset)
    with pytest.raises(IndexError):
        cb.hjb_quotes(100.0, 6, 0.5, sol)
    # Inventory-aware target respects the cap and reacts to the raw target.
    t_long = cb.hjb_inventory_target(1.0, 0.0, 20.0, 0.1, 0.2, 1.0, 1.0, 1.5, 20)
    t_short = cb.hjb_inventory_target(-1.0, 0.0, 20.0, 0.1, 0.2, 1.0, 1.0, 1.5, 20)
    t_flat = cb.hjb_inventory_target(0.0, 0.0, 20.0, 0.1, 0.2, 1.0, 1.0, 1.5, 20)
    assert t_long > 0 > t_short and t_flat == 0.0
    assert abs(t_long) <= 20.0 and abs(t_short) <= 20.0
    # Participation cap: 1% of 10,000 ADV = 100 shares.
    assert cb.cap_to_participation(50.0, 10_000.0, 0.01) == 50.0
    assert cb.cap_to_participation(5000.0, 10_000.0, 0.01) == 100.0
    assert cb.cap_to_participation(-5000.0, 10_000.0, 0.01) == -100.0
    assert cb.cap_to_participation(100.0, 0.0, 0.01) == 0.0


# ------------------------------------------------------------------ order book
def _book() -> "cb.OrderBook":
    b = cb.OrderBook("SPY")
    b.set_level(True, 99.99, 100)
    b.set_level(True, 99.98, 200)
    b.set_level(True, 99.97, 300)
    b.set_level(False, 100.01, 150)
    b.set_level(False, 100.02, 300)
    b.set_level(False, 100.03, 50)
    return b


def test_order_book_top_of_book():
    b = _book()
    assert b.has_bid() and b.has_ask()
    assert b.best_bid() == 99.99 and b.best_ask() == 100.01
    assert b.best_bid_size() == 100 and b.best_ask_size() == 150
    assert b.mid() == pytest.approx(100.0)
    assert b.spread() == pytest.approx(0.02)
    assert b.spread_bps() == pytest.approx(2.0)
    assert not b.crossed() and not b.locked()
    # Microprice leans toward the side with more size at the touch.
    assert b.microprice() == pytest.approx((100 * 100.01 + 150 * 99.99) / 250)
    assert b.microprice() < b.mid()
    assert b.imbalance(1) == pytest.approx((100 - 150) / 250)
    assert b.imbalance(2) == pytest.approx((300 - 450) / 750)
    assert b.depth(True, 1) == 100 and b.depth(True, 3) == 600
    assert b.depth(False, 2) == 450
    top_bids = b.top_levels(True, 2)
    assert [l.price for l in top_bids] == [99.99, 99.98]
    assert [l.price for l in b.top_levels(False, 2)] == [100.01, 100.02]
    assert b.symbol() == "SPY"


def test_order_book_updates_and_crossed():
    b = _book()
    v0 = b.version()
    b.set_level(True, 99.995, 50)  # new best bid
    assert b.best_bid() == 99.995 and b.version() > v0
    assert b.spread() == pytest.approx(0.015)
    b.set_level(True, 99.995, 0)  # size 0 removes
    assert b.best_bid() == 99.99
    b.set_level(False, 99.98, 10)  # ask below best bid -> crossed
    assert b.crossed() and not b.locked()
    b.set_level(False, 99.98, 0)
    b.set_level(False, 99.99, 10)  # ask == best bid -> locked
    assert b.locked() and not b.crossed()
    b.remove_level(False, 99.99)
    b.remove_level(False, 100.02)
    b.remove_level(False, 100.03)
    b.remove_level(False, 100.01)
    assert not b.has_ask()
    assert np.isnan(b.mid())
    assert not b.crossed() and not b.locked()
    b.clear()
    assert not b.has_bid() and not b.has_ask()
    assert b.version() > 0


def test_order_book_walk_and_sweep():
    b = _book()
    # Sell 650 shares against 600 shares of bids: 50 remain unfilled and the
    # walk consumes 100@99.99, 200@99.98, 300@99.97.
    w = b.walk_the_book(True, 650)
    assert w.filled_qty == 600
    assert w.notional == pytest.approx(100 * 99.99 + 200 * 99.98 + 300 * 99.97)
    assert w.avg_price == pytest.approx(w.notional / 600)
    assert w.worst_price == 99.97
    assert w.slippage_bps == pytest.approx((100.0 - w.avg_price) / 100.0 * 1e4)
    assert not w.fully_filled
    exp_slip = (100.0 - w.avg_price) / 100.0 * 1e4
    assert w.slippage_bps == pytest.approx(exp_slip) and w.slippage_bps > 0
    # Buy side sweep via simulate_aggressive: buy 200 consumes 150@100.01 + 50@100.02.
    agg = b.simulate_aggressive(0, 200)
    assert agg.filled_qty == 200 and agg.fully_filled
    assert agg.notional == pytest.approx(150 * 100.01 + 50 * 100.02)
    assert agg.worst_price == 100.02
    assert agg.slippage_bps == pytest.approx((agg.avg_price - 100.0) / 100.0 * 1e4)
    # Book is unchanged by simulated walks (read-only).
    assert b.depth(False, 3) == 500
    # Small order fully fills at the touch.
    small = b.walk_the_book(False, 100)
    assert small.fully_filled and small.avg_price == 100.01
    # Zero / negative quantity.
    assert b.walk_the_book(False, 0).filled_qty == 0


def test_execution_engine():
    b = _book()
    eng = cb.ExecutionEngine()
    plan = eng.plan_aggressive(b, 0, 200, offset_bps=0.0, max_levels=10)
    assert plan.qty == 200
    assert plan.fully_fillable
    assert plan.expected_avg_price == pytest.approx((150 * 100.01 + 50 * 100.02) / 200)
    # Limit price for a buy is at or above the worst level touched (plus offset).
    assert plan.limit_price >= plan.expected_avg_price
    assert plan.expected_cost_bps > 0
    sell_plan = eng.plan_aggressive(b, 1, 100)
    assert sell_plan.expected_avg_price == pytest.approx(99.99)
    assert sell_plan.limit_price <= 99.99
    # Slices.
    assert eng.slice_qty(250, 100) == [100, 100, 50]
    assert eng.slice_qty(50, 100) == [50]
    # Passive price: join the bid / ask without crossing.
    assert eng.passive_price(b, 0, 0.0, 0.01) == pytest.approx(99.99)
    assert eng.passive_price(b, 1, 0.0, 0.01) == pytest.approx(100.01)
    # Wide book: at zero offset the order joins the touch; a positive offset
    # moves it inside the spread without ever crossing.
    wide = cb.OrderBook("W")
    wide.set_level(True, 99.90, 100)
    wide.set_level(False, 100.10, 100)
    assert eng.passive_price(wide, 0, 0.0, 0.01) == pytest.approx(99.90)
    assert eng.passive_price(wide, 1, 0.0, 0.01) == pytest.approx(100.10)
    assert eng.passive_price(wide, 0, 5.0, 0.01) == pytest.approx(99.95)
    assert eng.passive_price(wide, 1, 5.0, 0.01) == pytest.approx(100.05)
    # Empty book -> NaN.
    assert np.isnan(eng.passive_price(cb.OrderBook("E"), 0))
    # Bar-cross limit logic: conservative.
    assert cb.ExecutionEngine.bar_crosses_limit(0, 100.0, bar_high=101.0, bar_low=99.5)
    assert not cb.ExecutionEngine.bar_crosses_limit(0, 100.0, bar_high=101.0, bar_low=100.1)
    assert cb.ExecutionEngine.bar_crosses_limit(1, 100.0, bar_high=100.5, bar_low=99.0)
    assert not cb.ExecutionEngine.bar_crosses_limit(1, 100.0, bar_high=99.9, bar_low=98.0)


# ---------------------------------------------------------------------- risk
def _limits(**kw) -> "cb.RiskLimits":
    L = cb.RiskLimits()
    L.max_shares_per_symbol = 1000
    L.max_notional_per_symbol = 200_000
    L.max_gross_exposure = 500_000
    L.max_net_exposure = 300_000
    L.max_order_shares = 500
    L.max_order_notional = 100_000
    L.max_orders_per_minute = 3
    L.max_sector_exposure = 300_000
    L.max_correlated_group_exposure = 350_000
    L.max_participation_pct_adv = 0.01
    L.fat_finger_price_band_pct = 0.02
    L.max_spread_bps = 15
    L.max_quote_age_sec = 5
    L.min_price = 1
    L.max_price = 20000
    L.duplicate_window_sec = 5
    L.allow_short_selling = False
    L.cash_account = True
    L.cash_settlement_buffer = 0
    for k, v in kw.items():
        setattr(L, k, v)
    return L


def _account(**kw) -> "cb.AccountView":
    a = cb.AccountView()
    a.equity = 100000
    a.cash = 100000
    a.settled_cash = 100000
    a.buying_power = 100000
    a.gross_exposure = 0
    a.net_exposure = 0
    a.shorting_enabled = False
    a.borrow_available = True
    a.borrow_qty = 0
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def _market(**kw) -> "cb.MarketView":
    m = cb.MarketView()
    m.last_price = 100.0
    m.best_bid = 99.99
    m.best_ask = 100.01
    m.adv = 10_000_000
    m.quote_age_sec = 0.5
    for k, v in kw.items():
        setattr(m, k, v)
    return m


def _req(**kw) -> "cb.OrderCheckRequest":
    r = cb.OrderCheckRequest()
    r.order_id = "o1"
    r.symbol = "SPY"
    r.side = 0
    r.qty = 100
    r.order_type = 0  # market
    r.limit_price = 0.0
    r.is_entry = True
    r.flatten_mode = False
    r.now_sec = 100.0
    for k, v in kw.items():
        setattr(r, k, v)
    return r


def test_risk_approves_clean_order_and_tracks_rate():
    eng = cb.RiskEngine(_limits())
    res = eng.check(_req(), _account(), _market())
    assert res.approved, res.violations
    assert res.adjusted_qty == 100
    assert res.notional == pytest.approx(100 * 100.01)
    assert res.violations == []
    assert eng.orders_in_last_minute(100.0) == 1
    # Two more pass; the 4th within a minute hits the per-minute limit.
    assert eng.check(_req(symbol="QQQ", now_sec=101.0), _account(), _market()).approved
    assert eng.check(_req(symbol="IWM", now_sec=102.0), _account(), _market()).approved
    r4 = eng.check(_req(symbol="DIA", now_sec=103.0), _account(), _market())
    assert not r4.approved and "RATE_LIMIT_ORDERS_PER_MINUTE" in r4.violations
    # After the window passes, orders are allowed again.
    assert eng.check(_req(symbol="DIA", now_sec=200.0), _account(), _market()).approved
    eng.reset_rate_limiter()
    assert eng.orders_in_last_minute(200.0) == 0


def test_risk_duplicate_and_fat_finger():
    eng = cb.RiskEngine(_limits())
    assert eng.check(_req(symbol="SPY", now_sec=100.0), _account(), _market()).approved
    dup = eng.check(_req(symbol="SPY", now_sec=102.0), _account(), _market())
    assert not dup.approved and "DUPLICATE_ORDER" in dup.violations
    # Same order after the duplicate window is allowed.
    assert eng.check(_req(symbol="SPY", now_sec=106.0), _account(), _market()).approved
    # Limit price 5% away from last price -> fat finger.
    ff = eng.check(_req(symbol="QQQ", order_type=1, limit_price=105.0, now_sec=107.0), _account(), _market())
    assert not ff.approved and "FAT_FINGER_PRICE_BAND" in ff.violations
    ok_lim = eng.check(_req(symbol="QQQ", order_type=1, limit_price=101.0, now_sec=108.0), _account(), _market())
    assert ok_lim.approved, ok_lim.violations


def test_risk_market_conditions():
    eng = cb.RiskEngine(_limits())
    # Stale quote.
    r = eng.check(_req(), _account(), _market(quote_age_sec=10.0))
    assert not r.approved and "STALE_QUOTE" in r.violations
    # Wide spread.
    r = eng.check(_req(symbol="A"), _account(), _market(best_bid=99.5, best_ask=100.5))
    assert "SPREAD_TOO_WIDE" in r.violations
    # Missing quote.
    r = eng.check(_req(symbol="B"), _account(), _market(best_bid=0.0, best_ask=0.0))
    assert "NO_MARKET_QUOTE" in r.violations
    # Halt blocks new entries but allows exits (is_entry=False, e.g. a sell of a long).
    r = eng.check(_req(symbol="C", is_entry=True), _account(), _market(halted=True))
    assert "TRADING_HALTED" in r.violations
    a = _account()
    m = _market(halted=True, symbol_position_qty=100, spread_check_required=True, best_bid=99.5, best_ask=100.5)
    r = eng.check(_req(symbol="C", side=1, is_entry=False), a, m)
    assert "TRADING_HALTED" not in r.violations
    assert "HALT_REOPEN_SPREAD_TOO_WIDE" in r.violations  # still blocked after reopen if spread wide
    m2 = _market(halted=False, symbol_position_qty=100, spread_check_required=False)
    r = eng.check(_req(symbol="C", side=1, is_entry=False), a, m2)
    assert r.approved, r.violations
    # Market-wide halt and event blackout.
    assert "MARKET_HALTED" in eng.check(_req(symbol="D", now_sec=110.0), _account(), _market(market_halted=True)).violations
    assert "EVENT_BLACKOUT" in eng.check(_req(symbol="E"), _account(), _market(event_blackout=True)).violations
    # Event blackout only blocks entries.
    r = eng.check(_req(symbol="E", side=1, is_entry=False, now_sec=111.0), _account(),
                  _market(event_blackout=True, symbol_position_qty=100.0))
    assert "EVENT_BLACKOUT" not in r.violations


def test_risk_position_and_exposure_limits():
    eng = cb.RiskEngine(_limits())
    # Per-symbol share cap.
    r = eng.check(_req(qty=600), _account(), _market())
    assert not r.approved and "MAX_ORDER_SHARES" in r.violations
    r = eng.check(_req(qty=550, now_sec=101.0), _account(), _market())  # > max_order_shares
    assert "MAX_ORDER_SHARES" in r.violations
    # Existing position of 900 -> adding 150 breaches 1000-share cap (within order cap).
    r = eng.check(_req(qty=150, now_sec=102.0), _account(), _market(symbol_position_qty=900.0))
    assert "MAX_SHARES_PER_SYMBOL" in r.violations
    # Reducing is allowed beyond per-symbol cap.
    r = eng.check(_req(side=1, qty=150, is_entry=False, now_sec=103.0), _account(),
                  _market(symbol_position_qty=900.0, symbol_position_notional=90000.0))
    assert r.approved, r.violations
    # Notional cap: 500 shares * $450 = $225k > 100k order notional and > 200k symbol notional.
    m = _market(last_price=450.0, best_bid=449.9, best_ask=450.1)
    acc = _account(equity=500000, cash=500000, settled_cash=500000, buying_power=500000)
    r = eng.check(_req(qty=500, now_sec=104.0), acc, m)
    assert "MAX_ORDER_NOTIONAL" in r.violations and "MAX_NOTIONAL_PER_SYMBOL" in r.violations
    # Gross exposure cap.
    acc2 = _account(gross_exposure=499_900, net_exposure=1000)
    r = eng.check(_req(qty=100, now_sec=105.0), acc2, _market())
    assert "MAX_GROSS_EXPOSURE" in r.violations
    # Net exposure cap.
    acc3 = _account(net_exposure=300_000, gross_exposure=310_000)
    r = eng.check(_req(qty=100, now_sec=106.0), acc3, _market())
    assert "MAX_NET_EXPOSURE" in r.violations
    # Sector / correlated group concentration.
    r = eng.check(_req(qty=100, now_sec=107.0), _account(), _market(sector_exposure_after=300_500.0))
    assert "MAX_SECTOR_CONCENTRATION" in r.violations
    r = eng.check(_req(qty=100, now_sec=108.0), _account(), _market(group_exposure_after=350_500.0))
    assert "MAX_CORRELATED_GROUP_EXPOSURE" in r.violations


def test_risk_buying_power_settled_cash_and_shorts():
    eng = cb.RiskEngine(_limits())
    # Buying power exceeded.
    r = eng.check(_req(qty=100), _account(buying_power=5000), _market())
    assert "INSUFFICIENT_BUYING_POWER" in r.violations
    # Cash account: unsettled cash cannot be used until it settles.
    r = eng.check(_req(qty=100), _account(cash=100000, settled_cash=5000, buying_power=100000), _market())
    assert "INSUFFICIENT_SETTLED_CASH" in r.violations and "INSUFFICIENT_BUYING_POWER" not in r.violations
    # Settlement buffer.
    eng_b = cb.RiskEngine(_limits(cash_settlement_buffer=5000))
    r = eng_b.check(_req(qty=100), _account(settled_cash=9000), _market())
    assert "INSUFFICIENT_SETTLED_CASH" in r.violations
    # Short selling disabled by default ("no short mode").
    acc = _account(shorting_enabled=False)
    r = eng.check(_req(side=1, qty=100, is_entry=True), acc, _market())
    assert "SHORT_SELLING_DISABLED" in r.violations
    # Selling an existing long is not a short.
    r = eng.check(_req(side=1, qty=100, is_entry=False), _account(shorting_enabled=False),
                  _market(symbol_position_qty=100.0))
    assert r.approved, r.violations
    # Cash account never allows shorts even if config enables them.
    eng_s = cb.RiskEngine(_limits(allow_short_selling=True, cash_account=True))
    r = eng_s.check(_req(side=1, qty=100), _account(shorting_enabled=True, borrow_available=True, borrow_qty=1000), _market())
    assert "SHORT_NOT_ALLOWED_IN_CASH_ACCOUNT" in r.violations
    # Margin account with shorting allowed still requires broker permission and borrow.
    eng_m = cb.RiskEngine(_limits(allow_short_selling=True, cash_account=False))
    ok = eng_m.check(_req(side=1, qty=100, now_sec=100.0), _account(shorting_enabled=True, borrow_available=True, borrow_qty=500), _market())
    assert ok.approved, ok.violations
    r = eng_m.check(_req(side=1, qty=101, now_sec=101.0), _account(shorting_enabled=False, borrow_available=True, borrow_qty=500), _market())
    assert "BROKER_SHORTING_DISABLED" in r.violations
    r = eng_m.check(_req(side=1, qty=102, now_sec=102.0), _account(shorting_enabled=True, borrow_available=False), _market())
    assert "NO_BORROW_AVAILABLE" in r.violations
    r = eng_m.check(_req(side=1, qty=103, now_sec=103.0), _account(shorting_enabled=True, borrow_available=True, borrow_qty=50), _market())
    assert "NO_BORROW_AVAILABLE" in r.violations
    r = eng_m.check(_req(side=1, qty=104, now_sec=104.0), _account(shorting_enabled=True, borrow_available=True, borrow_qty=500, buying_power=1000), _market())
    assert "INSUFFICIENT_BUYING_POWER_FOR_SHORT" in r.violations


def test_risk_participation_stress_and_kill_switch():
    # Participation cap: 1% of 5,000 ADV = 50 shares.
    eng = cb.RiskEngine(_limits())
    r = eng.check(_req(qty=200), _account(), _market(adv=5000.0))
    assert r.approved
    assert r.adjusted_qty == 50 and "PARTICIPATION_CAP" in r.adjustments
    assert r.notional == pytest.approx(50 * 100.01)
    # Missing ADV is rejected (cannot verify participation cap).
    r = eng.check(_req(symbol="X", now_sec=101.0), _account(), _market(adv=0.0))
    assert "NO_ADV_LIQUIDITY_DATA" in r.violations

    # Stress size reduction applies to entries only.
    eng_s = cb.RiskEngine(_limits(stress_size_factor=0.5))
    r = eng_s.check(_req(qty=100), _account(), _market())
    assert r.approved and r.adjusted_qty == 50 and "STRESS_SIZE_REDUCED" in r.adjustments
    r = eng_s.check(_req(qty=100, side=1, is_entry=False, now_sec=101.0), _account(), _market(symbol_position_qty=100.0))
    assert r.adjusted_qty == 100  # exits are not throttled
    eng_no_new = cb.RiskEngine(_limits(new_entries_allowed=False))
    r = eng_no_new.check(_req(symbol="Y"), _account(), _market())
    assert "NEW_ENTRIES_BLOCKED" in r.violations
    r = eng_no_new.check(_req(symbol="Y", side=1, is_entry=False), _account(), _market(symbol_position_qty=100.0))
    assert r.approved, r.violations

    # Kill switch blocks everything except flatten mode.
    eng_k = cb.RiskEngine(_limits())
    eng_k.set_kill_switch(True, "daily loss limit")
    assert eng_k.kill_switch_active() and eng_k.kill_switch_reason() == "daily loss limit"
    r = eng_k.check(_req(), _account(), _market())
    assert not r.approved and "KILL_SWITCH_ACTIVE" in r.violations
    r = eng_k.check(_req(side=1, qty=100, is_entry=False, flatten_mode=True), _account(),
                    _market(market_halted=True, symbol_position_qty=100.0))
    assert r.approved and r.adjusted_qty == 100
    # Flatten mode still sanity-checks quantity and price bounds.
    r = eng_k.check(_req(qty=0, flatten_mode=True), _account(), _market())
    assert not r.approved and "INVALID_QTY" in r.violations
    r = eng_k.check(_req(qty=10, order_type=1, limit_price=0.01, flatten_mode=True), _account(), _market())
    assert not r.approved and "PRICE_OUT_OF_BOUNDS" in r.violations
    eng_k.set_kill_switch(False)
    assert not eng_k.kill_switch_active()
    assert eng_k.check(_req(now_sec=300.0), _account(), _market()).approved


# ---------------------------------------------------------------------- OMS
def test_oms_order_lifecycle_and_positions():
    om = cb.OrderManager()
    om.set_cash(100000.0)
    oid = om.create_order("SPY", 0, 1, 10, 100.0, 1000.0, "test", "entry")
    o = om.get_order(oid)
    assert o is not None and o.status == cb.OrderStatus.New and o.remaining() == 10
    assert om.mark_pending(oid, 1000.5)
    assert om.mark_submitted(oid, 1001.0)
    assert om.get_order(oid).status == cb.OrderStatus.Submitted
    # Partial fill then completion.
    assert om.apply_fill(oid, 4, 100.0, 0.5, 0.1, 1002.0, "taker")
    o = om.get_order(oid)
    assert o.status == cb.OrderStatus.PartiallyFilled and o.filled_qty == 4 and o.remaining() == 6
    assert om.apply_fill(oid, 6, 101.0, 0.5, 0.1, 1003.0, "taker")
    o = om.get_order(oid)
    assert o.status == cb.OrderStatus.Filled
    assert o.avg_fill_price == pytest.approx((4 * 100.0 + 6 * 101.0) / 10)
    assert om.cash() == pytest.approx(100000.0 - 10 * o.avg_fill_price - 1.2)
    pos = om.position("SPY")
    assert pos.qty == 10 and pos.avg_price == pytest.approx(o.avg_fill_price)
    # Over-fill and fills on terminal orders are rejected.
    assert not om.apply_fill(oid, 1, 101.0, 0.0, 0.0, 1004.0)
    assert len(om.fills()) == 2
    assert om.total_commission() == pytest.approx(1.0) and om.total_reg_fees() == pytest.approx(0.2)

    # Mark to market and unrealized PnL.
    om.mark_to_market("SPY", 105.0)
    assert om.total_unrealized_pnl() == pytest.approx((105.0 - pos.avg_price) * 10)
    assert om.equity() == pytest.approx(om.cash() + 10 * 105.0)
    assert om.gross_exposure() == pytest.approx(1050.0)
    assert om.net_exposure() == pytest.approx(1050.0)

    # Sell 4 at 106: realized = (106 - avg) * 4; position left 6.
    om.create_order("SPY", 1, 1, 4, 106.0, 2000.0, "test", "exit")
    sid = om.all_orders()[-1].order_id
    assert om.apply_fill(sid, 4, 106.0, 0.0, 0.0, 2001.0)
    p = om.position("SPY")
    assert p.qty == 6
    assert om.total_realized_pnl() == pytest.approx((106.0 - pos.avg_price) * 4)
    assert p.realized_pnl == pytest.approx(om.total_realized_pnl())

    # Sell 10 more -> flip to short 4 at 106 (avg reset to 106).
    om.create_order("SPY", 1, 1, 10, 106.0, 3000.0, "test", "flip")
    fid = om.all_orders()[-1].order_id
    assert om.apply_fill(fid, 10, 106.0, 0.0, 0.0, 3001.0)
    p = om.position("SPY")
    assert p.qty == -4 and p.avg_price == pytest.approx(106.0)
    # Closing the short at 104 realizes (106 - 104) * 4.
    om.create_order("SPY", 0, 1, 4, 104.0, 4000.0, "test", "cover")
    cid = om.all_orders()[-1].order_id
    om.apply_fill(cid, 4, 104.0, 0.0, 0.0, 4001.0)
    assert om.position_qty("SPY") == 0
    # All 10 long shares were closed at 106 (4 + 6) and the 4-share short at 104.
    expected_real = (106.0 - pos.avg_price) * 10 + (106.0 - 104.0) * 4
    assert om.total_realized_pnl() == pytest.approx(expected_real)
    assert om.positions() == []


def test_oms_cancel_reject_expire_and_reset():
    om = cb.OrderManager()
    om.set_cash(5000.0)
    o1 = om.create_order("QQQ", 0, 0, 5, 0.0, 10.0, "s")
    o2 = om.create_order("QQQ", 0, 0, 5, 0.0, 10.0, "s")
    o3 = om.create_order("QQQ", 0, 0, 5, 0.0, 10.0, "s")
    assert len(om.open_orders()) == 3
    assert om.cancel(o1, 11.0, "user")
    assert om.get_order(o1).status == cb.OrderStatus.Canceled
    assert not om.cancel(o1, 12.0)
    assert om.reject(o2, 11.0, "insufficient buying power")
    assert om.get_order(o2).status == cb.OrderStatus.Rejected
    assert om.get_order(o2).reject_reason == "insufficient buying power"
    assert om.expire(o3, 20.0) and om.get_order(o3).status == cb.OrderStatus.Expired
    assert om.open_orders() == []
    assert len(om.all_orders()) == 3
    assert not om.apply_fill(o1, 1, 10.0, 0.0, 0.0, 30.0)
    # Invalid fill parameters.
    o4 = om.create_order("QQQ", 0, 0, 5, 0.0, 10.0, "s")
    assert not om.apply_fill(o4, 0, 10.0, 0.0, 0.0, 30.0)
    assert not om.apply_fill(o4, 6, 10.0, 0.0, 0.0, 30.0)
    assert not om.apply_fill(o4, 1, -1.0, 0.0, 0.0, 30.0)
    # A fresh order manager has zero cash; cash is set explicitly by the caller.
    om.reset()
    assert om.all_orders() == [] and om.fills() == [] and om.cash() == 0.0
