// Minimal dependency-free C++ unit tests for the etf_core library.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "etf/execution.hpp"
#include "etf/indicators.hpp"
#include "etf/oms.hpp"
#include "etf/order_book.hpp"
#include "etf/risk.hpp"
#include "etf/stats.hpp"
#include "etf/stochastic.hpp"

using namespace etf;

static int g_failures = 0;

#define CHECK(cond)                                                                  \
  do {                                                                               \
    if (!(cond)) {                                                                   \
      std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << "  " << #cond << "\n";  \
      ++g_failures;                                                                  \
    }                                                                                \
  } while (0)

#define CHECK_NEAR(a, b, tol) CHECK(std::fabs((a) - (b)) <= (tol))

static std::vector<double> ramp(int n, double start, double step) {
  std::vector<double> v(n);
  for (int i = 0; i < n; ++i) v[i] = start + step * i;
  return v;
}

static void test_indicators() {
  auto x = ramp(30, 1.0, 1.0);  // 1..30
  auto s5 = sma(x, 5);
  CHECK(std::isnan(s5[3]));
  CHECK_NEAR(s5[4], 3.0, 1e-12);
  CHECK_NEAR(s5[29], 28.0, 1e-12);
  auto sd = rolling_std(x, 5, 0);
  CHECK_NEAR(sd[4], std::sqrt(2.0), 1e-9);
  auto sd1 = rolling_std(x, 5, 1);
  CHECK_NEAR(sd1[4], std::sqrt(2.5), 1e-9);
  auto z = rolling_zscore(x, 5, 0);
  CHECK_NEAR(z[4], (5.0 - 3.0) / std::sqrt(2.0), 1e-9);

  auto e = ema(x, 3);
  CHECK_NEAR(e[0], 1.0, 1e-12);
  CHECK_NEAR(e[1], 0.5 * 2.0 + 0.5 * 1.0, 1e-12);

  // Constant rising series -> RSI 100 after warm-up.
  auto r = rsi(x, 14);
  CHECK(std::isnan(r[13]));
  CHECK_NEAR(r[14], 100.0, 1e-9);
  auto flat = std::vector<double>(30, 5.0);
  auto rf = rsi(flat, 14);
  CHECK_NEAR(rf[14], 50.0, 1e-9);

  auto m = macd(x, 12, 26, 9);
  CHECK(m.macd.size() == x.size());
  CHECK(m.macd[0] == 0.0);
  CHECK(m.macd[29] > 0.0);

  auto bb = bollinger(x, 20, 2.0);
  CHECK_NEAR(bb.mid[19], 10.5, 1e-12);
  CHECK_NEAR(bb.upper[19] - bb.mid[19], 2.0 * rolling_std(x, 20, 0)[19], 1e-12);

  std::vector<double> price = {10, 11, 12, 13, 14};
  std::vector<double> vol = {100, 100, 200, 200, 100};
  auto vwap = rolling_vwap(price, vol, 2);
  CHECK(std::isnan(vwap[0]));
  CHECK_NEAR(vwap[1], 10.5, 1e-12);
  CHECK_NEAR(vwap[2], (11.0 * 100 + 12.0 * 200) / 300.0, 1e-12);
  std::vector<int> reset = {1, 0, 1, 0, 0};
  auto sv = session_vwap(price, vol, reset);
  CHECK_NEAR(sv[1], (10.0 * 100 + 11.0 * 100) / 200.0, 1e-12);
  CHECK_NEAR(sv[2], 12.0, 1e-12);
  CHECK_NEAR(sv[4], (12.0 * 200 + 13.0 * 200 + 14.0 * 100) / 500.0, 1e-12);

  auto vr = volume_ratio({100, 100, 100, 300}, 3);
  CHECK(std::isnan(vr[0]) && std::isnan(vr[2]));
  CHECK_NEAR(vr[3], 3.0, 1e-12);

  auto q = rolling_quantile({1, 2, 3, 4, 5}, 5, 0.5);
  CHECK_NEAR(q[4], 3.0, 1e-12);
}

static void test_stats() {
  std::vector<double> x(200), y(200);
  for (int i = 0; i < 200; ++i) {
    x[i] = std::sin(0.1 * i);
    y[i] = 2.0 + 3.0 * x[i] + 0.01 * std::cos(0.7 * i);
  }
  auto fit = ols(y, x);
  CHECK_NEAR(fit.slope, 3.0, 0.05);
  CHECK_NEAR(fit.intercept, 2.0, 0.05);
  CHECK(fit.r2 > 0.99);

  // AR(1) with b=0.9, stationary variance 1 -> theta = -ln(0.9), sigma = sqrt(2 theta).
  std::vector<double> ar(20000);
  double v = 0.0;
  unsigned long long seed = 12345;
  auto next_uniform = [&seed]() {
    seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    return (static_cast<double>((seed >> 11) & 0xFFFFFFFFULL) + 0.5) / 4294967296.0;
  };
  for (auto& out : ar) {
    // Box-Muller standard normal.
    const double u1 = next_uniform(), u2 = next_uniform();
    const double z = std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
    v = 0.9 * v + std::sqrt(2.0 * (-std::log(0.9))) * z;
    out = v;
  }
  auto p = calibrate_ou(ar, 1.0);
  CHECK(p.valid);
  CHECK_NEAR(p.theta, -std::log(0.9), 0.06);
  CHECK_NEAR(p.half_life, std::log(2.0) / (-std::log(0.9)), 0.7);
  CHECK(p.sigma_eq > 0.7 && p.sigma_eq < 1.3);

  // Cointegrated pair: y = 2x + stationary noise.
  std::vector<double> px(600), py(600);
  double rw = 100.0, noise = 0.0;
  for (int i = 0; i < 600; ++i) {
    seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    const double u = (static_cast<double>((seed >> 11) & 0xFFFFFFFFULL) + 0.5) / 4294967296.0;
    rw += (u - 0.5) * 0.5;
    noise = 0.6 * noise + (u - 0.5);
    px[i] = rw;
    py[i] = 2.0 * rw + 2.0 + noise;
  }
  auto co = cointegration_test(py, px);
  CHECK_NEAR(co.hedge_ratio, 2.0, 0.2);
  CHECK(co.adf_stat < -3.34);

  // Kalman hedge ratio converges near 3.
  auto kf = kalman_hedge_ratio(y, x, 1e-4, 1e-3, 1.0);
  CHECK_NEAR(kf.beta.back(), 3.0, 0.1);

  std::vector<double> eq = {100, 110, 105, 120, 90, 130};
  CHECK_NEAR(max_drawdown(eq), 0.25, 1e-12);
  auto sh = sharpe_ratio({0.01, 0.02, -0.005, 0.015, 0.003}, 252.0);
  CHECK(sh > 0.0);
  CHECK(std::isnan(sharpe_ratio({0.01}, 252.0)));
}

static void test_stochastic() {
  // Probability of hitting upper before lower for standard Brownian-like OU
  // should increase with start and be 0.5 when start is the scale midpoint 0.
  const double theta = 0.1;
  const double p0 = ou_prob_hit_upper(0.0, -2.0, 2.0);
  CHECK_NEAR(p0, 0.5, 1e-12);
  CHECK(ou_prob_hit_upper(1.0, -2.0, 2.0) > p0);
  const double t = ou_expected_exit_time(0.0, -2.0, 2.0, theta);
  CHECK(t > 0.0 && std::isfinite(t));
  // Higher theta exits faster.
  CHECK(ou_expected_exit_time(0.0, -2.0, 2.0, 2 * theta) < t);

  auto th0 = ou_optimal_thresholds(theta, 0.0);
  CHECK(th0.valid);
  CHECK(th0.entry >= 0.25);
  CHECK(th0.expected_payoff > 0.0);
  CHECK(th0.expected_time > 0.0);
  auto th1 = ou_optimal_thresholds(theta, 0.2);
  // With positive costs, either the entry threshold widens or no trade is
  // profitable at all; the expected payoff can never increase with costs.
  CHECK(th1.expected_rate <= th0.expected_rate + 1e-12);
  CHECK(th1.expected_payoff > 0.0);
  auto th_huge = ou_optimal_thresholds(theta, 50.0);
  CHECK(!th_huge.valid);

  auto q = avellaneda_stoikov(100.0, 0.0, 0.1, 1.5, 0.2, 1.0);
  CHECK_NEAR(q.reservation_price, 100.0, 1e-12);
  const double expected_spread = 0.1 * 0.04 * 1.0 + (2.0 / 0.1) * std::log(1.0 + 0.1 / 1.5);
  CHECK_NEAR(q.optimal_spread, expected_spread, 1e-12);
  auto qlong = avellaneda_stoikov(100.0, 5.0, 0.1, 1.5, 0.2, 1.0);
  CHECK(qlong.reservation_price < q.reservation_price);
  CHECK(qlong.bid < q.bid && qlong.ask < q.ask);
  // At tau = 0 the inventory term vanishes and the spread is purely the
  // order-arrival component (2/gamma) * ln(1 + gamma/kappa).
  auto q0 = avellaneda_stoikov(100.0, 3.0, 0.1, 1.5, 0.2, 0.0);
  CHECK_NEAR(q0.optimal_spread, (2.0 / 0.1) * std::log(1.0 + 0.1 / 1.5), 1e-12);
  CHECK_NEAR(q0.reservation_price, 100.0, 1e-12);

  // HJB without market orders reduces to -0.5*gamma*sigma^2*q^2*tau.
  auto sol0 = hjb_solve(0.1, 0.2, 0.0, 1.5, 1.0, 5, 20);
  CHECK(static_cast<int>(sol0.h.size()) == 21);
  const double expected = -0.5 * 0.1 * 0.04 * 9.0 * 1.0;
  CHECK_NEAR(sol0.h.back()[3 + 5], expected, 1e-9);

  // With arrivals, the value function increases and quotes are symmetric at q=0.
  auto sol = hjb_solve(0.1, 0.2, 5.0, 1.5, 1.0, 10, 50);
  CHECK(sol.h.back()[0 + 10] > 0.0);
  CHECK(sol.h.back()[3 + 10] < sol.h.back()[0 + 10]);
  auto qq0 = hjb_quotes(100.0, 0, 1.0, sol);
  CHECK_NEAR(qq0.bid_offset, qq0.ask_offset, 1e-9);
  CHECK_NEAR(qq0.bid_offset, (1.0 / 0.1) * std::log(1.0 + 0.1 / 1.5) + 0.5 * 0.1 * 0.04 * 1.0, 1e-3);
  auto qqp = hjb_quotes(100.0, 4, 1.0, sol);
  CHECK(qqp.ask_offset < qqp.bid_offset);  // long inventory -> tighter ask
  CHECK_NEAR(qqp.ask - qqp.bid, qq0.ask - qq0.bid, 0.05);
  // Time consistency: with no time left, h=0.
  auto qqe = hjb_quotes(100.0, 0, 0.0, sol);
  CHECK_NEAR(qqe.bid_offset, (1.0 / 0.1) * std::log(1.0 + 0.1 / 1.5), 1e-9);

  CHECK_NEAR(cap_to_participation(5000.0, 1000000.0, 0.001), 1000.0, 1e-12);
  CHECK_NEAR(cap_to_participation(-500.0, 1000000.0, 0.001), -500.0, 1e-12);
}

static void test_order_book() {
  OrderBook book("SPY");
  book.set_level(true, 100.00, 300);
  book.set_level(true, 99.99, 500);
  book.set_level(false, 100.02, 200);
  book.set_level(false, 100.03, 400);
  CHECK(!book.crossed());
  CHECK_NEAR(book.best_bid(), 100.00, 1e-12);
  CHECK_NEAR(book.best_ask(), 100.02, 1e-12);
  CHECK_NEAR(book.mid(), 100.01, 1e-12);
  CHECK_NEAR(book.spread(), 0.02, 1e-12);
  CHECK_NEAR(book.microprice(), (300 * 100.02 + 200 * 100.00) / 500.0, 1e-12);
  CHECK_NEAR(book.imbalance(1), (300.0 - 200.0) / 500.0, 1e-12);
  CHECK_NEAR(book.imbalance(2), (800.0 - 600.0) / 1400.0, 1e-12);

  auto walk = book.simulate_aggressive(0, 500);  // buy 500: 200 @100.02, 300 @100.03
  CHECK(walk.fully_filled);
  CHECK_NEAR(walk.avg_price, (200 * 100.02 + 300 * 100.03) / 500.0, 1e-12);
  CHECK_NEAR(walk.worst_price, 100.03, 1e-12);
  CHECK(walk.slippage_bps > 0.0);
  auto partial = book.simulate_aggressive(1, 1000);  // sell 1000, only 800 available
  CHECK(!partial.fully_filled);
  CHECK_NEAR(partial.filled_qty, 800.0, 1e-12);
  book.remove_level(true, 100.00);
  CHECK_NEAR(book.best_bid(), 99.99, 1e-12);
  book.set_level(false, 99.50, 100);
  CHECK(book.crossed());
}

static void test_risk() {
  RiskLimits L;
  L.cash_account = true;
  L.allow_short_selling = false;
  L.max_orders_per_minute = 3;
  RiskEngine eng(L);
  AccountView acc;
  acc.equity = 100000;
  acc.cash = 100000;
  acc.settled_cash = 100000;
  acc.buying_power = 100000;
  acc.shorting_enabled = false;
  MarketView m;
  m.last_price = 100.0;
  m.best_bid = 99.99;
  m.best_ask = 100.01;
  m.adv = 50'000'000;
  m.quote_age_sec = 0.1;

  auto make = [](double qty, double price, int side = 0, bool entry = true, double now = 0.0) {
    OrderCheckRequest r;
    r.order_id = "X";
    r.symbol = "SPY";
    r.side = side;
    r.qty = qty;
    r.order_type = 1;
    r.limit_price = price;
    r.is_entry = entry;
    r.now_sec = now;
    return r;
  };

  auto ok = eng.check(make(100, 100.00), acc, m);
  CHECK(ok.approved);
  CHECK_NEAR(ok.adjusted_qty, 100.0, 1e-12);

  // Duplicate within window is rejected.
  auto dup = eng.check(make(100, 100.00, 0, true, 1.0), acc, m);
  CHECK(!dup.approved);
  CHECK(std::find(dup.violations.begin(), dup.violations.end(), "DUPLICATE_ORDER") != dup.violations.end());

  // Fat finger.
  auto ff = eng.check(make(10, 110.0, 0, true, 2.0), acc, m);
  CHECK(!ff.approved);
  CHECK(std::find(ff.violations.begin(), ff.violations.end(), "FAT_FINGER_PRICE_BAND") != ff.violations.end());

  // Rate limit after 3 orders in a minute.
  CHECK(eng.check(make(10, 100.0, 0, true, 10.0), acc, m).approved);
  CHECK(eng.check(make(11, 100.0, 0, true, 20.0), acc, m).approved);
  auto rl = eng.check(make(12, 100.0, 0, true, 30.0), acc, m);
  CHECK(!rl.approved);
  CHECK(std::find(rl.violations.begin(), rl.violations.end(), "RATE_LIMIT_ORDERS_PER_MINUTE") != rl.violations.end());
  // After the window passes it is allowed again.
  CHECK(eng.check(make(12, 100.0, 0, true, 200.0), acc, m).approved);

  // Participation cap: ADV 10000 * 1% = 100 shares max.
  MarketView small = m;
  small.adv = 10000;
  small.last_price = 50.0;
  small.best_bid = 49.99;
  small.best_ask = 50.01;
  auto capped = eng.check(make(500, 50.0, 0, true, 500.0), acc, small);
  CHECK(capped.approved);
  CHECK_NEAR(capped.adjusted_qty, 100.0, 1e-12);

  // Insufficient settled cash vs. buying power.
  AccountView cash_acc = acc;
  cash_acc.settled_cash = 1000;
  MarketView m2 = m;
  m2.best_bid = 99.99;
  m2.best_ask = 100.01;
  OrderCheckRequest r2 = make(50, 100.0, 0, true, 600.0);
  r2.order_id = "Y";
  auto nocash = eng.check(r2, cash_acc, m2);
  CHECK(!nocash.approved);
  CHECK(std::find(nocash.violations.begin(), nocash.violations.end(), "INSUFFICIENT_SETTLED_CASH") != nocash.violations.end());

  // Short selling disabled.
  MarketView m3 = m;
  OrderCheckRequest sreq = make(10, 100.00, 1, true, 700.0);
  sreq.order_id = "S";
  auto noshort = eng.check(sreq, acc, m3);
  CHECK(!noshort.approved);
  CHECK(std::find(noshort.violations.begin(), noshort.violations.end(), "SHORT_SELLING_DISABLED") != noshort.violations.end());

  // Short with margin account and borrow works when enabled.
  RiskLimits L2 = L;
  L2.cash_account = false;
  L2.allow_short_selling = true;
  RiskEngine eng2(L2);
  AccountView margin = acc;
  margin.shorting_enabled = true;
  margin.borrow_available = true;
  margin.borrow_qty = 100;
  auto short_ok = eng2.check(sreq, margin, m3);
  CHECK(short_ok.approved);
  margin.borrow_qty = 5;
  OrderCheckRequest sreq2 = make(10, 100.00, 1, true, 701.0);
  auto noborrow = eng2.check(sreq2, margin, m3);
  CHECK(!noborrow.approved);
  CHECK(std::find(noborrow.violations.begin(), noborrow.violations.end(), "NO_BORROW_AVAILABLE") != noborrow.violations.end());

  // Stale quotes, wide spreads, halts, event blackout, kill switch.
  MarketView stale = m;
  stale.quote_age_sec = 10.0;
  OrderCheckRequest r3 = make(10, 100.0, 0, true, 800.0);
  auto st = eng.check(r3, acc, stale);
  CHECK(!st.approved);
  MarketView wide = m;
  wide.best_ask = 101.0;
  wide.last_price = 100.0;
  OrderCheckRequest r4 = make(10, 100.0, 0, true, 801.0);
  auto wd = eng.check(r4, acc, wide);
  CHECK(std::find(wd.violations.begin(), wd.violations.end(), "SPREAD_TOO_WIDE") != wd.violations.end());
  MarketView halted = m;
  halted.halted = true;
  OrderCheckRequest r5 = make(10, 100.0, 0, true, 802.0);
  auto ht = eng.check(r5, acc, halted);
  CHECK(std::find(ht.violations.begin(), ht.violations.end(), "TRADING_HALTED") != ht.violations.end());
  // Flatten orders reduce risk and bypass entry blocks (except market halt).
  OrderCheckRequest r6 = make(10, 100.0, 1, false, 803.0);
  auto red = eng.check(r6, acc, halted);
  CHECK(std::find(red.violations.begin(), red.violations.end(), "TRADING_HALTED") == red.violations.end());
  MarketView ev = m;
  ev.event_blackout = true;
  OrderCheckRequest r7 = make(10, 100.0, 0, true, 804.0);
  auto evr = eng.check(r7, acc, ev);
  CHECK(std::find(evr.violations.begin(), evr.violations.end(), "EVENT_BLACKOUT") != evr.violations.end());
  eng2.set_kill_switch(true, "test");
  OrderCheckRequest r8 = make(10, 100.0, 0, true, 805.0);
  auto ks = eng2.check(r8, margin, m3);
  CHECK(!ks.approved);
  CHECK(std::find(ks.violations.begin(), ks.violations.end(), "KILL_SWITCH_ACTIVE") != ks.violations.end());
  r8.flatten_mode = true;
  auto flat = eng2.check(r8, margin, m3);
  CHECK(flat.approved);

  // Stress reduction and position limits.
  MarketView m4 = m;
  L.stress_size_factor = 0.5;
  // (fresh engine to avoid rate-limit interference)
  RiskEngine eng3(L);
  auto reduced = eng3.check(make(101, 100.0, 0, true, 0.0), acc, m4);
  CHECK(reduced.approved);
  CHECK_NEAR(reduced.adjusted_qty, 50.0, 1e-12);  // floor(101 * 0.5)
  L.stress_size_factor = 1.0;
  RiskEngine eng4(L);
  MarketView pos = m;
  pos.symbol_position_qty = 9900;
  OrderCheckRequest r9 = make(200, 100.0, 0, true, 1.0);
  auto pl = eng4.check(r9, acc, pos);
  CHECK(!pl.approved);
  CHECK(std::find(pl.violations.begin(), pl.violations.end(), "MAX_SHARES_PER_SYMBOL") != pl.violations.end());
}

static void test_oms() {
  OrderManager oms;
  oms.set_cash(100000.0);
  const double ts = 1000.0;
  auto id1 = oms.create_order("SPY", 0, 1, 100, 400.0, ts, "test");
  CHECK(oms.mark_pending(id1, ts));
  CHECK(oms.mark_submitted(id1, ts));
  CHECK(oms.apply_fill(id1, 40, 399.90, 0.35, 0.0, ts + 1));
  auto o1 = oms.get_order(id1);
  CHECK(o1 != nullptr && o1->status == OrderStatus::PartiallyFilled);
  CHECK_NEAR(o1->filled_qty, 40, 1e-12);
  CHECK(oms.apply_fill(id1, 60, 400.10, 0.35, 0.0, ts + 2));
  o1 = oms.get_order(id1);
  CHECK(o1->status == OrderStatus::Filled);
  CHECK_NEAR(o1->avg_fill_price, (40 * 399.90 + 60 * 400.10) / 100.0, 1e-9);
  CHECK(!oms.apply_fill(id1, 1, 400.0, 0.0, 0.0, ts + 3));  // overfill rejected
  CHECK_NEAR(oms.position_qty("SPY"), 100, 1e-12);
  CHECK_NEAR(oms.position("SPY").avg_price, 400.02, 1e-9);
  CHECK_NEAR(oms.cash(), 100000.0 - 100 * 400.02 - 0.70, 1e-6);
  oms.mark_to_market("SPY", 401.0);
  CHECK_NEAR(oms.total_unrealized_pnl(), (401.0 - 400.02) * 100, 1e-6);
  CHECK_NEAR(oms.total_pnl(), (401.0 - 400.02) * 100 - 0.70, 1e-6);
  CHECK_NEAR(oms.equity(), 100000.0 + (401.0 - 400.02) * 100 - 0.70, 1e-6);

  // Sell half: realized PnL on 50 shares.
  auto id2 = oms.create_order("SPY", 1, 0, 50, 0.0, ts + 10, "test");
  CHECK(oms.mark_submitted(id2, ts + 10));
  CHECK(oms.apply_fill(id2, 50, 402.0, 0.35, 0.02, ts + 11));
  CHECK_NEAR(oms.position_qty("SPY"), 50, 1e-12);
  CHECK_NEAR(oms.total_realized_pnl(), (402.0 - 400.02) * 50, 1e-6);
  CHECK_NEAR(oms.total_fees(), 0.70 + 0.37, 1e-9);

  // Short flip: sell 80 -> long 50 closed, short 30 opened at 403.
  auto id3 = oms.create_order("SPY", 1, 0, 80, 0.0, ts + 20);
  CHECK(oms.mark_submitted(id3, ts + 20));
  CHECK(oms.apply_fill(id3, 80, 403.0, 0.0, 0.0, ts + 21));
  CHECK_NEAR(oms.position_qty("SPY"), -30, 1e-12);
  CHECK_NEAR(oms.position("SPY").avg_price, 403.0, 1e-12);
  CHECK_NEAR(oms.total_realized_pnl(), (402.0 - 400.02) * 50 + (403.0 - 400.02) * 50, 1e-6);
  // Cover short at 401 -> profit (403-401)*30.
  auto id4 = oms.create_order("SPY", 0, 0, 30, 0.0, ts + 30);
  CHECK(oms.mark_submitted(id4, ts + 30));
  CHECK(oms.apply_fill(id4, 30, 401.0, 0.0, 0.0, ts + 31));
  CHECK_NEAR(oms.position_qty("SPY"), 0.0, 1e-12);
  CHECK_NEAR(oms.total_realized_pnl(), (402.0 - 400.02) * 50 + (403.0 - 400.02) * 50 + (403.0 - 401.0) * 30, 1e-6);

  // Cancel and reject flows.
  auto id5 = oms.create_order("QQQ", 0, 1, 10, 300.0, ts + 40);
  CHECK(oms.cancel(id5, ts + 41));
  CHECK(oms.get_order(id5)->status == OrderStatus::Canceled);
  CHECK(!oms.cancel(id5, ts + 42));
  auto id6 = oms.create_order("QQQ", 0, 1, 10, 300.0, ts + 50);
  CHECK(oms.reject(id6, ts + 51, "test"));
  CHECK(oms.get_order(id6)->reject_reason == "test");
  CHECK(oms.open_orders().empty());
}

static void test_execution() {
  OrderBook book("SPY");
  book.set_level(false, 100.02, 200);
  book.set_level(false, 100.03, 400);
  book.set_level(true, 100.00, 300);
  book.set_level(true, 99.99, 500);
  ExecutionEngine eng;
  auto plan = eng.plan_aggressive(book, 0, 500, 2.0, 10);
  CHECK(plan.fully_fillable);
  CHECK_NEAR(plan.qty, 500.0, 1e-12);
  CHECK_NEAR(plan.expected_avg_price, (200 * 100.02 + 300 * 100.03) / 500.0, 1e-12);
  CHECK(plan.limit_price > 100.03);
  CHECK_NEAR(plan.limit_price, 100.03 * 1.0002, 1e-9);
  auto plan_sell = eng.plan_aggressive(book, 1, 700, 0.0, 10);
  CHECK(plan_sell.fully_fillable);
  CHECK_NEAR(plan_sell.limit_price, 99.99, 1e-12);
  // Passive price never crosses the book.
  double pb = eng.passive_price(book, 0, 0.0, 0.01);
  CHECK(pb <= book.best_ask() - 0.01 + 1e-12);
  CHECK(pb >= 100.00 - 1e-12);
  double ps = eng.passive_price(book, 1, 0.0, 0.01);
  CHECK(ps >= book.best_bid() + 0.01 - 1e-12);
  CHECK(ps <= 100.02 + 1e-12);
  auto slices = eng.slice_qty(250, 100);
  CHECK(slices.size() == 3);
  CHECK_NEAR(slices[2], 50.0, 1e-12);
  CHECK(ExecutionEngine::bar_crosses_limit(0, 99.5, 101.0, 99.0));
  CHECK(!ExecutionEngine::bar_crosses_limit(0, 99.5, 101.0, 99.8));
  CHECK(ExecutionEngine::bar_crosses_limit(1, 101.5, 102.0, 99.0));
  CHECK(!ExecutionEngine::bar_crosses_limit(1, 101.5, 101.2, 99.0));
}

int main() {
  test_indicators();
  test_stats();
  test_stochastic();
  test_order_book();
  test_risk();
  test_oms();
  test_execution();
  if (g_failures == 0) {
    std::cout << "All C++ tests passed\n";
    return 0;
  }
  std::cerr << g_failures << " C++ test(s) failed\n";
  return 1;
}
