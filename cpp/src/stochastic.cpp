#include "etf/stochastic.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "etf/types.hpp"

namespace etf {
namespace {

// Composite Simpson integration of f on [a, b] with n even sub-intervals.
template <typename F>
double simpson(F&& f, double a, double b, int n = 200) {
  if (n % 2 != 0) ++n;
  if (a == b) return 0.0;
  const double h = (b - a) / static_cast<double>(n);
  double s = f(a) + f(b);
  for (int i = 1; i < n; ++i) s += (i % 2 == 0 ? 2.0 : 4.0) * f(a + i * h);
  return s * h / 3.0;
}

// Scale function S(z) = integral_0^z exp(u^2 / 2) du of the standardized OU
// dZ = -theta Z dt + sqrt(2 theta) dW (theta cancels from the scale density).
double scale_fn(double z) {
  if (z == 0.0) return 0.0;
  return simpson([](double u) { return std::exp(0.5 * u * u); }, 0.0, z, 200);
}

// Expected exit time from x in (lower, upper) for the standardized OU.
double exit_time_standard(double x, double lower, double upper, double theta) {
  if (!(lower < x && x < upper) || theta <= 0.0) return std::numeric_limits<double>::infinity();
  const double sl = scale_fn(lower), su = scale_fn(upper), sx = scale_fn(x);
  const double width = su - sl;
  if (!(width > 0.0)) return std::numeric_limits<double>::infinity();
  // u(x) = int_lower^upper G(x, y) * m(y) dy, m(y) = exp(-y^2/2) / theta.
  auto integrand = [&](double y) {
    const double sy = scale_fn(y);
    const double g = (y <= x) ? (sy - sl) * (su - sx) / width : (sx - sl) * (su - sy) / width;
    return g * std::exp(-0.5 * y * y) / theta;
  };
  // Split at x so the kink of G is a quadrature boundary.
  return simpson(integrand, lower, x, 120) + simpson(integrand, x, upper, 120);
}

}  // namespace

double ou_expected_exit_time(double z0, double lower, double upper, double theta) {
  return exit_time_standard(z0, lower, upper, theta);
}

double ou_prob_hit_upper(double z0, double lower, double upper) {
  if (!(lower <= z0 && z0 <= upper)) return z0 >= upper ? 1.0 : 0.0;
  if (lower == upper) return 0.5;
  const double sl = scale_fn(lower), su = scale_fn(upper), sx = scale_fn(z0);
  return (sx - sl) / (su - sl);
}

OUThresholds ou_optimal_thresholds(double theta, double cost_z, double max_entry, double min_entry,
                                   double stop_width) {
  OUThresholds best;
  if (theta <= 0.0 || cost_z < 0.0 || min_entry <= 0.0 || max_entry <= min_entry || stop_width <= 0.0) {
    return best;
  }
  const double step = 0.125;
  const double min_width = 0.25;  // minimum distance between entry and take-profit
  for (double a = min_entry; a <= max_entry + 1e-12; a += step) {
    for (double b = 0.0; b <= a - min_width + 1e-12; b += step) {
      for (double w = min_width; w <= stop_width + 1e-12; w += step) {
        const double L = a + w;
        const double z0 = -a, lower = -L, upper = -b;
        const double p_win = ou_prob_hit_upper(z0, lower, upper);
        const double t = exit_time_standard(z0, lower, upper, theta);
        if (!(t > 0.0) || !std::isfinite(t)) continue;
        const double payoff = p_win * (a - b) - (1.0 - p_win) * (L - a) - cost_z;
        const double rate = payoff / t;
        if (payoff > 0.0 && rate > best.expected_rate) {
          best.entry = a;
          best.take_profit = b;
          best.stop_loss = L;
          best.win_prob = p_win;
          best.expected_time = t;
          best.expected_payoff = payoff;
          best.expected_rate = rate;
          best.valid = true;
        }
      }
    }
  }
  return best;
}

ASQuote avellaneda_stoikov(double s, double q, double gamma, double kappa, double sigma, double tau) {
  if (gamma <= 0.0 || kappa <= 0.0 || sigma < 0.0 || tau < 0.0) {
    throw std::invalid_argument("avellaneda_stoikov: gamma, kappa > 0; sigma, tau >= 0");
  }
  ASQuote out;
  const double variance_term = gamma * sigma * sigma * tau;
  out.inventory_skew = q * variance_term;
  out.reservation_price = s - out.inventory_skew;
  out.optimal_spread = variance_term + (2.0 / gamma) * std::log(1.0 + gamma / kappa);
  out.half_spread = 0.5 * out.optimal_spread;
  out.bid = out.reservation_price - out.half_spread;
  out.ask = out.reservation_price + out.half_spread;
  return out;
}

HjbResult hjb_solve(double gamma, double sigma, double A, double kappa, double horizon, int q_max, int n_steps) {
  if (gamma <= 0.0 || kappa <= 0.0 || sigma < 0.0 || horizon <= 0.0 || q_max <= 0 || n_steps <= 0) {
    throw std::invalid_argument("hjb_solve: invalid parameters");
  }
  HjbResult res;
  res.q_max = q_max;
  res.n_steps = n_steps;
  res.horizon = horizon;
  res.gamma = gamma;
  res.sigma = sigma;
  res.A = A;
  res.kappa = kappa;
  // Stability-driven internal sub-stepping; the output keeps n_steps + 1 rows.
  const double stiffness = 2.0 * A + gamma * sigma * sigma * q_max * q_max + 1.0;
  const int substeps = std::max(n_steps, static_cast<int>(std::ceil(horizon * stiffness * 4.0)));
  const double dt = horizon / static_cast<double>(substeps);
  res.dt = horizon / static_cast<double>(n_steps);
  const int width = 2 * q_max + 1;
  std::vector<double> h(static_cast<std::size_t>(width), 0.0);
  std::vector<double> next(static_cast<std::size_t>(width), 0.0);
  res.h.clear();
  res.h.reserve(static_cast<std::size_t>(n_steps) + 1);
  res.h.push_back(h);
  const double log_term = (1.0 / gamma) * std::log(1.0 + gamma / kappa);
  int saved = 0;
  for (int step = 1; step <= substeps; ++step) {
    for (int q = -q_max; q <= q_max; ++q) {
      const int idx = q + q_max;
      double flow = -0.5 * gamma * sigma * sigma * static_cast<double>(q) * static_cast<double>(q);
      // Bid side (we buy, inventory q -> q + 1).
      if (q < q_max) {
        const double dh = h[static_cast<std::size_t>(idx + 1)] - h[static_cast<std::size_t>(idx)];
        const double delta = std::max(0.0, log_term - dh);
        if (A > 0.0) {
          const double lam = A * std::exp(-kappa * delta);
          flow += lam * (1.0 - std::exp(-gamma * (delta + dh))) / gamma;
        }
      }
      // Ask side (we sell, inventory q -> q - 1).
      if (q > -q_max) {
        const double dh = h[static_cast<std::size_t>(idx - 1)] - h[static_cast<std::size_t>(idx)];
        const double delta = std::max(0.0, log_term - dh);
        if (A > 0.0) {
          const double lam = A * std::exp(-kappa * delta);
          flow += lam * (1.0 - std::exp(-gamma * (delta + dh))) / gamma;
        }
      }
      next[static_cast<std::size_t>(idx)] = h[static_cast<std::size_t>(idx)] + dt * flow;
    }
    h.swap(next);
    // Save at the requested output resolution.
    if (static_cast<long long>(step) * n_steps / substeps > saved) {
      saved = static_cast<int>(static_cast<long long>(step) * n_steps / substeps);
      res.h.push_back(h);
    }
  }
  while (static_cast<int>(res.h.size()) < n_steps + 1) res.h.push_back(h);
  return res;
}

HjbQuote hjb_quotes(double s, int q, double remaining_time, const HjbResult& solution) {
  if (q < -solution.q_max || q > solution.q_max) throw std::out_of_range("hjb_quotes: q out of range");
  const int qmax = solution.q_max;
  const double tau = std::clamp(remaining_time, 0.0, solution.horizon);
  const double pos = tau / solution.dt;
  const int lo = std::min(static_cast<int>(std::floor(pos)), solution.n_steps - 1);
  const double frac = std::clamp(pos - lo, 0.0, 1.0);
  auto h_at = [&](int qq, int step) { return solution.h[static_cast<std::size_t>(step)][static_cast<std::size_t>(qq + qmax)]; };
  auto hq = [&](int qq) { return (1.0 - frac) * h_at(qq, lo) + frac * h_at(qq, lo + 1); };
  const double log_term = (1.0 / solution.gamma) * std::log(1.0 + solution.gamma / solution.kappa);
  const double h0 = hq(q);
  double d_bid = NaN, d_ask = NaN;
  if (q < qmax) d_bid = std::max(0.0, log_term - (hq(q + 1) - h0));
  if (q > -qmax) d_ask = std::max(0.0, log_term - (hq(q - 1) - h0));
  HjbQuote out;
  out.bid_offset = d_bid;
  out.ask_offset = d_ask;
  if (std::isfinite(d_bid) && std::isfinite(d_ask)) {
    out.reservation_price = s + 0.5 * ((hq(q + 1) - h0) - (hq(q - 1) - h0));
    out.bid = s - d_bid;
    out.ask = s + d_ask;
  } else if (std::isfinite(d_bid)) {
    out.reservation_price = s + (hq(q + 1) - h0);
    out.bid = s - d_bid;
    out.ask = NaN;
  } else {
    out.reservation_price = s + (hq(q - 1) - h0);
    out.bid = NaN;
    out.ask = s + d_ask;
  }
  return out;
}

double hjb_inventory_target(double raw_target, double current_qty, double max_qty, double gamma, double sigma,
                            double horizon, double A, double kappa, int q_max) {
  (void)current_qty;  // the target is Markovian in the HJB value function
  if (max_qty <= 0.0 || gamma <= 0.0) return 0.0;
  const double r = std::clamp(raw_target, -1.0, 1.0);
  auto solution = hjb_solve(gamma, sigma, A, kappa, horizon, q_max, 40);
  const auto& h = solution.h.back();
  // Strategy alpha (dollars per share) implied by the raw target under the
  // quadratic inventory penalty: alpha = r * max_qty * gamma * sigma^2 * horizon.
  // With raw_target in [-1, 1] this reproduces the raw target when q_max is the
  // position limit and A = 0.
  const double alpha = r * max_qty * gamma * sigma * sigma * horizon;
  double best_q = 0.0;
  double best_val = -std::numeric_limits<double>::infinity();
  for (int q = -q_max; q <= q_max; ++q) {
    const double val = alpha * static_cast<double>(q) + h[static_cast<std::size_t>(q + q_max)];
    if (val > best_val) {
      best_val = val;
      best_q = static_cast<double>(q);
    }
  }
  return std::clamp(best_q, -max_qty, max_qty);
}

double cap_to_participation(double desired_qty, double adv, double max_participation) {
  if (adv <= 0.0 || max_participation <= 0.0) return 0.0;
  const double cap = std::floor(adv * max_participation);
  return std::clamp(desired_qty, -cap, cap);
}

}  // namespace etf
