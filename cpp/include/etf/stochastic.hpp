#pragma once

#include <vector>

namespace etf {

struct OUThresholds {
  double entry = 0.0;       // |z| at which to enter
  double take_profit = 0.0; // exit level in z-units measured from the mean (>= 0)
  double stop_loss = 0.0;   // |z| at which to stop out
  double win_prob = 0.0;
  double expected_time = 0.0;   // expected bars in a trade
  double expected_payoff = 0.0; // in z-units (net of round-trip cost)
  double expected_rate = 0.0;   // payoff / time
  bool valid = false;
};

// Semi-analytic Ornstein-Uhlenbeck optimal entry/take-profit/stop thresholds.
//
// The process is the standardized OU: dZ = -theta * Z dt + sqrt(2 theta) dW
// (stationary variance 1). Round-trip transaction cost is expressed in
// z-units: cost_z = round_trip_cost_price / sigma_eq. For a long trade we
// enter at Z = -entry, take profit at Z = -take_profit, stop at Z = -stop_loss.
// Hitting probabilities and expected exit times come from the scale function
// S(z) = integral_0^z exp(u^2 / 2) du; the (entry, take_profit, stop_loss)
// triple maximizes expected payoff / expected time over a grid search.
OUThresholds ou_optimal_thresholds(double theta, double cost_z, double max_entry = 4.0,
                                   double min_entry = 0.25, double stop_width = 2.0);

// Expected exit time and probability of hitting the upper barrier first for
// the standardized OU started at z0 inside (lower, upper).
double ou_expected_exit_time(double z0, double lower, double upper, double theta);
double ou_prob_hit_upper(double z0, double lower, double upper);

struct ASQuote {
  double reservation_price = 0.0;
  double optimal_spread = 0.0;
  double bid = 0.0;
  double ask = 0.0;
  double half_spread = 0.0;
  double inventory_skew = 0.0;
};

// Avellaneda-Stoikov (2008) market making quotes for a mid price s, inventory
// q, risk aversion gamma, order-arrival decay kappa, volatility sigma and
// remaining horizon tau.
ASQuote avellaneda_stoikov(double s, double q, double gamma, double kappa, double sigma, double tau);

struct HjbResult {
  int q_max = 0;
  int n_steps = 0;
  double dt = 0.0;
  double gamma = 0.0;
  double sigma = 0.0;
  double A = 0.0;
  double kappa = 0.0;
  double horizon = 0.0;
  // h[step][q + q_max] is the certainty-equivalent inventory adjustment with
  // `step * dt` time remaining, for q in [-q_max, q_max].
  std::vector<std::vector<double>> h;
};

// Reduced HJB for an inventory-constrained market maker under exponential
// utility. h(tau, q) is the certainty-equivalent inventory adjustment with tau
// time remaining:
//   dh/dtau = -0.5 * gamma * sigma^2 * q^2
//             + (1/gamma) * sum_side lambda(delta*) * (1 - exp(-gamma (delta* + dH)))
// with Poisson arrival intensity lambda(delta) = A * exp(-kappa * delta) and
// boundary conditions h(0, q) = 0 and no quoting at |q| = q_max.
HjbResult hjb_solve(double gamma, double sigma, double A, double kappa, double horizon, int q_max,
                    int n_steps);

struct HjbQuote {
  double bid_offset = 0.0;  // bid = s - bid_offset
  double ask_offset = 0.0;  // ask = s + ask_offset
  double reservation_price = 0.0;
  double bid = 0.0;
  double ask = 0.0;
};

// Extracts optimal bid/ask offsets at inventory q with `remaining_time` left,
// using the solved HJB value function (interpolated linearly in time).
HjbQuote hjb_quotes(double s, int q, double remaining_time, const HjbResult& solution);

// Inventory-aware position sizing target. Converts a raw directional signal
// (desired position without inventory concerns) into an order size that is
// reduced as inventory in that direction grows, using the HJB marginal value
// of inventory. Returns a signed target quantity in [-max_qty, max_qty].
double hjb_inventory_target(double raw_target, double current_qty, double max_qty, double gamma, double sigma,
                            double horizon, double A, double kappa, int q_max);

// Order size so that |target - current| never exceeds participation * ADV.
double cap_to_participation(double desired_qty, double adv, double max_participation);

}  // namespace etf
