#pragma once

#include <utility>
#include <vector>

namespace etf {

struct OlsResult {
  double slope = 0.0;
  double intercept = 0.0;
  double r2 = 0.0;
  double residual_std = 0.0;
  int n = 0;
};

// Ordinary least squares of y = intercept + slope * x.
OlsResult ols(const std::vector<double>& y, const std::vector<double>& x);

struct AdfResult {
  double statistic = 0.0;  // t-statistic on the lagged level coefficient
  double critical_5pct = -2.86;
  bool stationary_5pct = false;
  int lags = 0;
  int n = 0;
};

// Augmented Dickey-Fuller test with constant, no trend.
AdfResult adf_test(const std::vector<double>& series, int lags = 0);

struct HalfLifeResult {
  double half_life = 0.0;  // in bars; +inf if not mean reverting
  double theta = 0.0;
  double mu = 0.0;
};

// Ornstein-Uhlenbeck calibration on a discrete AR(1) regression. dt is the
// sampling interval in the units of the desired half-life (default 1 bar).
struct OUParams {
  double theta = 0.0;      // mean-reversion speed, per unit time
  double mu = 0.0;         // long-run mean
  double sigma = 0.0;      // diffusion coefficient (per sqrt(time unit))
  double sigma_eq = 0.0;   // stationary std = sigma / sqrt(2 theta)
  double half_life = 0.0;  // ln(2) / theta
  double r2 = 0.0;
  bool valid = false;
};

OUParams calibrate_ou(const std::vector<double>& x, double dt = 1.0);

// Two-asset Engle-Granger style cointegration test: OLS y on x, then ADF on
// the residual. Critical values are more negative than standard ADF; the
// 5% Engle-Granger (no trend, constant) critical value is about -3.34.
struct CointegrationResult {
  double hedge_ratio = 0.0;
  double intercept = 0.0;
  double adf_stat = 0.0;
  double critical_5pct = -3.34;
  bool cointegrated_5pct = false;
  double half_life = 0.0;
};

CointegrationResult cointegration_test(const std::vector<double>& y, const std::vector<double>& x, int lags = 0);

// Kalman filter with random-walk hedge ratio: y_t = beta_t * x_t + intercept + eps.
struct KalmanHedgeResult {
  std::vector<double> beta;
  std::vector<double> intercept;
  std::vector<double> spread;
};

KalmanHedgeResult kalman_hedge_ratio(const std::vector<double>& y, const std::vector<double>& x,
                                     double delta = 1e-4, double ve = 1e-3, double initial_beta = 1.0);

double hurst_exponent(const std::vector<double>& x, int max_lag = 20);

// Performance statistics. Returns NaN when undefined (e.g. empty series).
double sharpe_ratio(const std::vector<double>& returns, double periods_per_year);
double max_drawdown(const std::vector<double>& equity);
double sortino_ratio(const std::vector<double>& returns, double periods_per_year);

}  // namespace etf
