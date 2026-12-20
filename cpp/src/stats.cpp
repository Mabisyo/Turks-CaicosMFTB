#include "etf/stats.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "etf/types.hpp"

namespace etf {
namespace {

inline bool valid(double v) { return std::isfinite(v); }

// Solves A * x = b in place using Gaussian elimination with partial pivoting.
std::vector<double> solve_linear(std::vector<std::vector<double>> a, std::vector<double> b) {
  const std::size_t n = b.size();
  for (std::size_t col = 0; col < n; ++col) {
    std::size_t pivot = col;
    for (std::size_t r = col + 1; r < n; ++r) {
      if (std::fabs(a[r][col]) > std::fabs(a[pivot][col])) pivot = r;
    }
    if (std::fabs(a[pivot][col]) < 1e-14) throw std::runtime_error("singular matrix");
    std::swap(a[col], a[pivot]);
    std::swap(b[col], b[pivot]);
    for (std::size_t r = col + 1; r < n; ++r) {
      const double f = a[r][col] / a[col][col];
      for (std::size_t c = col; c < n; ++c) a[r][c] -= f * a[col][c];
      b[r] -= f * b[col];
    }
  }
  std::vector<double> x(n, 0.0);
  for (std::size_t i = n; i-- > 0;) {
    double s = b[i];
    for (std::size_t c = i + 1; c < n; ++c) s -= a[i][c] * x[c];
    x[i] = s / a[i][i];
  }
  return x;
}

std::vector<std::vector<double>> invert_matrix(const std::vector<std::vector<double>>& m) {
  const std::size_t n = m.size();
  std::vector<std::vector<double>> aug(n, std::vector<double>(2 * n, 0.0));
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) aug[i][j] = m[i][j];
    aug[i][n + i] = 1.0;
  }
  for (std::size_t col = 0; col < n; ++col) {
    std::size_t pivot = col;
    for (std::size_t r = col + 1; r < n; ++r) {
      if (std::fabs(aug[r][col]) > std::fabs(aug[pivot][col])) pivot = r;
    }
    if (std::fabs(aug[pivot][col]) < 1e-14) throw std::runtime_error("singular matrix");
    std::swap(aug[col], aug[pivot]);
    const double div = aug[col][col];
    for (std::size_t c = 0; c < 2 * n; ++c) aug[col][c] /= div;
    for (std::size_t r = 0; r < n; ++r) {
      if (r == col) continue;
      const double f = aug[r][col];
      if (f == 0.0) continue;
      for (std::size_t c = 0; c < 2 * n; ++c) aug[r][c] -= f * aug[col][c];
    }
  }
  std::vector<std::vector<double>> inv(n, std::vector<double>(n, 0.0));
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j) inv[i][j] = aug[i][n + j];
  return inv;
}

struct RegressionOut {
  std::vector<double> beta;
  std::vector<double> se;
  double r2 = 0.0;
  double sigma2 = 0.0;
  std::size_t n = 0;
  std::size_t k = 0;
};

// OLS with intercept as the first regressor. `rows` holds the dependent
// variable as element 0, followed by the regressors.
RegressionOut ols_multi(const std::vector<std::vector<double>>& rows) {
  RegressionOut out;
  if (rows.empty()) return out;
  const std::size_t k = rows[0].size();  // includes intercept + regressors
  const std::size_t n = rows.size();
  if (n <= k) return out;
  std::vector<std::vector<double>> xtx(k, std::vector<double>(k, 0.0));
  std::vector<double> xty(k, 0.0);
  for (const auto& r : rows) {
    std::vector<double> x(k, 1.0);
    for (std::size_t j = 1; j < k; ++j) x[j] = r[j];
    for (std::size_t a = 0; a < k; ++a) {
      xty[a] += x[a] * r[0];
      for (std::size_t b = 0; b < k; ++b) xtx[a][b] += x[a] * x[b];
    }
  }
  out.beta = solve_linear(xtx, xty);
  const auto inv = invert_matrix(xtx);
  double ssr = 0.0, sst = 0.0, mean_y = 0.0;
  for (const auto& r : rows) mean_y += r[0];
  mean_y /= static_cast<double>(n);
  for (const auto& r : rows) {
    double yhat = out.beta[0];
    for (std::size_t j = 1; j < k; ++j) yhat += out.beta[j] * r[j];
    const double e = r[0] - yhat;
    ssr += e * e;
    sst += (r[0] - mean_y) * (r[0] - mean_y);
  }
  out.sigma2 = ssr / static_cast<double>(n - k);
  out.se.resize(k, 0.0);
  for (std::size_t j = 0; j < k; ++j) out.se[j] = std::sqrt(std::max(0.0, out.sigma2 * inv[j][j]));
  out.r2 = sst > 0.0 ? 1.0 - ssr / sst : 0.0;
  out.n = n;
  out.k = k;
  return out;
}

}  // namespace

OlsResult ols(const std::vector<double>& y, const std::vector<double>& x) {
  if (y.size() != x.size()) throw std::invalid_argument("ols length mismatch");
  OlsResult r;
  std::size_t n = 0;
  double mx = 0.0, my = 0.0;
  for (std::size_t i = 0; i < x.size(); ++i) {
    if (!valid(x[i]) || !valid(y[i])) continue;
    mx += x[i];
    my += y[i];
    ++n;
  }
  if (n < 2) return r;
  mx /= static_cast<double>(n);
  my /= static_cast<double>(n);
  double sxy = 0.0, sxx = 0.0, syy = 0.0;
  for (std::size_t i = 0; i < x.size(); ++i) {
    if (!valid(x[i]) || !valid(y[i])) continue;
    const double dx = x[i] - mx, dy = y[i] - my;
    sxy += dx * dy;
    sxx += dx * dx;
    syy += dy * dy;
  }
  if (sxx <= 0.0) return r;
  r.slope = sxy / sxx;
  r.intercept = my - r.slope * mx;
  r.r2 = syy > 0.0 ? (sxy * sxy) / (sxx * syy) : 0.0;
  double ssr = 0.0;
  for (std::size_t i = 0; i < x.size(); ++i) {
    if (!valid(x[i]) || !valid(y[i])) continue;
    const double e = y[i] - (r.intercept + r.slope * x[i]);
    ssr += e * e;
  }
  r.residual_std = std::sqrt(ssr / static_cast<double>(n - 2));
  r.n = static_cast<int>(n);
  return r;
}

AdfResult adf_test(const std::vector<double>& series, int lags) {
  AdfResult res;
  res.lags = lags;
  const std::size_t m = series.size();
  if (lags < 0) throw std::invalid_argument("lags must be >= 0");
  if (m < static_cast<std::size_t>(lags) + 8) return res;
  std::vector<double> dy(m, NaN);
  for (std::size_t i = 1; i < m; ++i) dy[i] = series[i] - series[i - 1];
  std::vector<std::vector<double>> rows;
  const std::size_t start = static_cast<std::size_t>(lags) + 1;
  for (std::size_t t = start; t < m; ++t) {
    std::vector<double> row;
    row.reserve(static_cast<std::size_t>(lags) + 3);
    row.push_back(dy[t]);        // dependent: delta y_t
    row.push_back(series[t - 1]);  // lagged level
    for (int i = 1; i <= lags; ++i) row.push_back(dy[t - static_cast<std::size_t>(i)]);
    rows.push_back(row);
  }
  auto reg = ols_multi(rows);
  if (reg.n == 0 || reg.se.size() < 2 || reg.se[1] <= 0.0) return res;
  res.statistic = reg.beta[1] / reg.se[1];
  res.n = static_cast<int>(reg.n);
  res.stationary_5pct = res.statistic < res.critical_5pct;
  return res;
}

OUParams calibrate_ou(const std::vector<double>& series, double dt) {
  OUParams p;
  if (dt <= 0.0) throw std::invalid_argument("dt must be positive");
  std::vector<double> cur, nxt;
  for (std::size_t i = 0; i + 1 < series.size(); ++i) {
    if (valid(series[i]) && valid(series[i + 1])) {
      cur.push_back(series[i]);
      nxt.push_back(series[i + 1]);
    }
  }
  if (cur.size() < 10) return p;
  std::size_t n = cur.size();
  double mx = 0.0, my = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    mx += cur[i];
    my += nxt[i];
  }
  mx /= static_cast<double>(n);
  my /= static_cast<double>(n);
  double sxy = 0.0, sxx = 0.0, syy = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double dx = cur[i] - mx, dy = nxt[i] - my;
    sxy += dx * dy;
    sxx += dx * dx;
    syy += dy * dy;
  }
  if (sxx <= 0.0) return p;
  const double b = sxy / sxx;
  const double a = my - b * mx;
  double ssr = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double e = nxt[i] - (a + b * cur[i]);
    ssr += e * e;
  }
  const double s2 = ssr / static_cast<double>(n - 2);
  p.r2 = syy > 0.0 ? (sxy * sxy) / (sxx * syy) : 0.0;
  // For a mean-reverting series 0 < b < 1. b >= 1 means a unit root / trend;
  // b <= 0 means over-damped oscillation (still mean reverting, clamp theta).
  if (!(b > 0.0) || b >= 0.999999) {
    p.valid = false;
    if (b > 0.0) {
      p.theta = -std::log(std::min(b, 0.999999)) / dt;
      p.mu = a / (1.0 - std::min(b, 0.999999));
      p.half_life = std::log(2.0) / p.theta;
    }
    return p;
  }
  p.theta = -std::log(b) / dt;
  p.mu = a / (1.0 - b);
  // Exact discretization: Var(eps) = sigma^2 (1 - b^2) / (2 theta).
  p.sigma = std::sqrt(std::max(0.0, s2 * 2.0 * p.theta / (1.0 - b * b)));
  p.sigma_eq = p.sigma / std::sqrt(2.0 * p.theta);
  p.half_life = std::log(2.0) / p.theta;
  p.valid = true;
  return p;
}

CointegrationResult cointegration_test(const std::vector<double>& y, const std::vector<double>& x, int lags) {
  if (y.size() != x.size()) throw std::invalid_argument("cointegration_test length mismatch");
  CointegrationResult r;
  r.hedge_ratio = r.intercept = r.adf_stat = 0.0;
  auto fit = ols(y, x);
  if (fit.n < 3) return r;
  r.hedge_ratio = fit.slope;
  r.intercept = fit.intercept;
  std::vector<double> resid(y.size(), NaN);
  for (std::size_t i = 0; i < y.size(); ++i) {
    if (valid(x[i]) && valid(y[i])) resid[i] = y[i] - (fit.intercept + fit.slope * x[i]);
  }
  // Calendar gaps (NaN) break the residual series; drop leading NaNs only.
  std::vector<double> clean;
  bool started = false;
  for (double v : resid) {
    if (!started && !valid(v)) continue;
    started = true;
    if (!valid(v)) break;
    clean.push_back(v);
  }
  auto adf = adf_test(clean, lags);
  r.adf_stat = adf.statistic;
  r.cointegrated_5pct = adf.statistic < r.critical_5pct;
  r.half_life = calibrate_ou(clean).half_life;
  return r;
}

KalmanHedgeResult kalman_hedge_ratio(const std::vector<double>& y, const std::vector<double>& x, double delta,
                                     double ve, double initial_beta) {
  if (y.size() != x.size()) throw std::invalid_argument("kalman_hedge_ratio length mismatch");
  KalmanHedgeResult out;
  const std::size_t m = y.size();
  out.beta.assign(m, NaN);
  out.intercept.assign(m, NaN);
  out.spread.assign(m, NaN);
  double b0 = initial_beta, b1 = 0.0;  // slope, intercept
  double p00 = 1.0, p01 = 0.0, p11 = 1.0;
  const double q = delta / (1.0 - delta);
  for (std::size_t t = 0; t < m; ++t) {
    if (!valid(x[t]) || !valid(y[t])) continue;
    // Predict
    p00 += q;
    p11 += q;
    const double xv = x[t], yv = y[t];
    // Innovation: e = y - (b0 * x + b1)
    const double yhat = b0 * xv + b1;
    const double e = yv - yhat;
    // S = H P H' + ve, H = [x, 1]
    const double hp0 = p00 * xv + p01;
    const double hp1 = p01 * xv + p11;
    const double s = hp0 * xv + hp1 + ve;
    // K = P H' / S
    const double k0 = hp0 / s;
    const double k1 = hp1 / s;
    b0 += k0 * e;
    b1 += k1 * e;
    // P = P - K H P
    const double np00 = p00 - k0 * hp0;
    const double np01 = p01 - k0 * hp1;
    const double np11 = p11 - k1 * hp1;
    p00 = np00;
    p01 = np01;
    p11 = np11;
    out.beta[t] = b0;
    out.intercept[t] = b1;
    out.spread[t] = yv - (b0 * xv + b1);
  }
  return out;
}

double hurst_exponent(const std::vector<double>& x, int max_lag) {
  std::vector<double> xs;
  for (double v : x)
    if (valid(v)) xs.push_back(v);
  const int n = static_cast<int>(xs.size());
  if (n < 20 || max_lag < 2) return NaN;
  const int max_l = std::min(max_lag, n / 4);
  std::vector<double> lx, ly;
  for (int lag = 2; lag <= max_l; ++lag) {
    double mean = 0.0;
    const int cnt = n - lag;
    for (int i = 0; i < cnt; ++i) mean += xs[static_cast<std::size_t>(i + lag)] - xs[static_cast<std::size_t>(i)];
    mean /= cnt;
    double var = 0.0;
    for (int i = 0; i < cnt; ++i) {
      const double d = xs[static_cast<std::size_t>(i + lag)] - xs[static_cast<std::size_t>(i)] - mean;
      var += d * d;
    }
    var /= cnt;
    if (var <= 0.0) continue;
    lx.push_back(std::log(static_cast<double>(lag)));
    ly.push_back(0.5 * std::log(var));
  }
  if (lx.size() < 3) return NaN;
  std::vector<double> ones(lx.size(), 1.0);
  (void)ones;
  double mx = 0.0, my = 0.0;
  for (std::size_t i = 0; i < lx.size(); ++i) {
    mx += lx[i];
    my += ly[i];
  }
  mx /= static_cast<double>(lx.size());
  my /= static_cast<double>(lx.size());
  double sxy = 0.0, sxx = 0.0;
  for (std::size_t i = 0; i < lx.size(); ++i) {
    sxy += (lx[i] - mx) * (ly[i] - my);
    sxx += (lx[i] - mx) * (lx[i] - mx);
  }
  return sxx > 0.0 ? sxy / sxx : NaN;
}

double sharpe_ratio(const std::vector<double>& returns, double periods_per_year) {
  std::vector<double> r;
  for (double v : returns)
    if (valid(v)) r.push_back(v);
  if (r.size() < 2) return NaN;
  double mean = 0.0;
  for (double v : r) mean += v;
  mean /= static_cast<double>(r.size());
  double ss = 0.0;
  for (double v : r) ss += (v - mean) * (v - mean);
  const double sd = std::sqrt(ss / static_cast<double>(r.size() - 1));
  if (sd <= 0.0) return NaN;
  return mean / sd * std::sqrt(periods_per_year);
}

double max_drawdown(const std::vector<double>& equity) {
  double peak = -std::numeric_limits<double>::infinity();
  double mdd = 0.0;
  for (double v : equity) {
    if (!valid(v)) continue;
    if (v > peak) peak = v;
    if (peak > 0.0) {
      const double dd = (peak - v) / peak;
      if (dd > mdd) mdd = dd;
    }
  }
  return mdd;
}

double sortino_ratio(const std::vector<double>& returns, double periods_per_year) {
  std::vector<double> r;
  for (double v : returns)
    if (valid(v)) r.push_back(v);
  if (r.size() < 2) return NaN;
  double mean = 0.0;
  for (double v : r) mean += v;
  mean /= static_cast<double>(r.size());
  double dd = 0.0;
  std::size_t cnt = 0;
  for (double v : r) {
    if (v < 0.0) {
      dd += v * v;
      ++cnt;
    }
  }
  if (cnt == 0) return NaN;
  dd = std::sqrt(dd / static_cast<double>(r.size()));
  if (dd <= 0.0) return NaN;
  return mean / dd * std::sqrt(periods_per_year);
}

}  // namespace etf
