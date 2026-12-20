#include "etf/indicators.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "etf/types.hpp"

namespace etf {
namespace {

inline bool valid(double v) { return std::isfinite(v); }

std::vector<double> rolling_window_stat(const std::vector<double>& x, int n, int ddof) {
  const std::size_t m = x.size();
  std::vector<double> out(m, NaN);
  if (n <= 0 || static_cast<std::size_t>(n) > m) return out;
  if (n - ddof <= 0) throw std::invalid_argument("window must be greater than ddof");
  std::size_t nan_count = 0;
  for (std::size_t i = 0; i < m; ++i) {
    if (!valid(x[i])) ++nan_count;
    if (i >= static_cast<std::size_t>(n) && !valid(x[i - n])) --nan_count;
    if (i + 1 < static_cast<std::size_t>(n) || nan_count > 0) continue;
    const std::size_t start = i + 1 - n;
    double mean = 0.0;
    for (std::size_t j = start; j <= i; ++j) mean += x[j];
    mean /= static_cast<double>(n);
    double ss = 0.0;
    for (std::size_t j = start; j <= i; ++j) {
      const double d = x[j] - mean;
      ss += d * d;
    }
    out[i] = std::sqrt(ss / static_cast<double>(n - ddof));
  }
  return out;
}

}  // namespace

std::vector<double> rolling_sum(const std::vector<double>& x, int n) {
  const std::size_t m = x.size();
  std::vector<double> out(m, NaN);
  if (n <= 0 || static_cast<std::size_t>(n) > m) return out;
  double sum = 0.0;
  std::size_t nan_count = 0;
  for (std::size_t i = 0; i < m; ++i) {
    if (valid(x[i])) sum += x[i]; else ++nan_count;
    if (i >= static_cast<std::size_t>(n)) {
      if (valid(x[i - n])) sum -= x[i - n]; else --nan_count;
    }
    if (i + 1 >= static_cast<std::size_t>(n) && nan_count == 0) out[i] = sum;
  }
  return out;
}

std::vector<double> rolling_mean(const std::vector<double>& x, int n) {
  auto s = rolling_sum(x, n);
  for (auto& v : s) {
    if (valid(v)) v /= static_cast<double>(n);
  }
  return s;
}

std::vector<double> sma(const std::vector<double>& x, int n) { return rolling_mean(x, n); }

std::vector<double> rolling_std(const std::vector<double>& x, int n, int ddof) {
  return rolling_window_stat(x, n, ddof);
}

std::vector<double> rolling_max(const std::vector<double>& x, int n) {
  const std::size_t m = x.size();
  std::vector<double> out(m, NaN);
  if (n <= 0 || static_cast<std::size_t>(n) > m) return out;
  for (std::size_t i = static_cast<std::size_t>(n) - 1; i < m; ++i) {
    double best = x[i + 1 - n];
    bool ok = valid(best);
    for (std::size_t j = i + 2 - n; j <= i && ok; ++j) {
      if (!valid(x[j])) { ok = false; break; }
      best = std::max(best, x[j]);
    }
    if (ok) out[i] = best;
  }
  return out;
}

std::vector<double> rolling_min(const std::vector<double>& x, int n) {
  const std::size_t m = x.size();
  std::vector<double> out(m, NaN);
  if (n <= 0 || static_cast<std::size_t>(n) > m) return out;
  for (std::size_t i = static_cast<std::size_t>(n) - 1; i < m; ++i) {
    double best = x[i + 1 - n];
    bool ok = valid(best);
    for (std::size_t j = i + 2 - n; j <= i && ok; ++j) {
      if (!valid(x[j])) { ok = false; break; }
      best = std::min(best, x[j]);
    }
    if (ok) out[i] = best;
  }
  return out;
}

std::vector<double> rolling_zscore(const std::vector<double>& x, int n, int ddof) {
  auto mu = rolling_mean(x, n);
  auto sd = rolling_std(x, n, ddof);
  std::vector<double> out(x.size(), NaN);
  for (std::size_t i = 0; i < x.size(); ++i) {
    if (valid(mu[i]) && valid(sd[i]) && sd[i] > 0.0 && valid(x[i])) out[i] = (x[i] - mu[i]) / sd[i];
  }
  return out;
}

std::vector<double> ewm_mean(const std::vector<double>& x, double alpha) {
  std::vector<double> out(x.size(), NaN);
  bool started = false;
  double prev = 0.0;
  for (std::size_t i = 0; i < x.size(); ++i) {
    if (!valid(x[i])) continue;
    if (!started) {
      prev = x[i];
      started = true;
    } else {
      prev = alpha * x[i] + (1.0 - alpha) * prev;
    }
    out[i] = prev;
  }
  return out;
}

std::vector<double> ema(const std::vector<double>& x, int n) {
  if (n <= 0) throw std::invalid_argument("ema period must be positive");
  return ewm_mean(x, 2.0 / (static_cast<double>(n) + 1.0));
}

std::vector<double> rsi(const std::vector<double>& x, int n) {
  const std::size_t m = x.size();
  std::vector<double> out(m, NaN);
  if (n <= 0 || m <= static_cast<std::size_t>(n)) return out;
  double gain = 0.0, loss = 0.0;
  bool ok = true;
  for (int i = 1; i <= n; ++i) {
    if (!valid(x[i]) || !valid(x[i - 1])) { ok = false; break; }
    const double d = x[i] - x[i - 1];
    if (d > 0) gain += d; else loss -= d;
  }
  if (!ok) return out;
  gain /= n;
  loss /= n;
  auto to_rsi = [](double g, double l) {
    if (g == 0.0 && l == 0.0) return 50.0;
    if (l == 0.0) return 100.0;
    const double rs = g / l;
    return 100.0 - 100.0 / (1.0 + rs);
  };
  out[n] = to_rsi(gain, loss);
  for (std::size_t i = n + 1; i < m; ++i) {
    if (!valid(x[i]) || !valid(x[i - 1])) { ok = false; continue; }
    const double d = x[i] - x[i - 1];
    const double g = d > 0 ? d : 0.0;
    const double l = d < 0 ? -d : 0.0;
    gain = (gain * (n - 1) + g) / n;
    loss = (loss * (n - 1) + l) / n;
    out[i] = to_rsi(gain, loss);
  }
  return out;
}

MacdResult macd(const std::vector<double>& x, int fast, int slow, int signal) {
  MacdResult r;
  auto ef = ema(x, fast);
  auto es = ema(x, slow);
  r.macd.assign(x.size(), NaN);
  for (std::size_t i = 0; i < x.size(); ++i) {
    if (valid(ef[i]) && valid(es[i])) r.macd[i] = ef[i] - es[i];
  }
  r.signal = ema(r.macd, signal);
  r.hist.assign(x.size(), NaN);
  for (std::size_t i = 0; i < x.size(); ++i) {
    if (valid(r.macd[i]) && valid(r.signal[i])) r.hist[i] = r.macd[i] - r.signal[i];
  }
  return r;
}

BollingerResult bollinger(const std::vector<double>& x, int n, double k) {
  BollingerResult r;
  r.mid = sma(x, n);
  auto sd = rolling_std(x, n, 0);
  r.upper.assign(x.size(), NaN);
  r.lower.assign(x.size(), NaN);
  r.percent_b.assign(x.size(), NaN);
  r.bandwidth.assign(x.size(), NaN);
  for (std::size_t i = 0; i < x.size(); ++i) {
    if (!valid(r.mid[i]) || !valid(sd[i])) continue;
    r.upper[i] = r.mid[i] + k * sd[i];
    r.lower[i] = r.mid[i] - k * sd[i];
    const double width = r.upper[i] - r.lower[i];
    if (width > 0.0 && valid(x[i])) r.percent_b[i] = (x[i] - r.lower[i]) / width;
    if (r.mid[i] != 0.0) r.bandwidth[i] = width / r.mid[i];
  }
  return r;
}

std::vector<double> rolling_vwap(const std::vector<double>& price, const std::vector<double>& volume, int n) {
  const std::size_t m = price.size();
  if (volume.size() != m) throw std::invalid_argument("price and volume length mismatch");
  std::vector<double> pv(m, NaN);
  for (std::size_t i = 0; i < m; ++i) {
    if (valid(price[i]) && valid(volume[i])) pv[i] = price[i] * volume[i];
  }
  auto spv = rolling_sum(pv, n);
  auto sv = rolling_sum(volume, n);
  std::vector<double> out(m, NaN);
  for (std::size_t i = 0; i < m; ++i) {
    if (valid(spv[i]) && valid(sv[i]) && sv[i] > 0.0) out[i] = spv[i] / sv[i];
  }
  return out;
}

std::vector<double> session_vwap(const std::vector<double>& price, const std::vector<double>& volume,
                                 const std::vector<int>& reset_flags) {
  const std::size_t m = price.size();
  if (volume.size() != m || reset_flags.size() != m) throw std::invalid_argument("session_vwap length mismatch");
  std::vector<double> out(m, NaN);
  double cum_pv = 0.0, cum_v = 0.0;
  for (std::size_t i = 0; i < m; ++i) {
    if (reset_flags[i] != 0) {
      cum_pv = 0.0;
      cum_v = 0.0;
    }
    if (valid(price[i]) && valid(volume[i]) && volume[i] > 0.0) {
      cum_pv += price[i] * volume[i];
      cum_v += volume[i];
    }
    if (cum_v > 0.0) out[i] = cum_pv / cum_v;
  }
  return out;
}

std::vector<double> log_returns(const std::vector<double>& price) {
  std::vector<double> out(price.size(), NaN);
  for (std::size_t i = 1; i < price.size(); ++i) {
    if (valid(price[i]) && valid(price[i - 1]) && price[i] > 0.0 && price[i - 1] > 0.0) {
      out[i] = std::log(price[i] / price[i - 1]);
    }
  }
  return out;
}

std::vector<double> realized_vol(const std::vector<double>& log_ret, int n, double periods_per_year, int ddof) {
  auto sd = rolling_std(log_ret, n, ddof);
  for (auto& v : sd) {
    if (valid(v)) v *= std::sqrt(periods_per_year);
  }
  return sd;
}

std::vector<double> volume_ratio(const std::vector<double>& volume, int n) {
  const std::size_t m = volume.size();
  std::vector<double> out(m, NaN);
  if (n <= 0 || m <= static_cast<std::size_t>(n)) return out;
  for (std::size_t i = static_cast<std::size_t>(n); i < m; ++i) {
    double sum = 0.0;
    bool ok = valid(volume[i]);
    for (std::size_t j = i - n; j < i && ok; ++j) {
      if (!valid(volume[j])) { ok = false; break; }
      sum += volume[j];
    }
    if (!ok) continue;
    const double mean = sum / static_cast<double>(n);
    if (mean > 0.0) out[i] = volume[i] / mean;
  }
  return out;
}

std::vector<double> rolling_corr(const std::vector<double>& x, const std::vector<double>& y, int n) {
  const std::size_t m = x.size();
  if (y.size() != m) throw std::invalid_argument("rolling_corr length mismatch");
  std::vector<double> out(m, NaN);
  if (n <= 1 || static_cast<std::size_t>(n) > m) return out;
  for (std::size_t i = static_cast<std::size_t>(n) - 1; i < m; ++i) {
    const std::size_t start = i + 1 - n;
    double mx = 0.0, my = 0.0;
    bool ok = true;
    for (std::size_t j = start; j <= i; ++j) {
      if (!valid(x[j]) || !valid(y[j])) { ok = false; break; }
      mx += x[j];
      my += y[j];
    }
    if (!ok) continue;
    mx /= n;
    my /= n;
    double sxy = 0.0, sxx = 0.0, syy = 0.0;
    for (std::size_t j = start; j <= i; ++j) {
      const double dx = x[j] - mx, dy = y[j] - my;
      sxy += dx * dy;
      sxx += dx * dx;
      syy += dy * dy;
    }
    if (sxx > 0.0 && syy > 0.0) out[i] = sxy / std::sqrt(sxx * syy);
  }
  return out;
}

std::vector<double> rolling_ols_slope(const std::vector<double>& y, const std::vector<double>& x, int n) {
  const std::size_t m = x.size();
  if (y.size() != m) throw std::invalid_argument("rolling_ols_slope length mismatch");
  std::vector<double> out(m, NaN);
  if (n <= 1 || static_cast<std::size_t>(n) > m) return out;
  for (std::size_t i = static_cast<std::size_t>(n) - 1; i < m; ++i) {
    const std::size_t start = i + 1 - n;
    double mx = 0.0, my = 0.0;
    bool ok = true;
    for (std::size_t j = start; j <= i; ++j) {
      if (!valid(x[j]) || !valid(y[j])) { ok = false; break; }
      mx += x[j];
      my += y[j];
    }
    if (!ok) continue;
    mx /= n;
    my /= n;
    double sxy = 0.0, sxx = 0.0;
    for (std::size_t j = start; j <= i; ++j) {
      const double dx = x[j] - mx;
      sxy += dx * (y[j] - my);
      sxx += dx * dx;
    }
    if (sxx > 0.0) out[i] = sxy / sxx;
  }
  return out;
}

std::vector<double> rolling_quantile(const std::vector<double>& x, int n, double q) {
  const std::size_t m = x.size();
  std::vector<double> out(m, NaN);
  if (n <= 0 || static_cast<std::size_t>(n) > m) return out;
  if (q < 0.0 || q > 1.0) throw std::invalid_argument("quantile must be in [0, 1]");
  std::vector<double> window(static_cast<std::size_t>(n));
  for (std::size_t i = static_cast<std::size_t>(n) - 1; i < m; ++i) {
    bool ok = true;
    for (int j = 0; j < n; ++j) {
      const double v = x[i + 1 - n + j];
      if (!valid(v)) { ok = false; break; }
      window[static_cast<std::size_t>(j)] = v;
    }
    if (!ok) continue;
    std::sort(window.begin(), window.end());
    const double pos = q * static_cast<double>(n - 1);
    const std::size_t lo = static_cast<std::size_t>(std::floor(pos));
    const std::size_t hi = std::min(lo + 1, static_cast<std::size_t>(n - 1));
    const double frac = pos - static_cast<double>(lo);
    out[i] = window[lo] + frac * (window[hi] - window[lo]);
  }
  return out;
}

}  // namespace etf
