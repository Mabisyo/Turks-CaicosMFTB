#pragma once

#include <vector>

namespace etf {

// All functions return a vector of the same length as the input. Values that
// cannot be computed yet (warm-up) are NaN.

std::vector<double> sma(const std::vector<double>& x, int n);
std::vector<double> rolling_mean(const std::vector<double>& x, int n);
std::vector<double> rolling_sum(const std::vector<double>& x, int n);
std::vector<double> rolling_std(const std::vector<double>& x, int n, int ddof = 0);
std::vector<double> rolling_max(const std::vector<double>& x, int n);
std::vector<double> rolling_min(const std::vector<double>& x, int n);
std::vector<double> rolling_zscore(const std::vector<double>& x, int n, int ddof = 0);
std::vector<double> ema(const std::vector<double>& x, int n);
std::vector<double> rsi(const std::vector<double>& x, int n = 14);
struct MacdResult {
  std::vector<double> macd;
  std::vector<double> signal;
  std::vector<double> hist;
};
MacdResult macd(const std::vector<double>& x, int fast = 12, int slow = 26, int signal = 9);
struct BollingerResult {
  std::vector<double> mid;
  std::vector<double> upper;
  std::vector<double> lower;
  std::vector<double> percent_b;
  std::vector<double> bandwidth;
};
BollingerResult bollinger(const std::vector<double>& x, int n = 20, double k = 2.0);
std::vector<double> rolling_vwap(const std::vector<double>& price, const std::vector<double>& volume, int n);
// Cumulative VWAP that resets to the first bar whenever reset_flags[i] != 0.
std::vector<double> session_vwap(const std::vector<double>& price, const std::vector<double>& volume,
                                 const std::vector<int>& reset_flags);
std::vector<double> log_returns(const std::vector<double>& price);
std::vector<double> realized_vol(const std::vector<double>& log_ret, int n, double periods_per_year,
                                 int ddof = 1);
// volume[t] / mean(volume[t-n .. t-1]); NaN during warm-up and when mean == 0.
std::vector<double> volume_ratio(const std::vector<double>& volume, int n);
std::vector<double> rolling_corr(const std::vector<double>& x, const std::vector<double>& y, int n);
// Rolling OLS slope of y on x over a trailing window of n observations.
std::vector<double> rolling_ols_slope(const std::vector<double>& y, const std::vector<double>& x, int n);
std::vector<double> rolling_quantile(const std::vector<double>& x, int n, double q);
std::vector<double> ewm_mean(const std::vector<double>& x, double alpha);

}  // namespace etf
