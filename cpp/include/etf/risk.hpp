#pragma once

#include <cstdint>
#include <deque>
#include <string>
#include <unordered_map>
#include <vector>

#include "etf/types.hpp"

namespace etf {

// Hard risk limits. All monetary values are in account currency (USD).
struct RiskLimits {
  double max_shares_per_symbol = 10000.0;
  double max_notional_per_symbol = 500000.0;
  double max_gross_exposure = 1000000.0;
  double max_net_exposure = 500000.0;
  double max_order_shares = 5000.0;
  double max_order_notional = 250000.0;
  int max_orders_per_minute = 20;
  double max_sector_exposure = 400000.0;
  double max_correlated_group_exposure = 500000.0;
  double max_participation_pct_adv = 0.01;  // order qty <= 1% of ADV by default
  // Pre-trade guard rails
  double fat_finger_price_band_pct = 0.03;  // limit price within +/-3% of reference
  double max_spread_bps = 25.0;
  double max_quote_age_sec = 5.0;
  double min_price = 0.50;
  double max_price = 100000.0;
  double duplicate_window_sec = 5.0;
  // Account rules
  bool allow_short_selling = false;
  bool cash_account = true;
  double cash_settlement_buffer = 0.0;  // extra cash held back on buys
  // Stress / event state
  double stress_size_factor = 1.0;  // in (0, 1]; scales new entry orders
  bool new_entries_allowed = true;
  // Loss limits (checked by the Python risk engine via on_mark; stored here for
  // the live risk check as an additional hard stop).
  double daily_loss_limit = 10000.0;
  double weekly_loss_limit = 25000.0;
  double max_drawdown_limit = 50000.0;
};

// Point-in-time account view supplied by the broker/OMS before every order.
struct AccountView {
  double equity = 0.0;
  double cash = 0.0;              // total cash
  double settled_cash = 0.0;      // cash available to settle new purchases
  double buying_power = 0.0;      // broker-reported buying power
  double gross_exposure = 0.0;    // sum |position notional|
  double net_exposure = 0.0;      // signed sum of position notional
  bool shorting_enabled = false;  // broker + config allow shorting
  bool borrow_available = true;   // locate/borrow confirmed for the symbol
  double borrow_qty = 0.0;        // shares available to borrow
};

struct MarketView {
  double last_price = 0.0;
  double best_bid = 0.0;
  double best_ask = 0.0;
  double adv = 0.0;                 // average daily volume in shares
  double quote_age_sec = 0.0;
  bool halted = false;              // LULD / regulatory halt
  bool market_halted = false;       // market-wide circuit breaker
  bool event_blackout = false;      // scheduled high-impact event window
  bool spread_check_required = false;  // e.g. shortly after a halt re-open
  double sector_exposure_after = 0.0;       // current sector exposure + this order
  double group_exposure_after = 0.0;        // current correlated group exposure + this order
  double symbol_position_qty = 0.0;         // current signed position
  double symbol_position_notional = 0.0;    // current signed notional
  double symbol_avg_price = 0.0;
};

struct OrderCheckRequest {
  std::string order_id;
  std::string symbol;
  int side = 0;  // 0 = Buy, 1 = Sell
  double qty = 0.0;
  int order_type = 1;  // 0 = Market, 1 = Limit
  double limit_price = 0.0;
  bool is_entry = true;   // false for risk-reducing / flattening orders
  bool flatten_mode = false;  // set by the kill switch; bypasses stress/entry blocks
  double now_sec = 0.0;   // monotonic seconds used for rate limiting / duplicates
};

struct PreTradeResult {
  bool approved = false;
  double adjusted_qty = 0.0;
  std::vector<std::string> violations;  // blocking reasons (empty when approved)
  std::vector<std::string> adjustments; // non-blocking adjustments applied
  double notional = 0.0;
  double order_score = 0.0;
};

// Deterministic C++ implementation of the mandatory pre-trade checks. The
// Python RiskEngine wraps this class; strategies never touch it directly.
class RiskEngine {
 public:
  RiskEngine() = default;
  explicit RiskEngine(const RiskLimits& limits) : limits_(limits) {}

  void set_limits(const RiskLimits& limits) { limits_ = limits; }
  const RiskLimits& limits() const { return limits_; }
  void set_kill_switch(bool active, const std::string& reason = "");
  bool kill_switch_active() const { return kill_switch_; }
  const std::string& kill_switch_reason() const { return kill_switch_reason_; }

  // Runs every pre-trade check. On success, adjusted_qty may be smaller than
  // requested (participation cap or stress size reduction) and is recorded in
  // `adjustments`. When flatten_mode is true only sanity checks (qty > 0,
  // price bounds) are enforced so the kill switch can always liquidate.
  PreTradeResult check(const OrderCheckRequest& req, const AccountView& account, const MarketView& market);

  // Records an order that was actually submitted (for rate limiting and
  // duplicate detection). Approved orders are automatically recorded so callers
  // normally do not need to call this; it exists for broker-side adoptions.
  void record_order(const std::string& symbol, int side, double qty, double price, double now_sec);

  void reset_rate_limiter();
  int orders_in_last_minute(double now_sec) const;
  double realized_volatility_24h() const { return last_realized_vol_; }
  void set_realized_volatility(double v) { last_realized_vol_ = v; }

 private:
  bool is_duplicate(const OrderCheckRequest& req) const;
  void prune_rate_window(double now_sec);

  RiskLimits limits_;
  bool kill_switch_ = false;
  std::string kill_switch_reason_;
  std::deque<double> order_times_;
  struct RecentOrder {
    double ts = 0.0;
    std::string symbol;
    int side = 0;
    double qty = 0.0;
    double price = 0.0;
  };
  std::deque<RecentOrder> recent_;
  double last_realized_vol_ = 0.0;
};

}  // namespace etf
