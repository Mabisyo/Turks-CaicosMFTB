#include "etf/risk.hpp"

#include <algorithm>
#include <cmath>

namespace etf {
namespace {
inline bool valid(double v) { return std::isfinite(v); }
constexpr int kMaxViolationLog = 64;

void add_unique(std::vector<std::string>& v, const std::string& s) {
  if (std::find(v.begin(), v.end(), s) == v.end()) v.push_back(s);
}
}  // namespace

void RiskEngine::set_kill_switch(bool active, const std::string& reason) {
  kill_switch_ = active;
  kill_switch_reason_ = reason;
}

void RiskEngine::prune_rate_window(double now_sec) {
  while (!order_times_.empty() && now_sec - order_times_.front() > 60.0) order_times_.pop_front();
  const double keep = std::max(60.0, limits_.duplicate_window_sec) + 1.0;
  while (!recent_.empty() && now_sec - recent_.front().ts > keep) recent_.pop_front();
}

bool RiskEngine::is_duplicate(const OrderCheckRequest& req) const {
  for (auto it = recent_.rbegin(); it != recent_.rend(); ++it) {
    if (req.now_sec - it->ts > limits_.duplicate_window_sec) break;
    if (it->symbol == req.symbol && it->side == req.side && std::fabs(it->qty - req.qty) < 1e-9 &&
        std::fabs(it->price - req.limit_price) < 1e-9) {
      return true;
    }
  }
  return false;
}

int RiskEngine::orders_in_last_minute(double now_sec) const {
  int count = 0;
  for (auto it = order_times_.rbegin(); it != order_times_.rend(); ++it) {
    if (now_sec - *it > 60.0) break;
    ++count;
  }
  return count;
}

void RiskEngine::record_order(const std::string& symbol, int side, double qty, double price, double now_sec) {
  prune_rate_window(now_sec);
  order_times_.push_back(now_sec);
  recent_.push_back(RecentOrder{now_sec, symbol, side, qty, price});
  while (recent_.size() > 1000) recent_.pop_front();
}

void RiskEngine::reset_rate_limiter() {
  order_times_.clear();
  recent_.clear();
}

PreTradeResult RiskEngine::check(const OrderCheckRequest& req, const AccountView& account,
                                 const MarketView& market) {
  PreTradeResult res;
  const auto& L = limits_;
  if (!valid(req.qty) || req.qty <= 0.0) {
    res.violations.push_back("INVALID_QTY");
    return res;
  }
  if (req.side != 0 && req.side != 1) {
    res.violations.push_back("INVALID_SIDE");
    return res;
  }
  const bool is_buy = req.side == 0;
  const bool is_market = req.order_type == 0;
  const bool has_quote = valid(market.best_bid) && valid(market.best_ask) && market.best_bid > 0.0 &&
                         market.best_ask > 0.0 && market.best_ask >= market.best_bid;
  double ref_price = 0.0;
  if (!is_market && valid(req.limit_price) && req.limit_price > 0.0) {
    ref_price = req.limit_price;
  } else if (has_quote) {
    ref_price = is_buy ? market.best_ask : market.best_bid;
  } else if (valid(market.last_price) && market.last_price > 0.0) {
    ref_price = market.last_price;
  }
  if (!valid(ref_price) || ref_price <= 0.0) {
    res.violations.push_back("NO_REFERENCE_PRICE");
    return res;
  }
  if (ref_price < L.min_price || ref_price > L.max_price) {
    res.violations.push_back("PRICE_OUT_OF_BOUNDS");
    return res;
  }

  // Flatten mode (kill switch) only enforces sanity checks so liquidation can
  // always proceed; it bypasses stress throttle, spread and event blocks.
  if (req.flatten_mode) {
    res.approved = true;
    res.adjusted_qty = req.qty;
    res.notional = req.qty * ref_price;
    return res;
  }

  if (kill_switch_) {
    res.violations.push_back("KILL_SWITCH_ACTIVE");
    return res;
  }

  // Market state checks.
  if (market.market_halted) add_unique(res.violations, "MARKET_HALTED");
  if (market.halted) {
    if (req.is_entry) add_unique(res.violations, "TRADING_HALTED");
    if (market.spread_check_required) {
      if (!has_quote || !(market.best_ask > market.best_bid)) add_unique(res.violations, "HALT_REOPEN_NO_QUOTE");
      else if ((market.best_ask - market.best_bid) / ref_price * 10000.0 > L.max_spread_bps)
        add_unique(res.violations, "HALT_REOPEN_SPREAD_TOO_WIDE");
    }
  }
  if (!has_quote) {
    add_unique(res.violations, "NO_MARKET_QUOTE");
  } else {
    const double mid = 0.5 * (market.best_bid + market.best_ask);
    const double spread_bps = (market.best_ask - market.best_bid) / mid * 10000.0;
    if (spread_bps > L.max_spread_bps) add_unique(res.violations, "SPREAD_TOO_WIDE");
    if (market.spread_check_required && spread_bps > L.max_spread_bps) add_unique(res.violations, "HALT_REOPEN_SPREAD_TOO_WIDE");
  }
  if (!valid(market.quote_age_sec) || market.quote_age_sec > L.max_quote_age_sec) {
    add_unique(res.violations, "STALE_QUOTE");
  }
  if (req.is_entry && market.event_blackout) add_unique(res.violations, "EVENT_BLACKOUT");
  if (req.is_entry && !L.new_entries_allowed) add_unique(res.violations, "NEW_ENTRIES_BLOCKED");

  // Fat-finger price band on limit prices (and market orders vs. last price).
  const double anchor = valid(market.last_price) && market.last_price > 0.0
                            ? market.last_price
                            : (has_quote ? 0.5 * (market.best_bid + market.best_ask) : 0.0);
  if (!is_market && anchor > 0.0) {
    if (std::fabs(req.limit_price - anchor) / anchor > L.fat_finger_price_band_pct) {
      add_unique(res.violations, "FAT_FINGER_PRICE_BAND");
    }
  }

  // Duplicate and rate limits.
  prune_rate_window(req.now_sec);
  if (is_duplicate(req)) add_unique(res.violations, "DUPLICATE_ORDER");
  if (static_cast<int>(order_times_.size()) >= L.max_orders_per_minute) {
    add_unique(res.violations, "RATE_LIMIT_ORDERS_PER_MINUTE");
  }

  // Size adjustments for entries: stress throttle then participation cap.
  double qty = req.qty;
  if (req.is_entry && L.stress_size_factor < 1.0) {
    const double f = std::clamp(L.stress_size_factor, 0.0, 1.0);
    qty = std::floor(qty * f);
    if (qty <= 0.0) {
      add_unique(res.violations, "STRESS_SIZE_REDUCED_TO_ZERO");
    } else {
      res.adjustments.push_back("STRESS_SIZE_REDUCED");
    }
  }
  if (L.max_participation_pct_adv > 0.0) {
    if (!(market.adv > 0.0)) {
      add_unique(res.violations, "NO_ADV_LIQUIDITY_DATA");
    } else {
      const double cap = std::floor(market.adv * L.max_participation_pct_adv);
      if (cap <= 0.0) {
        add_unique(res.violations, "ADV_CAP_ZERO");
      } else if (qty > cap) {
        qty = cap;
        res.adjustments.push_back("PARTICIPATION_CAP");
      }
    }
  }

  // Order-level hard limits.
  if (qty > L.max_order_shares) add_unique(res.violations, "MAX_ORDER_SHARES");
  if (qty * ref_price > L.max_order_notional) add_unique(res.violations, "MAX_ORDER_NOTIONAL");

  // Position and exposure limits (only block risk-increasing orders).
  const double signed_qty = is_buy ? qty : -qty;
  const double cur_qty = market.symbol_position_qty;
  const double new_qty = cur_qty + signed_qty;
  const bool increasing = std::fabs(new_qty) > std::fabs(cur_qty) + 1e-9;
  if (increasing) {
    if (std::fabs(new_qty) > L.max_shares_per_symbol + 1e-9) add_unique(res.violations, "MAX_SHARES_PER_SYMBOL");
    const double ref_notional = valid(market.last_price) && market.last_price > 0.0 ? market.last_price : ref_price;
    if (std::fabs(new_qty) * ref_notional > L.max_notional_per_symbol + 1e-9)
      add_unique(res.violations, "MAX_NOTIONAL_PER_SYMBOL");
    const double cur_symbol_notional = cur_qty * ref_notional;
    const double new_symbol_notional = new_qty * ref_notional;
    const double gross_after = account.gross_exposure - std::fabs(cur_symbol_notional) + std::fabs(new_symbol_notional);
    const double net_after = account.net_exposure - cur_symbol_notional + new_symbol_notional;
    if (gross_after > L.max_gross_exposure + 1e-9) add_unique(res.violations, "MAX_GROSS_EXPOSURE");
    if (std::fabs(net_after) > L.max_net_exposure + 1e-9) add_unique(res.violations, "MAX_NET_EXPOSURE");
    if (market.sector_exposure_after > L.max_sector_exposure + 1e-9) add_unique(res.violations, "MAX_SECTOR_CONCENTRATION");
    if (market.group_exposure_after > L.max_correlated_group_exposure + 1e-9)
      add_unique(res.violations, "MAX_CORRELATED_GROUP_EXPOSURE");
  }

  // Buying power and cash-account settlement rules.
  const double order_cost = qty * ref_price;
  if (is_buy) {
    if (order_cost > account.buying_power + 1e-9) add_unique(res.violations, "INSUFFICIENT_BUYING_POWER");
    if (L.cash_account) {
      const double spendable = std::max(0.0, account.settled_cash - L.cash_settlement_buffer);
      if (order_cost > spendable + 1e-9) add_unique(res.violations, "INSUFFICIENT_SETTLED_CASH");
    }
  } else {
    const double long_qty = std::max(0.0, cur_qty);
    const double short_qty = std::max(0.0, qty - long_qty);
    if (short_qty > 1e-9) {
      if (!L.allow_short_selling) add_unique(res.violations, "SHORT_SELLING_DISABLED");
      if (L.cash_account) add_unique(res.violations, "SHORT_NOT_ALLOWED_IN_CASH_ACCOUNT");
      if (!account.shorting_enabled) add_unique(res.violations, "BROKER_SHORTING_DISABLED");
      if (!account.borrow_available || account.borrow_qty + 1e-9 < short_qty) {
        add_unique(res.violations, "NO_BORROW_AVAILABLE");
      }
      if (short_qty * ref_price * 0.5 > account.buying_power + 1e-9) {
        add_unique(res.violations, "INSUFFICIENT_BUYING_POWER_FOR_SHORT");
      }
    }
  }

  res.adjusted_qty = qty;
  res.notional = qty * ref_price;
  if (res.violations.empty() && qty > 0.0) {
    res.approved = true;
    res.order_score = qty * ref_price;
    record_order(req.symbol, req.side, qty, req.limit_price, req.now_sec);
  }
  return res;
}

}  // namespace etf
