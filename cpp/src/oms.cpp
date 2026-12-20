#include "etf/oms.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace etf {
namespace {
inline bool valid(double v) { return std::isfinite(v); }
constexpr double kEps = 1e-9;
}  // namespace

std::string OrderManager::create_order(const std::string& symbol, int side, int type, double qty, double limit_price,
                                       double ts, const std::string& strategy, const std::string& reason,
                                       bool is_entry, const std::string& order_id) {
  if (symbol.empty()) throw std::invalid_argument("symbol must not be empty");
  if (!(qty > 0.0) || !valid(qty)) throw std::invalid_argument("qty must be positive");
  if (side != 0 && side != 1) throw std::invalid_argument("side must be 0 (Buy) or 1 (Sell)");
  if (type != 0 && type != 1) throw std::invalid_argument("type must be 0 (Market) or 1 (Limit)");
  if (type == 1 && !(limit_price > 0.0)) throw std::invalid_argument("limit order requires a positive limit price");
  std::string id = order_id;
  if (id.empty()) {
    id = "O-" + std::to_string(next_order_num_++);
  }
  if (orders_.count(id) > 0) throw std::invalid_argument("duplicate order id: " + id);
  Order o;
  o.order_id = id;
  o.symbol = symbol;
  o.side = static_cast<Side>(side);
  o.type = static_cast<OrderType>(type);
  o.qty = qty;
  o.limit_price = type == 1 ? limit_price : 0.0;
  o.status = OrderStatus::New;
  o.strategy = strategy;
  o.reason = reason;
  o.created_ts = ts;
  o.updated_ts = ts;
  o.is_entry = is_entry;
  orders_.emplace(id, o);
  order_sequence_.push_back(id);
  return id;
}

bool OrderManager::mark_pending(const std::string& order_id, double ts) {
  auto it = orders_.find(order_id);
  if (it == orders_.end()) return false;
  if (it->second.status != OrderStatus::New) return false;
  it->second.status = OrderStatus::PendingSubmit;
  it->second.updated_ts = ts;
  return true;
}

bool OrderManager::mark_submitted(const std::string& order_id, double ts, const std::string& broker_order_id) {
  auto it = orders_.find(order_id);
  if (it == orders_.end()) return false;
  auto& o = it->second;
  if (o.status != OrderStatus::New && o.status != OrderStatus::PendingSubmit) return false;
  o.status = OrderStatus::Submitted;
  o.updated_ts = ts;
  if (!broker_order_id.empty()) o.reason = o.reason;  // broker id kept by adapter
  return true;
}

bool OrderManager::apply_fill(const std::string& order_id, double qty, double price, double commission, double fees,
                              double ts, const std::string& liquidity, const std::string& fill_id) {
  auto it = orders_.find(order_id);
  if (it == orders_.end()) return false;
  auto& o = it->second;
  if (is_terminal(o.status)) return false;
  if (!(qty > 0.0) || qty > o.remaining() + kEps) return false;
  if (!(price > 0.0) || !valid(price)) return false;
  qty = std::min(qty, o.remaining());
  const double new_filled = o.filled_qty + qty;
  o.avg_fill_price = (o.avg_fill_price * o.filled_qty + price * qty) / new_filled;
  o.filled_qty = new_filled;
  o.commission += commission;
  o.fees += fees;
  o.updated_ts = ts;
  o.status = (o.remaining() <= kEps) ? OrderStatus::Filled : OrderStatus::PartiallyFilled;
  total_commission_ += commission;
  total_reg_fees_ += fees;

  Fill f;
  f.fill_id = fill_id.empty() ? ("F-" + std::to_string(next_fill_num_++)) : fill_id;
  f.order_id = order_id;
  f.symbol = o.symbol;
  f.side = o.side;
  f.qty = qty;
  f.price = price;
  f.commission = commission;
  f.fees = fees;
  f.ts = ts;
  f.liquidity = liquidity;
  f.strategy = o.strategy;
  fills_.push_back(f);

  if (o.side == Side::Buy) {
    cash_ -= qty * price + commission + fees;
  } else {
    cash_ += qty * price - commission - fees;
  }
  apply_position_delta(o.symbol, o.side, qty, price, ts);
  return true;
}

void OrderManager::apply_position_delta(const std::string& symbol, Side side, double qty, double price, double ts) {
  (void)ts;
  auto& p = positions_[symbol];
  if (p.symbol.empty()) p.symbol = symbol;
  if (p.last_price <= 0.0) p.last_price = price;
  const double signed_qty = side == Side::Buy ? qty : -qty;
  if (std::fabs(p.qty) < kEps) {
    p.qty = signed_qty;
    p.avg_price = price;
    return;
  }
  const bool same_direction = (p.qty > 0.0 && signed_qty > 0.0) || (p.qty < 0.0 && signed_qty < 0.0);
  if (same_direction) {
    const double total = std::fabs(p.qty) + std::fabs(signed_qty);
    p.avg_price = (std::fabs(p.qty) * p.avg_price + std::fabs(signed_qty) * price) / total;
    p.qty += signed_qty;
    return;
  }
  const double closing = std::min(std::fabs(p.qty), std::fabs(signed_qty));
  const double realized = p.qty > 0.0 ? (price - p.avg_price) * closing : (p.avg_price - price) * closing;
  p.realized_pnl += realized;
  total_realized_ += realized;
  const double new_qty = p.qty + signed_qty;
  if (std::fabs(new_qty) < kEps) {
    p.qty = 0.0;
    p.avg_price = 0.0;
  } else if ((new_qty > 0.0) != (p.qty > 0.0)) {
    // Flipped from long to short or vice versa: the remainder opens at `price`.
    p.qty = new_qty;
    p.avg_price = price;
  } else {
    p.qty = new_qty;
  }
}

bool OrderManager::cancel(const std::string& order_id, double ts, const std::string& reason) {
  auto it = orders_.find(order_id);
  if (it == orders_.end()) return false;
  auto& o = it->second;
  if (is_terminal(o.status)) return false;
  o.status = OrderStatus::Canceled;
  o.updated_ts = ts;
  if (!reason.empty()) o.reject_reason = reason;
  return true;
}

bool OrderManager::reject(const std::string& order_id, double ts, const std::string& reason) {
  auto it = orders_.find(order_id);
  if (it == orders_.end()) return false;
  auto& o = it->second;
  if (is_terminal(o.status)) return false;
  o.status = OrderStatus::Rejected;
  o.updated_ts = ts;
  o.reject_reason = reason;
  return true;
}

bool OrderManager::expire(const std::string& order_id, double ts) {
  auto it = orders_.find(order_id);
  if (it == orders_.end()) return false;
  auto& o = it->second;
  if (is_terminal(o.status)) return false;
  o.status = OrderStatus::Expired;
  o.updated_ts = ts;
  return true;
}

const Order* OrderManager::get_order(const std::string& order_id) const {
  auto it = orders_.find(order_id);
  return it == orders_.end() ? nullptr : &it->second;
}

std::vector<Order> OrderManager::open_orders() const {
  std::vector<Order> out;
  for (const auto& id : order_sequence_) {
    const auto& o = orders_.at(id);
    if (!is_terminal(o.status)) out.push_back(o);
  }
  return out;
}

std::vector<Order> OrderManager::all_orders() const {
  std::vector<Order> out;
  out.reserve(order_sequence_.size());
  for (const auto& id : order_sequence_) out.push_back(orders_.at(id));
  return out;
}

double OrderManager::mark_to_market(const std::string& symbol, double price) {
  auto it = positions_.find(symbol);
  if (it == positions_.end() || !(price > 0.0)) return 0.0;
  it->second.last_price = price;
  return it->second.unrealized_pnl();
}

void OrderManager::mark_all(const std::unordered_map<std::string, double>& prices) {
  for (const auto& kv : prices) mark_to_market(kv.first, kv.second);
}

bool OrderManager::apply_split(const std::string& symbol, double ratio) {
  if (!(ratio > 0.0) || !valid(ratio)) return false;
  auto it = positions_.find(symbol);
  if (it == positions_.end() || std::fabs(it->second.qty) < kEps) return false;
  it->second.qty *= ratio;
  it->second.avg_price /= ratio;
  if (it->second.last_price > 0.0) it->second.last_price /= ratio;
  return true;
}

double OrderManager::credit_dividend(const std::string& symbol, double cash_per_share) {
  if (!valid(cash_per_share)) return 0.0;
  auto it = positions_.find(symbol);
  if (it == positions_.end() || std::fabs(it->second.qty) < kEps) return 0.0;
  const double amount = it->second.qty * cash_per_share;
  cash_ += amount;
  it->second.realized_pnl += amount;
  total_realized_ += amount;
  return amount;
}

double OrderManager::position_qty(const std::string& symbol) const {
  auto it = positions_.find(symbol);
  return it == positions_.end() ? 0.0 : it->second.qty;
}

Position OrderManager::position(const std::string& symbol) const {
  auto it = positions_.find(symbol);
  if (it != positions_.end()) return it->second;
  Position p;
  p.symbol = symbol;
  return p;
}

std::vector<Position> OrderManager::positions() const {
  std::vector<Position> out;
  for (const auto& kv : positions_) {
    if (std::fabs(kv.second.qty) > kEps) out.push_back(kv.second);
  }
  return out;
}

double OrderManager::positions_value() const {
  double total = 0.0;
  for (const auto& kv : positions_) total += kv.second.qty * kv.second.last_price;
  return total;
}

double OrderManager::gross_exposure() const {
  double total = 0.0;
  for (const auto& kv : positions_) total += std::fabs(kv.second.qty * kv.second.last_price);
  return total;
}

double OrderManager::net_exposure() const { return positions_value(); }

double OrderManager::total_realized_pnl() const { return total_realized_; }

double OrderManager::total_unrealized_pnl() const {
  double total = 0.0;
  for (const auto& kv : positions_) total += kv.second.unrealized_pnl();
  return total;
}

void OrderManager::reset() {
  orders_.clear();
  order_sequence_.clear();
  positions_.clear();
  fills_.clear();
  next_order_num_ = 1;
  next_fill_num_ = 1;
  cash_ = 0.0;
  total_realized_ = 0.0;
  total_commission_ = 0.0;
  total_reg_fees_ = 0.0;
}

}  // namespace etf
