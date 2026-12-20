#include "etf/execution.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "etf/types.hpp"

namespace etf {

ExecutionPlan ExecutionEngine::plan_aggressive(const OrderBook& book, int side, double qty, double offset_bps,
                                               int max_levels) const {
  ExecutionPlan plan;
  if (qty <= 0.0 || max_levels <= 0) return plan;
  if (side != 0 && side != 1) throw std::invalid_argument("side must be 0 (Buy) or 1 (Sell)");
  const bool is_buy = side == 0;
  const auto levels = book.top_levels(!is_buy, max_levels);  // Buy consumes asks (is_bid=false)
  const double reference = book.mid();
  double remaining = qty, notional = 0.0, worst = 0.0;
  bool any = false;
  for (const auto& lvl : levels) {
    if (remaining <= 0.0) break;
    const double take = std::min(remaining, lvl.size);
    if (take <= 0.0) continue;
    plan.slice_prices.push_back(lvl.price);
    notional += take * lvl.price;
    worst = lvl.price;
    remaining -= take;
    plan.qty += take;
    any = true;
  }
  if (!any) return plan;
  plan.expected_avg_price = notional / plan.qty;
  plan.fully_fillable = remaining <= 1e-9;
  const double adj = offset_bps / 10000.0;
  plan.limit_price = is_buy ? worst * (1.0 + adj) : worst * (1.0 - adj);
  if (std::isfinite(reference) && reference > 0.0) {
    const double diff = is_buy ? (plan.expected_avg_price - reference) : (reference - plan.expected_avg_price);
    plan.expected_cost_bps = diff / reference * 10000.0 + std::max(0.0, offset_bps);
  }
  return plan;
}

double ExecutionEngine::passive_price(const OrderBook& book, int side, double offset_bps, double tick) const {
  if (!book.has_bid() || !book.has_ask()) return NaN;
  const double mid = book.mid();
  const double shift = std::max(0.0, offset_bps) / 10000.0 * mid;
  double price;
  if (side == 0) {  // Buy: join/improve the bid, never cross the ask.
    price = std::min(book.best_bid() + shift, book.best_ask() - std::max(tick, 0.0));
    price = std::max(price, book.best_bid());
    if (tick > 0.0) price = std::floor(price / tick + 1e-6) * tick;
    price = std::min(price, book.best_ask() - (tick > 0.0 ? tick : 0.0));
    if (price <= 0.0) return NaN;
  } else {  // Sell: join/improve the ask, never cross the bid.
    price = std::max(book.best_ask() - shift, book.best_bid() + std::max(tick, 0.0));
    price = std::min(price, book.best_ask());
    if (tick > 0.0) price = std::ceil(price / tick - 1e-6) * tick;
    price = std::max(price, book.best_bid() + (tick > 0.0 ? tick : 0.0));
  }
  return price;
}

std::vector<double> ExecutionEngine::slice_qty(double qty, double max_slice) const {
  std::vector<double> out;
  if (qty <= 0.0) return out;
  if (max_slice <= 0.0) {
    out.push_back(qty);
    return out;
  }
  double remaining = qty;
  while (remaining > 1e-9) {
    const double s = std::min(remaining, max_slice);
    out.push_back(s);
    remaining -= s;
  }
  return out;
}

bool ExecutionEngine::bar_crosses_limit(int side, double limit_price, double bar_high, double bar_low) {
  if (!(limit_price > 0.0)) return false;
  return side == 0 ? (bar_low <= limit_price) : (bar_high >= limit_price);
}

}  // namespace etf
