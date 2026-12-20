#include "etf/order_book.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "etf/types.hpp"

namespace etf {

void OrderBook::set_level(bool is_bid, double price, double size, int orders) {
  if (price <= 0.0 || !std::isfinite(price)) throw std::invalid_argument("price must be positive");
  auto& book = is_bid ? bids_ : asks_;
  if (size <= 0.0) {
    book.erase(price);
  } else {
    book[price] = BookLevel{price, size, std::max(1, orders)};
  }
  ++version_;
}

void OrderBook::add_level(bool is_bid, double price, double size, int orders) {
  if (price <= 0.0 || size <= 0.0) return;
  auto& book = is_bid ? bids_ : asks_;
  auto it = book.find(price);
  if (it == book.end()) {
    book[price] = BookLevel{price, size, std::max(1, orders)};
  } else {
    it->second.size += size;
    it->second.orders += std::max(1, orders);
  }
  ++version_;
}

bool OrderBook::remove_level(bool is_bid, double price) {
  auto& book = is_bid ? bids_ : asks_;
  const bool removed = book.erase(price) > 0;
  if (removed) ++version_;
  return removed;
}

void OrderBook::clear() {
  bids_.clear();
  asks_.clear();
  ++version_;
}

bool OrderBook::crossed() const {
  // Strictly crossed (bid > ask). A locked book (bid == ask) is reported by
  // locked() and is not considered crossed.
  return has_bid() && has_ask() && bids_.begin()->first > asks_.rbegin()->first + 1e-12;
}

bool OrderBook::locked() const {
  return has_bid() && has_ask() && std::fabs(bids_.begin()->first - asks_.rbegin()->first) < 1e-12;
}

double OrderBook::best_bid() const { return has_bid() ? bids_.begin()->first : NaN; }
double OrderBook::best_ask() const { return has_ask() ? asks_.rbegin()->first : NaN; }
double OrderBook::best_bid_size() const { return has_bid() ? bids_.begin()->second.size : 0.0; }
double OrderBook::best_ask_size() const { return has_ask() ? asks_.rbegin()->second.size : 0.0; }

double OrderBook::mid() const {
  if (!has_bid() || !has_ask()) return NaN;
  return 0.5 * (best_bid() + best_ask());
}

double OrderBook::spread() const {
  if (!has_bid() || !has_ask()) return NaN;
  return best_ask() - best_bid();
}

double OrderBook::spread_bps() const {
  if (!has_bid() || !has_ask()) return NaN;
  const double m = mid();
  if (m <= 0.0) return NaN;
  return spread() / m * 10000.0;
}

double OrderBook::microprice() const {
  if (!has_bid() || !has_ask()) return NaN;
  const double bs = best_bid_size(), as = best_ask_size();
  if (bs + as <= 0.0) return mid();
  return (bs * best_ask() + as * best_bid()) / (bs + as);
}

double OrderBook::depth(bool is_bid, int levels) const {
  if (levels <= 0) return 0.0;
  const auto& book = is_bid ? bids_ : asks_;
  double total = 0.0;
  int i = 0;
  if (is_bid) {
    for (const auto& kv : book) {
      if (i++ >= levels) break;
      total += kv.second.size;
    }
  } else {
    // Asks are stored descending; iterate in reverse so best (lowest) comes first.
    for (auto it = book.rbegin(); it != book.rend(); ++it) {
      if (i++ >= levels) break;
      total += it->second.size;
    }
  }
  return total;
}

double OrderBook::imbalance(int levels) const {
  if (!has_bid() || !has_ask()) return 0.0;
  const double b = depth(true, levels), a = depth(false, levels);
  if (b + a <= 0.0) return 0.0;
  return (b - a) / (b + a);
}

std::vector<BookLevel> OrderBook::top_levels(bool is_bid, int levels) const {
  const auto& book = is_bid ? bids_ : asks_;
  std::vector<BookLevel> out;
  if (levels <= 0) return out;
  out.reserve(static_cast<std::size_t>(levels));
  if (is_bid) {
    for (const auto& kv : book) {
      if (static_cast<int>(out.size()) >= levels) break;
      out.push_back(kv.second);
    }
  } else {
    for (auto it = book.rbegin(); it != book.rend(); ++it) {
      if (static_cast<int>(out.size()) >= levels) break;
      out.push_back(it->second);
    }
  }
  return out;
}

WalkResult OrderBook::walk_the_book(bool is_bid_side_to_consume, double qty) const {
  WalkResult res;
  if (qty <= 0.0) return res;
  const auto& book = is_bid_side_to_consume ? bids_ : asks_;
  const double reference = mid();
  double remaining = qty;
  double notional = 0.0;
  double worst = 0.0;
  auto consume = [&](const BookLevel& lvl) {
    if (remaining <= 0.0) return;
    const double take = std::min(remaining, lvl.size);
    if (take <= 0.0) return;
    res.levels_consumed.push_back(BookLevel{lvl.price, take, lvl.orders});
    notional += take * lvl.price;
    worst = lvl.price;
    remaining -= take;
    res.filled_qty += take;
  };
  if (is_bid_side_to_consume) {
    for (const auto& kv : book) {
      if (remaining <= 0.0) break;
      consume(kv.second);
    }
  } else {
    for (auto it = book.rbegin(); it != book.rend(); ++it) {
      if (remaining <= 0.0) break;
      consume(it->second);
    }
  }
  res.notional = notional;
  if (res.filled_qty > 0.0) {
    res.avg_price = notional / res.filled_qty;
    res.worst_price = worst;
    if (std::isfinite(reference) && reference > 0.0) {
      // Positive slippage = worse than mid for the aggressor.
      const double diff = is_bid_side_to_consume ? (reference - res.avg_price) : (res.avg_price - reference);
      res.slippage_bps = diff / reference * 10000.0;
    }
  }
  res.fully_filled = remaining <= 1e-9;
  return res;
}

WalkResult OrderBook::simulate_aggressive(int side, double qty) const {
  return walk_the_book(side == static_cast<int>(Side::Sell), qty);
}

}  // namespace etf
