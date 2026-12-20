#pragma once

#include <string>
#include <vector>

#include "etf/order_book.hpp"

namespace etf {

struct ExecutionPlan {
  double qty = 0.0;
  double limit_price = 0.0;
  double expected_avg_price = 0.0;
  double expected_cost_bps = 0.0;
  bool fully_fillable = false;
  std::vector<double> slice_prices;
};

struct PassiveFillCheck {
  bool filled = false;
  double qty = 0.0;
  double price = 0.0;
};

// Execution-side helpers shared by the simulated broker and live router.
// Given an order book, these functions decide limit prices, expected costs and
// slice sizes for large orders. All functions are stateless and deterministic.
class ExecutionEngine {
 public:
  // Price for an aggressive order that walks at most `max_levels` levels of
  // the book, capped at `max_slippage_bps` from the touch. For a Buy the limit
  // is the ask-side walk price plus `offset_bps`; for a Sell the bid-side walk
  // price minus `offset_bps`.
  ExecutionPlan plan_aggressive(const OrderBook& book, int side, double qty, double offset_bps = 0.0,
                                int max_levels = 10) const;

  // Passive limit price `offset_bps` inside the spread from the near touch
  // (join bid / improve by one tick when tick > 0).
  double passive_price(const OrderBook& book, int side, double offset_bps = 0.0, double tick = 0.01) const;

  // Split a parent quantity into child slices of at most `max_slice` shares.
  std::vector<double> slice_qty(double qty, double max_slice) const;

  // Whether a resting limit order would have been filled by a bar with the
  // given high/low. Conservative: a buy limit fills only if low <= limit, a
  // sell limit only if high >= limit.
  static bool bar_crosses_limit(int side, double limit_price, double bar_high, double bar_low);
};

}  // namespace etf
