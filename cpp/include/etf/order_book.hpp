#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace etf {

struct BookLevel {
  double price = 0.0;
  double size = 0.0;
  int orders = 0;
};

struct WalkResult {
  double filled_qty = 0.0;
  double avg_price = 0.0;
  double notional = 0.0;
  double worst_price = 0.0;
  double slippage_bps = 0.0;  // vs. mid at time of the walk
  bool fully_filled = false;
  std::vector<BookLevel> levels_consumed;
};

// L2 limit order book with price-time aggregation per level. Bids are kept in
// descending price order and asks in ascending order.
class OrderBook {
 public:
  explicit OrderBook(std::string symbol = "") : symbol_(std::move(symbol)) {}

  // Absolute size update: size == 0 removes the level.
  void set_level(bool is_bid, double price, double size, int orders = 1);
  void add_level(bool is_bid, double price, double size, int orders = 1);
  // Returns true if the level existed and was fully removed.
  bool remove_level(bool is_bid, double price);
  void clear();

  bool has_bid() const { return !bids_.empty(); }
  bool has_ask() const { return !asks_.empty(); }
  bool crossed() const;
  bool locked() const;

  double best_bid() const;
  double best_ask() const;
  double best_bid_size() const;
  double best_ask_size() const;
  double mid() const;
  double spread() const;
  double spread_bps() const;
  // Size-weighted microprice: (bid_size * ask + ask_size * bid) / (bid_size + ask_size).
  double microprice() const;
  // Order book imbalance in [-1, 1]: (bid_size - ask_size) / (bid_size + ask_size)
  // using top `levels` levels if requested.
  double imbalance(int levels = 1) const;
  double depth(bool is_bid, int levels = 1) const;
  std::vector<BookLevel> top_levels(bool is_bid, int levels) const;

  // Simulates sweeping `qty` against the opposite side of the book.
  WalkResult walk_the_book(bool is_bid_side_to_consume, double qty) const;
  // Simulates sweeping an aggressive order of `side` (Buy consumes asks).
  WalkResult simulate_aggressive(int side, double qty) const;

  const std::string& symbol() const { return symbol_; }
  uint64_t version() const { return version_; }

 private:
  std::string symbol_;
  // Both sides are stored with std::greater so that `?:` selects between them
  // uniformly. Bids iterate best-first from begin(); asks iterate best-first
  // from rbegin() (lowest price).
  using BookMap = std::map<double, BookLevel, std::greater<double>>;
  BookMap bids_;
  BookMap asks_;
  uint64_t version_ = 0;
};

}  // namespace etf
