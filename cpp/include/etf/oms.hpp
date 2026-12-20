#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "etf/types.hpp"

namespace etf {

struct Order {
  std::string order_id;
  std::string symbol;
  Side side = Side::Buy;
  OrderType type = OrderType::Limit;
  double qty = 0.0;
  double limit_price = 0.0;
  double filled_qty = 0.0;
  double avg_fill_price = 0.0;
  double commission = 0.0;
  double fees = 0.0;
  OrderStatus status = OrderStatus::New;
  std::string strategy;
  std::string reason;
  std::string reject_reason;
  double created_ts = 0.0;  // epoch seconds (UTC)
  double updated_ts = 0.0;
  bool is_entry = true;

  double remaining() const { return qty - filled_qty; }
  double notional_filled() const { return filled_qty * avg_fill_price; }
};

struct Fill {
  std::string fill_id;
  std::string order_id;
  std::string symbol;
  Side side = Side::Buy;
  double qty = 0.0;
  double price = 0.0;
  double commission = 0.0;
  double fees = 0.0;
  double ts = 0.0;
  std::string liquidity;  // "maker" / "taker"
  std::string strategy;
};

struct Position {
  std::string symbol;
  double qty = 0.0;         // signed
  double avg_price = 0.0;   // average entry price of the open position
  double realized_pnl = 0.0;
  double last_price = 0.0;
  double market_value() const { return qty * last_price; }
  double unrealized_pnl() const {
    if (qty == 0.0) return 0.0;
    return (last_price - avg_price) * qty;
  }
};

// Single-source-of-truth order and position state used by both the backtester
// (through the simulated broker) and the live/paper trading engine.
class OrderManager {
 public:
  // Creates a new order in New state and returns its id. If order_id is empty
  // an id is generated ("O-<counter>").
  std::string create_order(const std::string& symbol, int side, int type, double qty, double limit_price,
                           double ts, const std::string& strategy = "", const std::string& reason = "",
                           bool is_entry = true, const std::string& order_id = "");

  // New -> PendingSubmit -> Submitted
  bool mark_pending(const std::string& order_id, double ts);
  bool mark_submitted(const std::string& order_id, double ts, const std::string& broker_order_id = "");
  // Applies a (possibly partial) fill. Returns false if the order is unknown,
  // terminal, or the fill exceeds the remaining quantity.
  bool apply_fill(const std::string& order_id, double qty, double price, double commission, double fees,
                  double ts, const std::string& liquidity = "taker", const std::string& fill_id = "");
  bool cancel(const std::string& order_id, double ts, const std::string& reason = "");
  bool reject(const std::string& order_id, double ts, const std::string& reason);
  bool expire(const std::string& order_id, double ts);

  const Order* get_order(const std::string& order_id) const;
  std::vector<Order> open_orders() const;
  std::vector<Order> all_orders() const;
  std::vector<Fill> fills() const { return fills_; }

  // Marks positions to market and returns total unrealized PnL.
  double mark_to_market(const std::string& symbol, double price);
  void mark_all(const std::unordered_map<std::string, double>& prices);

  // Corporate-action accounting for positions held across an ex-date.
  // A split multiplies share quantity and divides average cost (and the last
  // mark) by `ratio`, leaving position value unchanged. Returns false if the
  // ratio is invalid or the position is flat/unknown.
  bool apply_split(const std::string& symbol, double ratio);
  // Credits a cash dividend on ex-date: cash += qty * cash_per_share (negative
  // qty owes the dividend). The amount is booked to realized PnL of the
  // position so total_pnl() stays consistent with equity. Returns the cash
  // amount credited (0 when flat/unknown).
  double credit_dividend(const std::string& symbol, double cash_per_share);

  double position_qty(const std::string& symbol) const;
  Position position(const std::string& symbol) const;
  std::vector<Position> positions() const;
  double gross_exposure() const;
  double net_exposure() const;
  double total_realized_pnl() const;
  double total_unrealized_pnl() const;
  double total_fees() const { return total_commission_ + total_reg_fees_; }
  double total_commission() const { return total_commission_; }
  double total_reg_fees() const { return total_reg_fees_; }
  double cash() const { return cash_; }
  double equity() const { return cash_ + positions_value(); }
  double positions_value() const;
  double total_pnl() const { return total_realized_pnl() + total_unrealized_pnl() - total_fees(); }

  void set_cash(double cash) { cash_ = cash; }
  void reset();

 private:
  void apply_position_delta(const std::string& symbol, Side side, double qty, double price, double ts);

  std::unordered_map<std::string, Order> orders_;
  std::vector<std::string> order_sequence_;
  std::unordered_map<std::string, Position> positions_;
  std::vector<Fill> fills_;
  uint64_t next_order_num_ = 1;
  uint64_t next_fill_num_ = 1;
  double cash_ = 0.0;
  double total_realized_ = 0.0;
  double total_commission_ = 0.0;
  double total_reg_fees_ = 0.0;
};

}  // namespace etf
