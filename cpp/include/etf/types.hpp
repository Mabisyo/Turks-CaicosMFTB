#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>

namespace etf {

constexpr double NaN = std::numeric_limits<double>::quiet_NaN();

enum class Side : int { Buy = 0, Sell = 1 };

enum class OrderType : int { Market = 0, Limit = 1 };

enum class OrderStatus : int {
  New = 0,
  PendingSubmit = 1,
  Submitted = 2,
  PartiallyFilled = 3,
  Filled = 4,
  Canceled = 5,
  Rejected = 6,
  Expired = 7
};

inline std::string to_string(Side s) { return s == Side::Buy ? "BUY" : "SELL"; }
inline std::string to_string(OrderType t) { return t == OrderType::Market ? "MARKET" : "LIMIT"; }

inline std::string to_string(OrderStatus s) {
  switch (s) {
    case OrderStatus::New: return "NEW";
    case OrderStatus::PendingSubmit: return "PENDING_SUBMIT";
    case OrderStatus::Submitted: return "SUBMITTED";
    case OrderStatus::PartiallyFilled: return "PARTIALLY_FILLED";
    case OrderStatus::Filled: return "FILLED";
    case OrderStatus::Canceled: return "CANCELED";
    case OrderStatus::Rejected: return "REJECTED";
    case OrderStatus::Expired: return "EXPIRED";
  }
  return "UNKNOWN";
}

inline bool is_terminal(OrderStatus s) {
  return s == OrderStatus::Filled || s == OrderStatus::Canceled || s == OrderStatus::Rejected ||
         s == OrderStatus::Expired;
}

}  // namespace etf
