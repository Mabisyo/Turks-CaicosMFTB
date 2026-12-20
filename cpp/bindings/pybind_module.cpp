#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "etf/execution.hpp"
#include "etf/indicators.hpp"
#include "etf/oms.hpp"
#include "etf/order_book.hpp"
#include "etf/risk.hpp"
#include "etf/stats.hpp"
#include "etf/stochastic.hpp"
#include "etf/types.hpp"

namespace py = pybind11;
using namespace etf;

PYBIND11_MODULE(etf_core, m) {
  m.doc() = "C++17 core for the ETF trading system: indicators, statistics, stochastic control, "
            "order book, risk checks, OMS and execution.";

  // ---------------------------------------------------------------- indicators
  m.def("sma", &sma, py::arg("x"), py::arg("n"));
  m.def("rolling_mean", &rolling_mean, py::arg("x"), py::arg("n"));
  m.def("rolling_sum", &rolling_sum, py::arg("x"), py::arg("n"));
  m.def("rolling_std", &rolling_std, py::arg("x"), py::arg("n"), py::arg("ddof") = 0);
  m.def("rolling_max", &rolling_max, py::arg("x"), py::arg("n"));
  m.def("rolling_min", &rolling_min, py::arg("x"), py::arg("n"));
  m.def("rolling_zscore", &rolling_zscore, py::arg("x"), py::arg("n"), py::arg("ddof") = 0);
  m.def("ema", &ema, py::arg("x"), py::arg("n"));
  m.def("ewm_mean", &ewm_mean, py::arg("x"), py::arg("alpha"));
  m.def("rsi", &rsi, py::arg("x"), py::arg("n") = 14);
  m.def(
      "macd",
      [](const std::vector<double>& x, int fast, int slow, int signal) {
        auto r = macd(x, fast, slow, signal);
        return py::make_tuple(r.macd, r.signal, r.hist);
      },
      py::arg("x"), py::arg("fast") = 12, py::arg("slow") = 26, py::arg("signal") = 9);
  m.def(
      "bollinger",
      [](const std::vector<double>& x, int n, double k) {
        auto r = bollinger(x, n, k);
        return py::make_tuple(r.mid, r.upper, r.lower, r.percent_b, r.bandwidth);
      },
      py::arg("x"), py::arg("n") = 20, py::arg("k") = 2.0);
  m.def("rolling_vwap", &rolling_vwap, py::arg("price"), py::arg("volume"), py::arg("n"));
  m.def("session_vwap", &session_vwap, py::arg("price"), py::arg("volume"), py::arg("reset_flags"));
  m.def("log_returns", &log_returns, py::arg("price"));
  m.def("realized_vol", &realized_vol, py::arg("log_ret"), py::arg("n"), py::arg("periods_per_year"),
        py::arg("ddof") = 1);
  m.def("volume_ratio", &volume_ratio, py::arg("volume"), py::arg("n"));
  m.def("rolling_corr", &rolling_corr, py::arg("x"), py::arg("y"), py::arg("n"));
  m.def("rolling_ols_slope", &rolling_ols_slope, py::arg("y"), py::arg("x"), py::arg("n"));
  m.def("rolling_quantile", &rolling_quantile, py::arg("x"), py::arg("n"), py::arg("q"));

  // --------------------------------------------------------------------- stats
  py::class_<OlsResult>(m, "OlsResult")
      .def_readonly("slope", &OlsResult::slope)
      .def_readonly("intercept", &OlsResult::intercept)
      .def_readonly("r2", &OlsResult::r2)
      .def_readonly("residual_std", &OlsResult::residual_std)
      .def_readonly("n", &OlsResult::n);
  m.def("ols", &ols, py::arg("y"), py::arg("x"));
  py::class_<AdfResult>(m, "AdfResult")
      .def_readonly("statistic", &AdfResult::statistic)
      .def_readonly("critical_5pct", &AdfResult::critical_5pct)
      .def_readonly("stationary_5pct", &AdfResult::stationary_5pct)
      .def_readonly("lags", &AdfResult::lags)
      .def_readonly("n", &AdfResult::n);
  m.def("adf_test", &adf_test, py::arg("series"), py::arg("lags") = 0);
  py::class_<OUParams>(m, "OUParams")
      .def_readonly("theta", &OUParams::theta)
      .def_readonly("mu", &OUParams::mu)
      .def_readonly("sigma", &OUParams::sigma)
      .def_readonly("sigma_eq", &OUParams::sigma_eq)
      .def_readonly("half_life", &OUParams::half_life)
      .def_readonly("r2", &OUParams::r2)
      .def_readonly("valid", &OUParams::valid);
  m.def("calibrate_ou", &calibrate_ou, py::arg("x"), py::arg("dt") = 1.0);
  py::class_<CointegrationResult>(m, "CointegrationResult")
      .def_readonly("hedge_ratio", &CointegrationResult::hedge_ratio)
      .def_readonly("intercept", &CointegrationResult::intercept)
      .def_readonly("adf_stat", &CointegrationResult::adf_stat)
      .def_readonly("critical_5pct", &CointegrationResult::critical_5pct)
      .def_readonly("cointegrated_5pct", &CointegrationResult::cointegrated_5pct)
      .def_readonly("half_life", &CointegrationResult::half_life);
  m.def("cointegration_test", &cointegration_test, py::arg("y"), py::arg("x"), py::arg("lags") = 0);
  py::class_<KalmanHedgeResult>(m, "KalmanHedgeResult")
      .def_readonly("beta", &KalmanHedgeResult::beta)
      .def_readonly("intercept", &KalmanHedgeResult::intercept)
      .def_readonly("spread", &KalmanHedgeResult::spread);
  m.def("kalman_hedge_ratio", &kalman_hedge_ratio, py::arg("y"), py::arg("x"), py::arg("delta") = 1e-4,
        py::arg("ve") = 1e-3, py::arg("initial_beta") = 1.0);
  m.def("hurst_exponent", &hurst_exponent, py::arg("x"), py::arg("max_lag") = 20);
  m.def("sharpe_ratio", &sharpe_ratio, py::arg("returns"), py::arg("periods_per_year"));
  m.def("max_drawdown", &max_drawdown, py::arg("equity"));
  m.def("sortino_ratio", &sortino_ratio, py::arg("returns"), py::arg("periods_per_year"));

  // ---------------------------------------------------------------- stochastic
  py::class_<OUThresholds>(m, "OUThresholds")
      .def_readonly("entry", &OUThresholds::entry)
      .def_readonly("take_profit", &OUThresholds::take_profit)
      .def_readonly("stop_loss", &OUThresholds::stop_loss)
      .def_readonly("win_prob", &OUThresholds::win_prob)
      .def_readonly("expected_time", &OUThresholds::expected_time)
      .def_readonly("expected_payoff", &OUThresholds::expected_payoff)
      .def_readonly("expected_rate", &OUThresholds::expected_rate)
      .def_readonly("valid", &OUThresholds::valid);
  m.def("ou_optimal_thresholds", &ou_optimal_thresholds, py::arg("theta"), py::arg("cost_z"),
        py::arg("max_entry") = 4.0, py::arg("min_entry") = 0.25, py::arg("stop_width") = 2.0);
  m.def("ou_expected_exit_time", &ou_expected_exit_time, py::arg("z0"), py::arg("lower"), py::arg("upper"),
        py::arg("theta"));
  m.def("ou_prob_hit_upper", &ou_prob_hit_upper, py::arg("z0"), py::arg("lower"), py::arg("upper"));
  py::class_<ASQuote>(m, "ASQuote")
      .def_readonly("reservation_price", &ASQuote::reservation_price)
      .def_readonly("optimal_spread", &ASQuote::optimal_spread)
      .def_readonly("bid", &ASQuote::bid)
      .def_readonly("ask", &ASQuote::ask)
      .def_readonly("half_spread", &ASQuote::half_spread)
      .def_readonly("inventory_skew", &ASQuote::inventory_skew);
  m.def("avellaneda_stoikov", &avellaneda_stoikov, py::arg("s"), py::arg("q"), py::arg("gamma"),
        py::arg("kappa"), py::arg("sigma"), py::arg("tau"));
  py::class_<HjbResult>(m, "HjbResult")
      .def_readonly("q_max", &HjbResult::q_max)
      .def_readonly("n_steps", &HjbResult::n_steps)
      .def_readonly("dt", &HjbResult::dt)
      .def_readonly("gamma", &HjbResult::gamma)
      .def_readonly("sigma", &HjbResult::sigma)
      .def_readonly("A", &HjbResult::A)
      .def_readonly("kappa", &HjbResult::kappa)
      .def_readonly("horizon", &HjbResult::horizon)
      .def_readonly("h", &HjbResult::h);
  m.def("hjb_solve", &hjb_solve, py::arg("gamma"), py::arg("sigma"), py::arg("A"), py::arg("kappa"),
        py::arg("horizon"), py::arg("q_max"), py::arg("n_steps"));
  py::class_<HjbQuote>(m, "HjbQuote")
      .def_readonly("bid_offset", &HjbQuote::bid_offset)
      .def_readonly("ask_offset", &HjbQuote::ask_offset)
      .def_readonly("reservation_price", &HjbQuote::reservation_price)
      .def_readonly("bid", &HjbQuote::bid)
      .def_readonly("ask", &HjbQuote::ask);
  m.def("hjb_quotes", &hjb_quotes, py::arg("s"), py::arg("q"), py::arg("remaining_time"), py::arg("solution"));
  m.def("hjb_inventory_target", &hjb_inventory_target, py::arg("raw_target"), py::arg("current_qty"),
        py::arg("max_qty"), py::arg("gamma"), py::arg("sigma"), py::arg("horizon"), py::arg("A"),
        py::arg("kappa"), py::arg("q_max"));
  m.def("cap_to_participation", &cap_to_participation, py::arg("desired_qty"), py::arg("adv"),
        py::arg("max_participation"));

  // ----------------------------------------------------------------- order book
  py::class_<BookLevel>(m, "BookLevel")
      .def_readonly("price", &BookLevel::price)
      .def_readonly("size", &BookLevel::size)
      .def_readonly("orders", &BookLevel::orders);
  py::class_<WalkResult>(m, "WalkResult")
      .def_readonly("filled_qty", &WalkResult::filled_qty)
      .def_readonly("avg_price", &WalkResult::avg_price)
      .def_readonly("notional", &WalkResult::notional)
      .def_readonly("worst_price", &WalkResult::worst_price)
      .def_readonly("slippage_bps", &WalkResult::slippage_bps)
      .def_readonly("fully_filled", &WalkResult::fully_filled);
  py::class_<OrderBook>(m, "OrderBook")
      .def(py::init<std::string>(), py::arg("symbol") = "")
      .def("set_level", &OrderBook::set_level, py::arg("is_bid"), py::arg("price"), py::arg("size"),
           py::arg("orders") = 1)
      .def("add_level", &OrderBook::add_level, py::arg("is_bid"), py::arg("price"), py::arg("size"),
           py::arg("orders") = 1)
      .def("remove_level", &OrderBook::remove_level, py::arg("is_bid"), py::arg("price"))
      .def("clear", &OrderBook::clear)
      .def("has_bid", &OrderBook::has_bid)
      .def("has_ask", &OrderBook::has_ask)
      .def("crossed", &OrderBook::crossed)
      .def("locked", &OrderBook::locked)
      .def("best_bid", &OrderBook::best_bid)
      .def("best_ask", &OrderBook::best_ask)
      .def("best_bid_size", &OrderBook::best_bid_size)
      .def("best_ask_size", &OrderBook::best_ask_size)
      .def("mid", &OrderBook::mid)
      .def("spread", &OrderBook::spread)
      .def("spread_bps", &OrderBook::spread_bps)
      .def("microprice", &OrderBook::microprice)
      .def("imbalance", &OrderBook::imbalance, py::arg("levels") = 1)
      .def("depth", &OrderBook::depth, py::arg("is_bid"), py::arg("levels") = 1)
      .def("top_levels", &OrderBook::top_levels, py::arg("is_bid"), py::arg("levels"))
      .def("walk_the_book", &OrderBook::walk_the_book, py::arg("is_bid_side_to_consume"), py::arg("qty"))
      .def("simulate_aggressive", &OrderBook::simulate_aggressive, py::arg("side"), py::arg("qty"))
      .def("symbol", &OrderBook::symbol)
      .def("version", &OrderBook::version)
      .def("__repr__", [](const OrderBook& b) {
        return "OrderBook(" + b.symbol() + ", bid=" + std::to_string(b.best_bid()) +
               ", ask=" + std::to_string(b.best_ask()) + ")";
      });

  // ----------------------------------------------------------------------- risk
  py::class_<RiskLimits>(m, "RiskLimits")
      .def(py::init<>())
      .def_readwrite("max_shares_per_symbol", &RiskLimits::max_shares_per_symbol)
      .def_readwrite("max_notional_per_symbol", &RiskLimits::max_notional_per_symbol)
      .def_readwrite("max_gross_exposure", &RiskLimits::max_gross_exposure)
      .def_readwrite("max_net_exposure", &RiskLimits::max_net_exposure)
      .def_readwrite("max_order_shares", &RiskLimits::max_order_shares)
      .def_readwrite("max_order_notional", &RiskLimits::max_order_notional)
      .def_readwrite("max_orders_per_minute", &RiskLimits::max_orders_per_minute)
      .def_readwrite("max_sector_exposure", &RiskLimits::max_sector_exposure)
      .def_readwrite("max_correlated_group_exposure", &RiskLimits::max_correlated_group_exposure)
      .def_readwrite("max_participation_pct_adv", &RiskLimits::max_participation_pct_adv)
      .def_readwrite("fat_finger_price_band_pct", &RiskLimits::fat_finger_price_band_pct)
      .def_readwrite("max_spread_bps", &RiskLimits::max_spread_bps)
      .def_readwrite("max_quote_age_sec", &RiskLimits::max_quote_age_sec)
      .def_readwrite("min_price", &RiskLimits::min_price)
      .def_readwrite("max_price", &RiskLimits::max_price)
      .def_readwrite("duplicate_window_sec", &RiskLimits::duplicate_window_sec)
      .def_readwrite("allow_short_selling", &RiskLimits::allow_short_selling)
      .def_readwrite("cash_account", &RiskLimits::cash_account)
      .def_readwrite("cash_settlement_buffer", &RiskLimits::cash_settlement_buffer)
      .def_readwrite("stress_size_factor", &RiskLimits::stress_size_factor)
      .def_readwrite("new_entries_allowed", &RiskLimits::new_entries_allowed)
      .def_readwrite("daily_loss_limit", &RiskLimits::daily_loss_limit)
      .def_readwrite("weekly_loss_limit", &RiskLimits::weekly_loss_limit)
      .def_readwrite("max_drawdown_limit", &RiskLimits::max_drawdown_limit);
  py::class_<AccountView>(m, "AccountView")
      .def(py::init<>())
      .def_readwrite("equity", &AccountView::equity)
      .def_readwrite("cash", &AccountView::cash)
      .def_readwrite("settled_cash", &AccountView::settled_cash)
      .def_readwrite("buying_power", &AccountView::buying_power)
      .def_readwrite("gross_exposure", &AccountView::gross_exposure)
      .def_readwrite("net_exposure", &AccountView::net_exposure)
      .def_readwrite("shorting_enabled", &AccountView::shorting_enabled)
      .def_readwrite("borrow_available", &AccountView::borrow_available)
      .def_readwrite("borrow_qty", &AccountView::borrow_qty);
  py::class_<MarketView>(m, "MarketView")
      .def(py::init<>())
      .def_readwrite("last_price", &MarketView::last_price)
      .def_readwrite("best_bid", &MarketView::best_bid)
      .def_readwrite("best_ask", &MarketView::best_ask)
      .def_readwrite("adv", &MarketView::adv)
      .def_readwrite("quote_age_sec", &MarketView::quote_age_sec)
      .def_readwrite("halted", &MarketView::halted)
      .def_readwrite("market_halted", &MarketView::market_halted)
      .def_readwrite("event_blackout", &MarketView::event_blackout)
      .def_readwrite("spread_check_required", &MarketView::spread_check_required)
      .def_readwrite("sector_exposure_after", &MarketView::sector_exposure_after)
      .def_readwrite("group_exposure_after", &MarketView::group_exposure_after)
      .def_readwrite("symbol_position_qty", &MarketView::symbol_position_qty)
      .def_readwrite("symbol_position_notional", &MarketView::symbol_position_notional)
      .def_readwrite("symbol_avg_price", &MarketView::symbol_avg_price);
  py::class_<OrderCheckRequest>(m, "OrderCheckRequest")
      .def(py::init<>())
      .def_readwrite("order_id", &OrderCheckRequest::order_id)
      .def_readwrite("symbol", &OrderCheckRequest::symbol)
      .def_readwrite("side", &OrderCheckRequest::side)
      .def_readwrite("qty", &OrderCheckRequest::qty)
      .def_readwrite("order_type", &OrderCheckRequest::order_type)
      .def_readwrite("limit_price", &OrderCheckRequest::limit_price)
      .def_readwrite("is_entry", &OrderCheckRequest::is_entry)
      .def_readwrite("flatten_mode", &OrderCheckRequest::flatten_mode)
      .def_readwrite("now_sec", &OrderCheckRequest::now_sec);
  py::class_<PreTradeResult>(m, "PreTradeResult")
      .def_readonly("approved", &PreTradeResult::approved)
      .def_readonly("adjusted_qty", &PreTradeResult::adjusted_qty)
      .def_readonly("violations", &PreTradeResult::violations)
      .def_readonly("adjustments", &PreTradeResult::adjustments)
      .def_readonly("notional", &PreTradeResult::notional)
      .def_readonly("order_score", &PreTradeResult::order_score);
  py::class_<RiskEngine>(m, "RiskEngine")
      .def(py::init<>())
      .def(py::init<const RiskLimits&>(), py::arg("limits"))
      .def("set_limits", &RiskEngine::set_limits, py::arg("limits"))
      .def("limits", &RiskEngine::limits, py::return_value_policy::reference_internal)
      .def("set_kill_switch", &RiskEngine::set_kill_switch, py::arg("active"), py::arg("reason") = "")
      .def("kill_switch_active", &RiskEngine::kill_switch_active)
      .def("kill_switch_reason", &RiskEngine::kill_switch_reason)
      .def("check", &RiskEngine::check, py::arg("req"), py::arg("account"), py::arg("market"))
      .def("record_order", &RiskEngine::record_order, py::arg("symbol"), py::arg("side"), py::arg("qty"),
           py::arg("price"), py::arg("now_sec"))
      .def("reset_rate_limiter", &RiskEngine::reset_rate_limiter)
      .def("orders_in_last_minute", &RiskEngine::orders_in_last_minute, py::arg("now_sec"));

  // ------------------------------------------------------------------------ oms
  py::enum_<Side>(m, "Side").value("Buy", Side::Buy).value("Sell", Side::Sell);
  py::enum_<OrderType>(m, "OrderType").value("Market", OrderType::Market).value("Limit", OrderType::Limit);
  py::enum_<OrderStatus>(m, "OrderStatus")
      .value("New", OrderStatus::New)
      .value("PendingSubmit", OrderStatus::PendingSubmit)
      .value("Submitted", OrderStatus::Submitted)
      .value("PartiallyFilled", OrderStatus::PartiallyFilled)
      .value("Filled", OrderStatus::Filled)
      .value("Canceled", OrderStatus::Canceled)
      .value("Rejected", OrderStatus::Rejected)
      .value("Expired", OrderStatus::Expired);
  m.def("status_to_string", [](OrderStatus s) { return to_string(s); });
  py::class_<Order>(m, "Order")
      .def_readonly("order_id", &Order::order_id)
      .def_readonly("symbol", &Order::symbol)
      .def_readonly("side", &Order::side)
      .def_readonly("type", &Order::type)
      .def_readonly("qty", &Order::qty)
      .def_readonly("limit_price", &Order::limit_price)
      .def_readonly("filled_qty", &Order::filled_qty)
      .def_readonly("avg_fill_price", &Order::avg_fill_price)
      .def_readonly("commission", &Order::commission)
      .def_readonly("fees", &Order::fees)
      .def_readonly("status", &Order::status)
      .def_readonly("strategy", &Order::strategy)
      .def_readonly("reason", &Order::reason)
      .def_readonly("reject_reason", &Order::reject_reason)
      .def_readonly("created_ts", &Order::created_ts)
      .def_readonly("updated_ts", &Order::updated_ts)
      .def_readonly("is_entry", &Order::is_entry)
      .def("remaining", &Order::remaining)
      .def("notional_filled", &Order::notional_filled);
  py::class_<Fill>(m, "Fill")
      .def_readonly("fill_id", &Fill::fill_id)
      .def_readonly("order_id", &Fill::order_id)
      .def_readonly("symbol", &Fill::symbol)
      .def_readonly("side", &Fill::side)
      .def_readonly("qty", &Fill::qty)
      .def_readonly("price", &Fill::price)
      .def_readonly("commission", &Fill::commission)
      .def_readonly("fees", &Fill::fees)
      .def_readonly("ts", &Fill::ts)
      .def_readonly("liquidity", &Fill::liquidity)
      .def_readonly("strategy", &Fill::strategy);
  py::class_<Position>(m, "Position")
      .def_readonly("symbol", &Position::symbol)
      .def_readonly("qty", &Position::qty)
      .def_readonly("avg_price", &Position::avg_price)
      .def_readonly("realized_pnl", &Position::realized_pnl)
      .def_readonly("last_price", &Position::last_price)
      .def("market_value", &Position::market_value)
      .def("unrealized_pnl", &Position::unrealized_pnl);
  py::class_<OrderManager>(m, "OrderManager")
      .def(py::init<>())
      .def("create_order", &OrderManager::create_order, py::arg("symbol"), py::arg("side"), py::arg("type"),
           py::arg("qty"), py::arg("limit_price"), py::arg("ts"), py::arg("strategy") = "",
           py::arg("reason") = "", py::arg("is_entry") = true, py::arg("order_id") = "")
      .def("mark_pending", &OrderManager::mark_pending, py::arg("order_id"), py::arg("ts"))
      .def("mark_submitted", &OrderManager::mark_submitted, py::arg("order_id"), py::arg("ts"),
           py::arg("broker_order_id") = "")
      .def("apply_fill", &OrderManager::apply_fill, py::arg("order_id"), py::arg("qty"), py::arg("price"),
           py::arg("commission"), py::arg("fees"), py::arg("ts"), py::arg("liquidity") = "taker",
           py::arg("fill_id") = "")
      .def("cancel", &OrderManager::cancel, py::arg("order_id"), py::arg("ts"), py::arg("reason") = "")
      .def("reject", &OrderManager::reject, py::arg("order_id"), py::arg("ts"), py::arg("reason"))
      .def("expire", &OrderManager::expire, py::arg("order_id"), py::arg("ts"))
      .def("get_order", &OrderManager::get_order, py::arg("order_id"), py::return_value_policy::reference_internal)
      .def("open_orders", &OrderManager::open_orders)
      .def("all_orders", &OrderManager::all_orders)
      .def("fills", &OrderManager::fills)
      .def("mark_to_market", &OrderManager::mark_to_market, py::arg("symbol"), py::arg("price"))
      .def("mark_all", &OrderManager::mark_all, py::arg("prices"))
       .def("apply_split", &OrderManager::apply_split, py::arg("symbol"), py::arg("ratio"))
       .def("credit_dividend", &OrderManager::credit_dividend, py::arg("symbol"), py::arg("cash_per_share"))
      .def("position_qty", &OrderManager::position_qty, py::arg("symbol"))
      .def("position", &OrderManager::position, py::arg("symbol"))
      .def("positions", &OrderManager::positions)
      .def("gross_exposure", &OrderManager::gross_exposure)
      .def("net_exposure", &OrderManager::net_exposure)
      .def("total_realized_pnl", &OrderManager::total_realized_pnl)
      .def("total_unrealized_pnl", &OrderManager::total_unrealized_pnl)
      .def("total_fees", &OrderManager::total_fees)
      .def("total_commission", &OrderManager::total_commission)
      .def("total_reg_fees", &OrderManager::total_reg_fees)
      .def("cash", &OrderManager::cash)
      .def("equity", &OrderManager::equity)
      .def("positions_value", &OrderManager::positions_value)
      .def("total_pnl", &OrderManager::total_pnl)
      .def("set_cash", &OrderManager::set_cash, py::arg("cash"))
      .def("reset", &OrderManager::reset);

  // ------------------------------------------------------------------ execution
  py::class_<ExecutionPlan>(m, "ExecutionPlan")
      .def_readonly("qty", &ExecutionPlan::qty)
      .def_readonly("limit_price", &ExecutionPlan::limit_price)
      .def_readonly("expected_avg_price", &ExecutionPlan::expected_avg_price)
      .def_readonly("expected_cost_bps", &ExecutionPlan::expected_cost_bps)
      .def_readonly("fully_fillable", &ExecutionPlan::fully_fillable)
      .def_readonly("slice_prices", &ExecutionPlan::slice_prices);
  py::class_<ExecutionEngine>(m, "ExecutionEngine")
      .def(py::init<>())
      .def("plan_aggressive", &ExecutionEngine::plan_aggressive, py::arg("book"), py::arg("side"), py::arg("qty"),
           py::arg("offset_bps") = 0.0, py::arg("max_levels") = 10)
      .def("passive_price", &ExecutionEngine::passive_price, py::arg("book"), py::arg("side"),
           py::arg("offset_bps") = 0.0, py::arg("tick") = 0.01)
      .def("slice_qty", &ExecutionEngine::slice_qty, py::arg("qty"), py::arg("max_slice"))
      .def_static("bar_crosses_limit", &ExecutionEngine::bar_crosses_limit, py::arg("side"), py::arg("limit_price"),
                  py::arg("bar_high"), py::arg("bar_low"));
}
