"""Performance metrics and round-trip trade attribution for backtests.

All statistics are computed net of explicit commissions/regulatory fees and net
of implicit execution costs (spread, slippage, market impact) which are
embedded in fill prices. The C++ core provides drawdown, Sharpe and Sortino so
research and live reporting share identical implementations.
"""

from __future__ import annotations

from collections import deque
from math import isfinite, sqrt
from typing import Any

import numpy as np
import pandas as pd

from .. import core_bridge as cb

ROUND_TRIP_COLUMNS = [
    "symbol", "strategy", "direction", "qty", "entry_ts", "exit_ts", "entry_price", "exit_price",
    "gross_pnl", "fees", "pnl", "return_pct", "holding_minutes", "entry_order_id", "exit_order_id",
]


def json_safe(obj: Any) -> Any:
    """Convert numpy/pandas scalars and non-finite floats into JSON-safe values."""
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if isfinite(v) else None
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    if hasattr(obj, "isoformat") and not isinstance(obj, str):
        try:
            return obj.isoformat()
        except Exception:  # pragma: no cover
            return str(obj)
    if pd.isna(obj) if not isinstance(obj, (str, bytes, list, tuple, dict)) else False:
        return None
    return obj


def build_round_trips(fills: pd.DataFrame) -> pd.DataFrame:
    """FIFO lot matching of fills into closed round-trip trades.

    ``pnl`` is net of commissions and regulatory fees allocated pro-rata; the
    implicit execution costs (spread/slippage/impact) are already embedded in
    the fill prices. Open lots at the end of the sample are not reported as
    round trips.
    """
    if fills is None or fills.empty:
        return pd.DataFrame(columns=ROUND_TRIP_COLUMNS)
    f = fills.copy()
    f["ts"] = pd.to_datetime(f["ts_utc"], utc=True)
    f = f.sort_values(["ts", "seq"] if "seq" in f.columns else ["ts"], kind="mergesort").reset_index(drop=True)
    eps = 1e-9
    lots: dict[str, deque[dict[str, Any]]] = {}
    out: list[dict[str, Any]] = []
    for rec in f.itertuples(index=False):
        side = str(rec.side_name).upper() if hasattr(rec, "side_name") else ("BUY" if int(rec.side) == 0 else "SELL")
        direction = 1 if side == "BUY" else -1
        qty = float(rec.qty)
        price = float(rec.price)
        costs = float(rec.commission) + float(rec.fees)
        cost_ps = costs / qty if qty > 0 else 0.0
        remaining = qty
        symbol_lots = lots.setdefault(str(rec.symbol), deque())
        while remaining > eps and symbol_lots and symbol_lots[0]["dir"] == -direction:
            lot = symbol_lots[0]
            close_qty = min(lot["qty"], remaining)
            exit_cost = close_qty * cost_ps
            entry_cost = close_qty * lot["cost_ps"]
            if lot["dir"] > 0:
                gross = (price - lot["price"]) * close_qty
                rt_dir = "long"
            else:
                gross = (lot["price"] - price) * close_qty
                rt_dir = "short"
            fees_total = entry_cost + exit_cost
            pnl = gross - fees_total
            entry_price = lot["price"]
            holding = (rec.ts - lot["ts"]).total_seconds() / 60.0
            out.append({
                "symbol": str(rec.symbol),
                "strategy": str(lot["strategy"] or getattr(rec, "strategy", "")),
                "direction": rt_dir,
                "qty": close_qty,
                "entry_ts": lot["ts"],
                "exit_ts": rec.ts,
                "entry_price": entry_price,
                "exit_price": price,
                "gross_pnl": gross,
                "fees": fees_total,
                "pnl": pnl,
                "return_pct": pnl / (entry_price * close_qty) if entry_price > 0 else 0.0,
                "holding_minutes": holding,
                "entry_order_id": lot["order_id"],
                "exit_order_id": str(rec.order_id),
            })
            lot["qty"] -= close_qty
            remaining -= close_qty
            if lot["qty"] <= eps:
                symbol_lots.popleft()
        if remaining > eps:
            symbol_lots.append({
                "dir": direction, "qty": remaining, "price": price, "ts": rec.ts,
                "cost_ps": cost_ps, "strategy": str(getattr(rec, "strategy", "")),
                "order_id": str(getattr(rec, "order_id", "")),
            })
    if not out:
        return pd.DataFrame(columns=ROUND_TRIP_COLUMNS)
    return pd.DataFrame(out, columns=ROUND_TRIP_COLUMNS).sort_values(["exit_ts", "symbol"]).reset_index(drop=True)


def open_lot_qty(fills: pd.DataFrame) -> dict[str, float]:
    """Signed open quantity per symbol implied by FIFO matching (for checks)."""
    if fills is None or fills.empty:
        return {}
    f = fills.copy()
    f["ts"] = pd.to_datetime(f["ts_utc"], utc=True)
    f = f.sort_values(["ts", "seq"] if "seq" in f.columns else ["ts"], kind="mergesort")
    pos: dict[str, float] = {}
    for rec in f.itertuples(index=False):
        direction = 1.0 if int(rec.side) == 0 else -1.0
        pos[str(rec.symbol)] = pos.get(str(rec.symbol), 0.0) + direction * float(rec.qty)
    return {k: v for k, v in pos.items() if abs(v) > 1e-9}


def _trade_stats(rt: pd.DataFrame) -> dict[str, Any]:
    if rt is None or rt.empty:
        return {
            "trades": 0, "win_rate": None, "profit_factor": None, "avg_trade_pnl": None,
            "avg_win": None, "avg_loss": None, "largest_win": None, "largest_loss": None,
            "expectancy": None, "avg_holding_minutes": None, "gross_profit": 0.0, "gross_loss": 0.0,
        }
    pnl = rt["pnl"].astype(float)
    wins = pnl[pnl > 0]
    losses = pnl[pnl <= 0]
    gp = float(wins.sum())
    gl = float(losses.sum())
    return {
        "trades": int(len(rt)),
        "win_rate": float(len(wins) / len(rt)),
        "profit_factor": (float(gp / abs(gl)) if gl < 0 else None),
        "avg_trade_pnl": float(pnl.mean()),
        "avg_win": float(wins.mean()) if len(wins) else None,
        "avg_loss": float(losses.mean()) if len(losses) else None,
        "largest_win": float(wins.max()) if len(wins) else None,
        "largest_loss": float(losses.min()) if len(losses) else None,
        "expectancy": float(pnl.mean()),
        "avg_holding_minutes": float(rt["holding_minutes"].mean()) if "holding_minutes" in rt.columns else None,
        "gross_profit": gp,
        "gross_loss": gl,
    }


def build_daily_table(equity_df: pd.DataFrame, fills: pd.DataFrame | None, starting_cash: float) -> pd.DataFrame:
    """End-of-day equity rows: pnl, return, drawdown at close and exposures."""
    if equity_df is None or equity_df.empty:
        return pd.DataFrame(columns=["session_date", "ts_utc", "equity", "daily_pnl", "daily_return",
                                     "drawdown", "gross_exposure", "net_exposure"])
    g = equity_df.copy()
    g["ts_utc"] = pd.to_datetime(g["ts_utc"], utc=True)
    idx = g.groupby("session_date", sort=True)["ts_utc"].idxmax()
    day = g.loc[idx, ["session_date", "ts_utc", "equity", "gross_exposure", "net_exposure"]].sort_values("session_date").reset_index(drop=True)
    prev = day["equity"].shift(1)
    prev.iloc[0] = float(starting_cash)
    day["daily_pnl"] = day["equity"] - prev
    day["daily_return"] = day["daily_pnl"] / prev.replace(0.0, np.nan)
    peak = day["equity"].cummax()
    day["drawdown"] = (peak - day["equity"]) / peak.replace(0.0, np.nan)
    return day[["session_date", "ts_utc", "equity", "daily_pnl", "daily_return", "drawdown", "gross_exposure", "net_exposure"]]


def compute_metrics(
    equity_df: pd.DataFrame,
    fills: pd.DataFrame,
    orders: pd.DataFrame,
    risk_events: pd.DataFrame,
    round_trips: pd.DataFrame,
    *,
    starting_cash: float,
    benchmark_return: float | None = None,
    benchmark_symbol: str | None = None,
) -> dict[str, Any]:
    """Compute the full backtest metric set (JSON-safe dict)."""
    if equity_df is None or equity_df.empty:
        raise ValueError("compute_metrics requires a non-empty equity curve")
    eq = equity_df["equity"].to_numpy(dtype=float)
    ending = float(eq[-1])
    net_pnl = ending - float(starting_cash)
    total_return = net_pnl / float(starting_cash) if starting_cash else 0.0

    daily = equity_df.groupby("session_date", sort=True)["equity"].last().astype(float)
    n_days = int(len(daily))
    prev = daily.shift(1)
    prev.iloc[0] = float(starting_cash)
    daily_ret = (daily - prev) / prev.replace(0.0, np.nan)
    daily_ret = daily_ret.fillna(0.0)
    ann_return = float((1.0 + total_return) ** (252.0 / n_days) - 1.0) if n_days > 1 and ending > 0 else float(total_return)
    ann_vol = float(daily_ret.std(ddof=1) * sqrt(252.0)) if n_days > 1 else 0.0
    if n_days > 1 and ann_vol > 0:
        sharpe = float(cb.sharpe_ratio(daily_ret.to_numpy(), 252.0))
    else:
        sharpe = 0.0
    if n_days > 1:
        sortino = float(cb.sortino_ratio(daily_ret.to_numpy(), 252.0))
    else:
        sortino = 0.0
    if not isfinite(sortino):
        sortino = 0.0
    mdd = float(cb.max_drawdown(eq))
    mdd_daily = float(cb.max_drawdown(daily.to_numpy()))
    calmar = float(ann_return / mdd) if mdd > 0 else 0.0

    # explicit vs implicit costs
    n_fills = 0 if fills is None else int(len(fills))
    if n_fills:
        total_commission = float(fills["commission"].sum())
        total_reg_fees = float(fills["fees"].sum())
        total_implicit = float(fills["slippage"].sum()) if "slippage" in fills.columns else 0.0
        trade_notional = float((fills["qty"].abs() * fills["price"]).sum())
    else:
        total_commission = total_reg_fees = total_implicit = trade_notional = 0.0
    total_costs = total_commission + total_reg_fees + total_implicit
    gross_pnl = net_pnl + total_costs

    n_orders = 0 if orders is None else int(len(orders))
    if risk_events is None or risk_events.empty:
        n_risk_rejected = 0
        n_risk_adjusted = 0
        violations: dict[str, int] = {}
    else:
        n_risk_rejected = int((risk_events["action"] == "rejected").sum())
        n_risk_adjusted = int((risk_events["action"] == "adjusted").sum())
        violations = {}
        for v in risk_events[risk_events["action"] == "rejected"]["rule"].fillna(""):
            for part in str(v).split(","):
                p = part.strip()
                if p:
                    violations[p] = violations.get(p, 0) + 1

    avg_equity = float(np.mean(eq)) if len(eq) else float(starting_cash)
    gross_col = equity_df["gross_exposure"].to_numpy(dtype=float) if "gross_exposure" in equity_df.columns else np.zeros(len(eq))
    net_col = equity_df["net_exposure"].to_numpy(dtype=float) if "net_exposure" in equity_df.columns else np.zeros(len(eq))
    exposure_frac = np.divide(gross_col, eq, out=np.zeros_like(gross_col), where=eq != 0)
    turnover = float(trade_notional / avg_equity) if avg_equity else 0.0

    trades = _trade_stats(round_trips)
    per_strategy: dict[str, Any] = {}
    if round_trips is not None and not round_trips.empty:
        for strat, grp in round_trips.groupby("strategy", sort=True):
            st = _trade_stats(grp)
            st["net_pnl"] = float(grp["pnl"].sum())
            st["fees"] = float(grp["fees"].sum())
            st["gross_pnl"] = float(grp["gross_pnl"].sum())
            per_strategy[str(strat)] = st

    result: dict[str, Any] = {
        "starting_cash": float(starting_cash),
        "ending_equity": ending,
        "net_pnl": net_pnl,
        "gross_pnl_before_costs": gross_pnl,
        "total_return": total_return,
        "annualized_return": ann_return,
        "annualized_volatility": ann_vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": mdd,
        "max_drawdown_daily": mdd_daily,
        "calmar": calmar,
        "total_costs": total_costs,
        "total_commission": total_commission,
        "total_regulatory_fees": total_reg_fees,
        "total_implicit_costs": total_implicit,
        "costs_pct_of_starting": total_costs / float(starting_cash) if starting_cash else 0.0,
        "fills": n_fills,
        "orders": n_orders,
        "risk_rejections": n_risk_rejected,
        "risk_adjustments": n_risk_adjusted,
        "risk_violations": violations,
        "trades": trades["trades"],
        "win_rate": trades["win_rate"],
        "profit_factor": trades["profit_factor"],
        "avg_trade_pnl": trades["avg_trade_pnl"],
        "avg_win": trades["avg_win"],
        "avg_loss": trades["avg_loss"],
        "largest_win": trades["largest_win"],
        "largest_loss": trades["largest_loss"],
        "expectancy": trades["expectancy"],
        "avg_holding_minutes": trades["avg_holding_minutes"],
        "gross_profit": trades["gross_profit"],
        "gross_loss": trades["gross_loss"],
        "turnover": turnover,
        "avg_gross_exposure": float(np.mean(gross_col)),
        "max_gross_exposure": float(np.max(gross_col)) if len(gross_col) else 0.0,
        "avg_net_exposure": float(np.mean(net_col)),
        "avg_exposure_pct": float(np.mean(exposure_frac)),
        "max_exposure_pct": float(np.max(exposure_frac)) if len(exposure_frac) else 0.0,
        "pct_time_in_market": float(np.mean(gross_col > 0.0)),
        "trading_days": n_days,
        "bars": int(len(eq)),
        "per_strategy": per_strategy,
    }
    if benchmark_return is not None:
        result["benchmark_symbol"] = benchmark_symbol
        result["benchmark_return"] = float(benchmark_return)
        result["excess_return_vs_benchmark"] = float(total_return - float(benchmark_return))
    return json_safe(result)
