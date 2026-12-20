"""Realistic mock-data seeder for the monitoring dashboard.

Usage (from ``dashboard/``)::

    python -m etf_dashboard.seed --reset             # default SQLite database
    python -m etf_dashboard.seed --reset --days 90 --mode PAPER
    python -m etf_dashboard.seed --reset --db postgresql+psycopg://user:pass@host/db

The seeder writes ONLY to the dashboard schema (see ``schema.py``).  Data is
coherent across tables: fill PnLs sum to ``pnl_daily``, intraday curves end at
the daily PnL, positions mark to the latest intraday prices, backtests share
the same session dates, and risk events/alerts/logs are derived from the
generated days.  All values are synthetic demo data.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sqlalchemy import text

from . import schema
from .config import DashboardConfig, load_config
from .db import make_engine, resolve_database_url

NY = ZoneInfo("America/New_York")
UTC = timezone.utc

# symbol, name, sector, base price
INSTRUMENTS = [
    ("SPY", "SPDR S&P 500 ETF Trust", "Broad Market", 585.40),
    ("QQQ", "Invesco QQQ Trust", "Technology", 508.20),
    ("IWM", "iShares Russell 2000 ETF", "Small Cap", 226.80),
    ("DIA", "SPDR Dow Jones Industrial Average ETF", "Broad Market", 431.50),
    ("XLF", "Financial Select Sector SPDR Fund", "Financials", 46.20),
    ("XLK", "Technology Select Sector SPDR Fund", "Technology", 236.40),
    ("XLE", "Energy Select Sector SPDR Fund", "Energy", 91.80),
    ("TLT", "iShares 20+ Year Treasury Bond ETF", "Rates", 92.35),
]

# strategy -> trade generation parameters
STRATEGY_SPECS: dict[str, dict[str, Any]] = {
    "stat_arb": {
        "symbols": ["SPY", "QQQ", "IWM", "XLF"], "p": 0.60, "win_mean": 34.0, "win_std": 9.0,
        "loss_mean": 44.0, "loss_std": 11.0, "trades": 18, "base_weight": 0.25,
        "hold_min": 22, "bt_drift": 0.00042, "bt_vol": 0.00055, "bt_slippage": 2.0, "bt_fill": 0.975,
    },
    "mean_reversion": {
        "symbols": ["SPY", "QQQ", "IWM", "TLT"], "p": 0.59, "win_mean": 34.0, "win_std": 9.0,
        "loss_mean": 46.0, "loss_std": 12.0, "trades": 13, "base_weight": 0.18,
        "hold_min": 35, "bt_drift": 0.00062, "bt_vol": 0.00070, "bt_slippage": 3.2, "bt_fill": 0.955,
    },
    "stochastic_control": {
        "symbols": ["SPY", "QQQ", "DIA", "XLK"], "p": 0.57, "win_mean": 38.0, "win_std": 10.0,
        "loss_mean": 46.0, "loss_std": 12.0, "trades": 11, "base_weight": 0.20,
        "hold_min": 48, "bt_drift": 0.00050, "bt_vol": 0.00060, "bt_slippage": 2.6, "bt_fill": 0.965,
    },
    "ml_ensemble": {
        "symbols": ["SPY", "QQQ", "IWM", "XLK", "XLE"], "p": 0.535, "win_mean": 35.0, "win_std": 10.0,
        "loss_mean": 43.0, "loss_std": 12.0, "trades": 14, "base_weight": 0.22,
        "hold_min": 85, "bt_drift": 0.00145, "bt_vol": 0.00120, "bt_slippage": 4.0, "bt_fill": 0.93,
    },
    "legacy": {
        "symbols": ["SPY", "DIA", "XLF", "TLT"], "p": 0.55, "win_mean": 37.0, "win_std": 10.0,
        "loss_mean": 43.0, "loss_std": 12.0, "trades": 9, "base_weight": 0.15,
        "hold_min": 120, "bt_drift": 0.00025, "bt_vol": 0.00050, "bt_slippage": 4.4, "bt_fill": 0.915,
    },
}

RISK_LIMITS = [
    ("daily_loss_limit", 3000.0, "USD", "Maximum daily net loss before flatten + halt"),
    ("weekly_loss_limit", 6000.0, "USD", "Maximum trailing-week net loss"),
    ("max_drawdown_limit", 10000.0, "USD", "Maximum peak-to-trough drawdown before halt"),
    ("max_notional_per_symbol", 200000.0, "USD", "Maximum notional per symbol"),
    ("max_gross_exposure", 500000.0, "USD", "Maximum gross exposure across positions"),
    ("max_net_exposure", 250000.0, "USD", "Maximum absolute net exposure"),
]


# --------------------------------------------------------------------- helpers
def ny_ts(day: date, hour: int, minute: int, second: int = 0) -> datetime:
    return datetime(day.year, day.month, day.day, hour, minute, second, tzinfo=NY).astimezone(UTC)


def _session_days(days: int, rng: np.random.Generator) -> list[date]:
    today = date.today()
    end = today
    while end.weekday() >= 5:
        end -= timedelta(days=1)
    all_days = pd.bdate_range(end=pd.Timestamp(end), periods=days)
    return [d.date() for d in all_days]


def _is_stress_day(day: date, session_dates: list[date]) -> bool:
    return len(session_dates) >= 10 and day == session_dates[-9]


def _to_rows(df: pd.DataFrame) -> list[dict[str, Any]]:
    return df.to_dict("records")


def _clear_tables(conn: Any) -> None:
    names = [
        "prices_intraday", "fills", "orders", "positions", "pnl_intraday", "pnl_daily",
        "strategy_performance", "risk_limits", "risk_events", "kill_switch_events",
        "kill_switch_requests", "alerts", "logs", "system_health", "backtest_results",
        "system_mode", "instruments",
    ]
    for name in names:
        conn.execute(text(f"DELETE FROM {name}"))


# -------------------------------------------------------------------- generation
def generate_dataset(*, days: int = 90, mode: str = "PAPER", starting_capital: float = 100000.0,
                     seed: int = 51) -> dict[str, list[dict[str, Any]]]:
    """Build every dashboard table as lists of row dicts (pure, deterministic)."""
    rng = np.random.default_rng(seed)
    session_dates = _session_days(days, rng)
    n_days = len(session_dates)
    strategies = list(STRATEGY_SPECS.keys())
    base_prices = {row[0]: row[3] for row in INSTRUMENTS}

    tables: dict[str, list[dict[str, Any]]] = defaultdict(list)

    # ---------------------------------------------------------------- instruments
    for sym, name, sector, _ in INSTRUMENTS:
        tables["instruments"].append({
            "symbol": sym, "name": name, "asset_class": "ETF", "sector": sector,
        })

    # -------------------------------------------------- symbol daily price path
    daily_close: dict[tuple[str, date], float] = {}
    for sym, _, _, base in INSTRUMENTS:
        price = base
        for d in session_dates:
            price *= 1.0 + rng.normal(0.0002, 0.0065)
            daily_close[(sym, d)] = round(price, 4)

    # ------------------------------------------------------- intraday prices (5d)
    price_rows: list[dict[str, Any]] = []
    latest_bars: dict[tuple[str, date], pd.DataFrame] = {}
    price_session_dates = session_dates[-5:]
    bar_times_ny = pd.date_range("09:30", "15:55", freq="5min")
    for d in price_session_dates:
        for sym, _, _, _ in INSTRUMENTS:
            close = daily_close[(sym, d)]
            n_bars = len(bar_times_ny)
            vol_scale = 0.0010
            increments = rng.normal(0.0, vol_scale, n_bars)
            path = close * np.exp(np.cumsum(increments) - np.cumsum(increments)[-1])
            # Anchor last bar at the daily close.
            path = path / path[-1] * close
            bars = []
            for i, ts in enumerate(bar_times_ny):
                ts_utc = ts.to_pydatetime().replace(tzinfo=NY).astimezone(UTC)
                price = round(float(path[i]), 4 if close > 10 else 3)
                volume = float(int(abs(rng.normal(18_000, 6_000)) + 1_500))
                bars.append({"session_date": d, "symbol": sym, "ts_utc": ts_utc,
                             "price": price, "volume": volume})
                price_rows.append(dict(bars[-1]))
            latest_bars[(sym, d)] = pd.DataFrame(bars)
    tables["prices_intraday"] = price_rows

    def bar_price(sym: str, day: date, ts_utc: datetime) -> float:
        bars = latest_bars.get((sym, day))
        if bars is None or bars.empty:
            return daily_close[(sym, day)]
        diffs = (bars["ts_utc"] - ts_utc).abs()
        return float(bars.loc[diffs.idxmin(), "price"])

    # ---------------------------------------------------------- capital weights
    weights: dict[date, dict[str, float]] = {}
    for i, d in enumerate(session_dates):
        raw = {}
        for j, s in enumerate(strategies):
            base = STRATEGY_SPECS[s]["base_weight"]
            raw[s] = base * (1.0 + 0.12 * math.sin(2 * math.pi * i / 45.0 + j * 0.9))
        total = sum(raw.values())
        weights[d] = {s: raw[s] / total for s in strategies}

    # ------------------------------------------------------------ trades / fills
    fill_seq = 0
    order_seq = 0
    fills: list[dict[str, Any]] = []
    orders: list[dict[str, Any]] = []
    # per (strategy, day) list of trade dicts with pnl already final
    trades_by_day: dict[date, list[dict[str, Any]]] = defaultdict(list)

    stress_pnl_target = -0.80 * 3000.0  # 80% of the seeded daily loss limit

    def base_trade(raw_pnl: float, costs: float, sym: str, strategy: str, day: date,
                   hold_min: int, notional: float) -> dict[str, Any]:
        entry_price = daily_close[(sym, day)] * (1 + rng.normal(0, 0.0035))
        entry_price = round(max(0.5, entry_price), 4)
        qty = max(1, int(round(notional / entry_price)))
        entry_ts = ny_ts(day, 9, 35) + timedelta(minutes=int(rng.integers(0, 350)))
        exit_ts = entry_ts + timedelta(minutes=int(hold_min))
        if exit_ts > ny_ts(day, 15, 58):
            exit_ts = ny_ts(day, 15, 58)
            entry_ts = exit_ts - timedelta(minutes=int(hold_min))
        return {
            "strategy": strategy, "symbol": sym, "day": day, "qty": qty,
            "entry_price": entry_price, "entry_ts": entry_ts, "exit_ts": exit_ts,
            "raw_gross": raw_pnl, "hold_min": hold_min, "notional": notional,
            "costs": costs,
        }

    def finalize_trade(trade: dict[str, Any], gross_override: float | None = None) -> dict[str, Any]:
        nonlocal fill_seq, order_seq
        day = trade["day"]
        sym = trade["symbol"]
        qty = trade["qty"]
        entry_ts, exit_ts = trade["entry_ts"], trade["exit_ts"]
        entry_price = trade["entry_price"]
        if day == session_dates[-1] and (sym, day) in latest_bars:
            entry_price = bar_price(sym, day, entry_ts)
            trade["entry_price"] = entry_price
        gross = trade["raw_gross"] if gross_override is None else gross_override
        exit_price = entry_price + gross / max(qty, 1)
        exit_price = round(max(0.05, exit_price), 4)
        gross = qty * (exit_price - entry_price)
        entry_comm = round(max(0.01, qty * 0.0025), 2)
        exit_comm = round(max(0.01, qty * 0.0025), 2)
        fees = round(max(0.01, qty * exit_price * 0.00002), 2)
        costs = round(entry_comm + exit_comm + fees, 2)
        net_pnl = round(gross - costs, 2)
        holding_seconds = max(60.0, (exit_ts - entry_ts).total_seconds())
        fill_seq += 2
        order_seq += 2
        entry_order = f"O-{day.strftime('%Y%m%d')}-{order_seq - 1:06d}"
        exit_order = f"O-{day.strftime('%Y%m%d')}-{order_seq:06d}"
        entry_fill_id = f"F-{day.strftime('%Y%m%d')}-{fill_seq - 1:06d}"
        exit_fill_id = f"F-{day.strftime('%Y%m%d')}-{fill_seq:06d}"
        for oid, ts, side, price, status in (
            (entry_order, entry_ts, "BUY", entry_price, "FILLED"),
            (exit_order, exit_ts, "SELL", exit_price, "FILLED"),
        ):
            orders.append({
                "order_id": oid, "ts_utc": ts, "session_date": day, "strategy": trade["strategy"],
                "symbol": sym, "side": side, "order_type": "market", "qty": float(qty),
                "status": status, "filled_qty": float(qty), "avg_fill_price": price,
                "mode": mode, "reject_reason": None,
            })
        common = {"order_id": entry_order, "ts_utc": entry_ts, "session_date": day, "symbol": sym,
                  "strategy": trade["strategy"]}
        fills.append({
            "fill_id": entry_fill_id, "order_id": entry_order, "ts_utc": entry_ts,
            "session_date": day, "symbol": sym, "strategy": trade["strategy"], "side": "BUY",
            "qty": float(qty), "price": entry_price, "commission": entry_comm, "fees": 0.0,
            "slippage_bps": round(abs(rng.normal(2.2, 1.1)), 2), "pnl": None,
            "holding_seconds": None, "mode": mode,
        })
        fills.append({
            "fill_id": exit_fill_id, "order_id": exit_order, "ts_utc": exit_ts,
            "session_date": day, "symbol": sym, "strategy": trade["strategy"], "side": "SELL",
            "qty": float(qty), "price": exit_price, "commission": exit_comm, "fees": fees,
            "slippage_bps": round(abs(rng.normal(2.6, 1.4)), 2), "pnl": net_pnl,
            "holding_seconds": round(holding_seconds, 1), "mode": mode,
        })
        return {
            "strategy": trade["strategy"], "symbol": sym, "day": day, "qty": qty,
            "gross": round(gross, 2), "costs": costs, "net": net_pnl, "win": net_pnl > 0,
            "entry_ts": entry_ts, "exit_ts": exit_ts, "hold": holding_seconds,
            "entry_price": entry_price, "exit_price": exit_price,
            "fill_id": exit_fill_id, "entry_fill_id": entry_fill_id,
        }

    for day_idx, day in enumerate(session_dates):
        is_latest = day == session_dates[-1]
        is_stress = _is_stress_day(day, session_dates)
        # Build base trade skeletons for the day first (so stress-day scaling is coherent).
        skeletons: dict[str, list[dict[str, Any]]] = {}
        for s_idx, strategy in enumerate(strategies):
            spec = STRATEGY_SPECS[strategy]
            n_trades = max(4, int(round(spec["trades"] * rng.uniform(0.75, 1.3))))
            wins = int(rng.binomial(n_trades, spec["p"]))
            wins = min(max(wins, 0), n_trades)
            raw_pnls = []
            for _ in range(wins):
                raw_pnls.append(float(max(2.0, rng.normal(spec["win_mean"], spec["win_std"]))))
            for _ in range(n_trades - wins):
                raw_pnls.append(float(-max(2.0, rng.normal(spec["loss_mean"], spec["loss_std"]))))
            rng.shuffle(raw_pnls)
            if strategy == "ml_ensemble" and day_idx >= len(session_dates) - 30:
                # Demo a model whose edge has visibly decayed in recent weeks:
                # winners are smaller and losers a little larger than in backtest.
                raw_pnls = [p * 0.88 if p > 0 else p * 1.04 for p in raw_pnls]
            items = []
            for raw in raw_pnls:
                sym = str(rng.choice(spec["symbols"]))
                notional = float(rng.uniform(8_000, 26_000))
                hold = int(max(5, rng.normal(spec["hold_min"], spec["hold_min"] * 0.35)))
                hold = min(hold, 170)
                t = base_trade(raw, 0.0, sym, strategy, day, hold, notional)
                items.append(t)
            skeletons[strategy] = items

        stress_factor = 1.0
        if is_stress:
            # Scale losing trades until the portfolio lands near the target loss.
            def day_portfolio_pnl(factor: float) -> float:
                total = 0.0
                for strategy, items in skeletons.items():
                    for t in items:
                        qty = t["qty"]
                        gross = t["raw_gross"] * (factor if t["raw_gross"] < 0 else 1.0)
                        price = t["entry_price"]
                        costs = 2 * round(max(0.01, qty * 0.0025), 2) + round(max(0.01, qty * (price + gross / max(qty, 1)) * 0.00002), 2)
                        total += gross - costs
                return total
            candidates = [round(1.0 + 0.25 * i, 2) for i in range(0, 25)]
            stress_factor = min(candidates, key=lambda f: abs(day_portfolio_pnl(f) - stress_pnl_target))

        for strategy in strategies:
            for t in skeletons[strategy]:
                gross = t["raw_gross"] * (stress_factor if t["raw_gross"] < 0 else 1.0)
                final = finalize_trade(t, gross_override=gross)
                trades_by_day[day].append(final)

            # Additional rejected / unfilled orders to make fill-rate realistic.
            spec = STRATEGY_SPECS[strategy]
            n_extra = int(rng.integers(0, 3))
            for _ in range(n_extra):
                order_seq += 1
                sym = str(rng.choice(spec["symbols"]))
                ts = ny_ts(day, 9, 35) + timedelta(minutes=int(rng.integers(0, 350)))
                status, reason = (
                    ("REJECTED", str(rng.choice(["spread_too_wide", "stale_quote", "price_band"])))
                    if rng.random() < 0.55
                    else ("CANCELLED", "timeout_no_fill")
                )
                qty = float(int(rng.integers(40, 400)))
                orders.append({
                    "order_id": f"O-{day.strftime('%Y%m%d')}-{order_seq:06d}", "ts_utc": ts,
                    "session_date": day, "strategy": strategy, "symbol": sym,
                    "side": str(rng.choice(["BUY", "SELL"])), "order_type": "limit",
                    "qty": qty, "status": status, "filled_qty": 0.0, "avg_fill_price": None,
                    "mode": mode, "reject_reason": reason,
                })

    tables["fills"] = fills
    tables["orders"] = orders

    # ------------------------------------------------------- daily PnL by strategy
    pnl_daily_rows: list[dict[str, Any]] = []
    strat_daily: dict[str, list[dict[str, Any]]] = {s: [] for s in strategies}
    for day in session_dates:
        day_trades = trades_by_day.get(day, [])
        for strategy in strategies:
            st_trades = [t for t in day_trades if t["strategy"] == strategy]
            net = round(sum(t["net"] for t in st_trades), 2)
            gross = round(sum(t["gross"] for t in st_trades), 2)
            costs = round(sum(t["costs"] for t in st_trades), 2)
            wins = sum(1 for t in st_trades if t["win"])
            count = len(st_trades)
            w = weights[day][strategy]
            exposure = round(starting_capital * w * rng.uniform(0.25, 0.85), 2)
            net_exposure = round(exposure * rng.uniform(-0.25, 0.45), 2)
            rec = {
                "session_date": day, "mode": mode, "strategy": strategy,
                "net_pnl": net, "gross_pnl": gross, "costs": costs,
                "trades_count": count, "winning_trades": wins, "losing_trades": count - wins,
                "win_rate": round(wins / count, 4) if count else 0.0,
                "gross_exposure": exposure, "net_exposure": net_exposure,
                "equity": 0.0, "drawdown": 0.0,
            }
            strat_daily[strategy].append(rec)

    # Equity / drawdown per strategy and for the portfolio ('ALL').
    strategy_cum: dict[str, float] = {s: 0.0 for s in strategies}
    strategy_peak: dict[str, float] = {s: 0.0 for s in strategies}
    port_cum = 0.0
    port_peak = 0.0
    all_rows: list[dict[str, Any]] = []
    for day in session_dates:
        for strategy in strategies:
            rec = strat_daily[strategy][session_dates.index(day)]
            allocated = starting_capital * weights[day][strategy]
            strategy_cum[strategy] += rec["net_pnl"]
            strategy_peak[strategy] = max(strategy_peak[strategy], strategy_cum[strategy])
            rec["equity"] = round(allocated + strategy_cum[strategy], 2)
            rec["drawdown"] = round(strategy_cum[strategy] - strategy_peak[strategy], 2)
            pnl_daily_rows.append(rec)
        net = round(sum(strat_daily[s][session_dates.index(day)]["net_pnl"] for s in strategies), 2)
        gross = round(sum(strat_daily[s][session_dates.index(day)]["gross_pnl"] for s in strategies), 2)
        costs = round(sum(strat_daily[s][session_dates.index(day)]["costs"] for s in strategies), 2)
        count = sum(strat_daily[s][session_dates.index(day)]["trades_count"] for s in strategies)
        wins = sum(strat_daily[s][session_dates.index(day)]["winning_trades"] for s in strategies)
        port_cum += net
        port_peak = max(port_peak, port_cum)
        all_rows.append({
            "session_date": day, "mode": mode, "strategy": "ALL",
            "net_pnl": net, "gross_pnl": gross, "costs": costs,
            "trades_count": count, "winning_trades": wins, "losing_trades": count - wins,
            "win_rate": round(wins / count, 4) if count else 0.0,
            "equity": round(starting_capital + port_cum, 2),
            "drawdown": round(port_cum - port_peak, 2),
            "gross_exposure": round(sum(strat_daily[s][session_dates.index(day)]["gross_exposure"] for s in strategies), 2),
            "net_exposure": round(sum(strat_daily[s][session_dates.index(day)]["net_exposure"] for s in strategies), 2),
        })
    pnl_daily_rows.extend(all_rows)
    daily_all_by_day = {r["session_date"]: r for r in all_rows}
    tables["pnl_daily"] = pnl_daily_rows

    # ---------------------------------------------------- latest open positions
    latest_day = session_dates[-1]
    pos_plan = [
        ("stat_arb", "SPY", 110, "long"), ("stat_arb", "QQQ", -70, "short"),
        ("mean_reversion", "IWM", 140, "long"), ("stochastic_control", "DIA", 60, "long"),
        ("ml_ensemble", "XLK", 95, "long"), ("legacy", "TLT", -120, "short"),
    ]
    position_rows = []
    as_of_ts = ny_ts(latest_day, 16, 0, 5)
    snapshot_id = f"pos-{latest_day.isoformat()}-close"
    for strategy, sym, qty, _direction in pos_plan:
        market_price = float(latest_bars[(sym, latest_day)]["price"].iloc[-1])
        avg_price = round(market_price * (1 + rng.normal(0.0, 0.004)), 4)
        market_value = round(qty * market_price, 2)
        position_rows.append({
            "snapshot_id": f"{snapshot_id}-{strategy}-{sym}", "as_of_ts": as_of_ts,
            "session_date": latest_day,
            "mode": mode, "strategy": strategy, "symbol": sym, "qty": float(qty),
            "avg_price": avg_price, "market_price": market_price, "market_value": market_value,
            "unrealized_pnl": round(qty * (market_price - avg_price), 2),
            "realized_pnl": 0.0, "exposure": abs(market_value),
        })
    tables["positions"] = position_rows
    pos_gross = round(sum(abs(r["market_value"]) for r in position_rows), 2)
    pos_net = round(sum(r["market_value"] for r in position_rows), 2)
    # Make the latest portfolio row consistent with open positions.
    daily_all_by_day[latest_day]["gross_exposure"] = pos_gross
    daily_all_by_day[latest_day]["net_exposure"] = pos_net

    # -------------------------------------------------------------- intraday PnL
    intraday_rows: list[dict[str, Any]] = []
    grid_ny = pd.date_range("09:30", "15:55", freq="5min")
    grid_utc = [t.to_pydatetime().replace(tzinfo=NY).astimezone(UTC) for t in grid_ny]
    n_pts = len(grid_utc)
    prior_port_cum = 0.0
    peak_hist = [0.0] * n_pts
    for day in session_dates:
        day_strat = {s: next(r for r in strat_daily[s] if r["session_date"] == day) for s in strategies}
        port_day_total = sum(day_strat[s]["net_pnl"] for s in strategies)
        if day >= session_dates[-10]:
            base_equity = starting_capital + prior_port_cum
            # per-strategy cumulative paths
            paths: dict[str, list[float]] = {}
            for strategy in strategies:
                net = day_strat[strategy]["net_pnl"]
                w = np.abs(rng.normal(0, 1, n_pts)) * (rng.random(n_pts) < 0.45)
                w[0] = 0.0
                w[-1] += 0.35  # make sure the last bar moves
                cs = np.cumsum(w)
                if cs[-1] <= 0:
                    cs = np.linspace(0, 1, n_pts)
                cumulative = net * cs / cs[-1]
                paths[strategy] = [float(x) for x in cumulative]
                allocated = starting_capital * weights[day][strategy]
                strat_prior = sum(r["net_pnl"] for r in strat_daily[strategy] if r["session_date"] < day)
                strat_peak_prior = max([0.0] + [sum(r["net_pnl"] for r in strat_daily[strategy] if r["session_date"] <= d)
                                               for d in session_dates if d < day])
                peak = allocated + strat_peak_prior
                for i in range(n_pts):
                    pnl_cum = round(paths[strategy][i], 2)
                    equity = round(allocated + strat_prior + pnl_cum, 2)
                    peak = max(peak, equity)
                    intraday_rows.append({
                        "ts_utc": grid_utc[i], "session_date": day, "mode": mode,
                        "strategy": strategy, "day_pnl_cum": pnl_cum, "equity": equity,
                        "drawdown": round(equity - peak, 2),
                    })
            port_path = [round(sum(paths[s][i] for s in strategies), 2) for i in range(n_pts)]
            port_prior_cum = prior_port_cum
            port_peak_val = starting_capital + max([0.0] + [r["cum"] for r in _portfolio_peaks(session_dates, daily_all_by_day) if r["day"] < day])
            for i in range(n_pts):
                equity = round(base_equity + port_path[i], 2)
                port_peak_val = max(port_peak_val, equity)
                intraday_rows.append({
                    "ts_utc": grid_utc[i], "session_date": day, "mode": mode, "strategy": "ALL",
                    "day_pnl_cum": port_path[i], "equity": equity,
                    "drawdown": round(equity - port_peak_val, 2),
                })
        prior_port_cum += port_day_total
    tables["pnl_intraday"] = intraday_rows

    # ------------------------------------------------------- strategy_performance
    perf_rows: list[dict[str, Any]] = []
    for strategy in strategies:
        rows = strat_daily[strategy]
        cum = 0.0
        cum_trades = 0
        cum_wins = 0
        cumulative_series: list[float] = []
        peak = 0.0
        for i, rec in enumerate(rows):
            cum += rec["net_pnl"]
            cumulative_series.append(cum)
            peak = max(peak, cum)
            cum_trades += rec["trades_count"]
            cum_wins += rec["winning_trades"]
            returns = np.array([r["net_pnl"] for r in rows[max(0, i - 59):i + 1]]) / (
                starting_capital * STRATEGY_SPECS[strategy]["base_weight"]
            )
            sharpe = 0.0
            if len(returns) >= 5 and returns.std(ddof=1) > 0:
                sharpe = float(returns.mean() / returns.std(ddof=1) * math.sqrt(252))
            perf_rows.append({
                "session_date": rec["session_date"], "mode": mode, "strategy": strategy,
                "daily_pnl": rec["net_pnl"], "cumulative_pnl": round(cum, 2),
                "win_rate": round(cum_wins / cum_trades, 4) if cum_trades else 0.0,
                "sharpe": round(sharpe, 3), "max_drawdown": round(min(0.0, cum - peak), 2),
                "avg_trade": round(cum / cum_trades, 2) if cum_trades else 0.0,
                "trade_count": cum_trades, "capital_weight": round(weights[rec["session_date"]][strategy], 4),
            })
    tables["strategy_performance"] = perf_rows

    # -------------------------------------------------------------- backtest data
    bt_rows: list[dict[str, Any]] = []
    bt_daily_returns: dict[str, list[float]] = {s: [] for s in strategies}
    for strategy in strategies:
        spec = STRATEGY_SPECS[strategy]
        prev_cum = 0.0
        for day in session_dates:
            r = float(rng.normal(spec["bt_drift"], spec["bt_vol"]))
            bt_daily_returns[strategy].append(r)
            prev_cum += r
            bt_rows.append({
                "run_id": "bt_demo_v1", "strategy": strategy, "session_date": day,
                "cumulative_return": round(prev_cum, 6), "daily_return": round(r, 6),
                "slippage_bps": round(max(0.2, rng.normal(spec["bt_slippage"], 0.35)), 2),
                "fill_rate": round(min(1.0, max(0.5, rng.normal(spec["bt_fill"], 0.012))), 4),
            })
    prev_cum = 0.0
    for i, day in enumerate(session_dates):
        r = float(sum(weights[day][s] * bt_daily_returns[s][i] for s in strategies))
        prev_cum += r
        bt_rows.append({
            "run_id": "bt_demo_v1", "strategy": "ALL", "session_date": day,
            "cumulative_return": round(prev_cum, 6), "daily_return": round(r, 6),
            "slippage_bps": round(sum(weights[day][s] * STRATEGY_SPECS[s]["bt_slippage"] for s in strategies), 2),
            "fill_rate": round(sum(weights[day][s] * STRATEGY_SPECS[s]["bt_fill"] for s in strategies), 4),
        })
    tables["backtest_results"] = bt_rows

    # ---------------------------------------------------------------- risk limits
    for key, value, unit, desc in RISK_LIMITS:
        tables["risk_limits"].append({
            "limit_key": key, "limit_value": value, "unit": unit, "description": desc, "mode": mode,
        })

    # ------------------------------------------------------ risk events / kill switch
    risk_events: list[dict[str, Any]] = []

    def add_risk_event(day: date, ts_utc: datetime, severity: str, rule: str, message: str,
                       symbol: str | None = None, action: str | None = None,
                       details: dict[str, Any] | None = None) -> None:
        risk_events.append({
            "event_id": f"re-{len(risk_events) + 1:05d}", "ts_utc": ts_utc, "session_date": day,
            "mode": mode, "severity": severity, "rule": rule, "symbol": symbol,
            "message": message, "action": action,
            "details_json": json.dumps(details or {}),
        })

    worst_day = min(session_dates, key=lambda d: daily_all_by_day[d]["net_pnl"])
    worst_row = daily_all_by_day[worst_day]
    worst_loss = -min(0.0, worst_row["net_pnl"])
    worst_ts = ny_ts(worst_day, 14, 32, 10)
    add_risk_event(worst_day, worst_ts, "WARN", "daily_loss_limit",
                   f"Daily net loss reached ${worst_loss:,.0f} ({worst_loss / 3000.0 * 100:.0f}% of the $3,000 daily loss limit).",
                   action="warn_notify", details={"net_pnl": worst_row["net_pnl"], "limit": 3000.0})
    add_risk_event(worst_day, worst_ts + timedelta(minutes=3), "WARN", "stale_quote",
                   "Quote age exceeded 5s for XLK during a volatility spike; new entries paused briefly.",
                   symbol="XLK", action="pause_symbol_entries", details={"quote_age_sec": 7.4})
    add_risk_event(worst_day, worst_ts + timedelta(minutes=4), "ERROR", "reject_streak",
                   "5 consecutive order rejections in 60s (spread too wide) - kill switch evaluated, not triggered.",
                   symbol="QQQ", action="halt_new_entries_5m", details={"reject_streak": 5})
    dd_rows = sorted(all_rows, key=lambda r: r["drawdown"])
    worst_dd_row = dd_rows[0]
    if worst_dd_row["drawdown"] < 0:
        dd_day = worst_dd_row["session_date"]
        add_risk_event(dd_day, ny_ts(dd_day, 15, 5), "WARN", "max_drawdown_limit",
                       f"Drawdown reached ${abs(worst_dd_row['drawdown']):,.0f} "
                       f"({abs(worst_dd_row['drawdown']) / 10000.0 * 100:.0f}% of the $10,000 limit).",
                       action="reduce_size", details={"drawdown": worst_dd_row["drawdown"], "limit": 10000.0})
    mid_day = session_dates[n_days // 2]
    add_risk_event(mid_day, ny_ts(mid_day, 10, 12), "INFO", "position_limit",
                   "XLK position reached 62% of the per-symbol notional limit; new entries sized down.",
                   symbol="XLK", action="size_down", details={"utilization": 0.62})
    add_risk_event(session_dates[5], ny_ts(session_dates[5], 9, 41), "INFO", "event_blackout",
                   "New entries paused around a scheduled macro release (event blackout).",
                   action="blackout_until_10:00", details={"window_min": 45})
    add_risk_event(session_dates[-3], ny_ts(session_dates[-3], 11, 18), "WARN", "max_spread_bps",
                   "XLF spread widened to 18 bps (limit 15 bps); order rejected.",
                   symbol="XLF", action="reject_order", details={"spread_bps": 18.0})
    add_risk_event(latest_day, ny_ts(latest_day, 9, 37), "INFO", "session_start",
                   "Paper session started; all risk checks passed; kill switch inactive.",
                   action="none", details={"mode": mode})
    tables["risk_events"] = sorted(risk_events, key=lambda r: r["ts_utc"])

    ks_day = session_dates[max(0, n_days - 26)]
    ks_ts = ny_ts(ks_day, 11, 4, 22)
    tables["kill_switch_events"] = [
        {
            "event_id": "kse-00001", "ts_utc": ks_ts, "session_date": ks_day, "mode": mode,
            "source": "risk_controller", "reason": "Data feed stale for more than 30s during a volatility spike.",
            "active": False, "resolved_ts": ks_ts + timedelta(minutes=6, seconds=12),
            "resolved_by": "manual_reset",
        },
        {
            "event_id": "kse-00002", "ts_utc": ny_ts(latest_day, 9, 30, 1), "session_date": latest_day,
            "mode": mode, "source": "risk_controller", "reason": "Daily reset: pre-session checks passed.",
            "active": False, "resolved_ts": ny_ts(latest_day, 9, 30, 2), "resolved_by": "system_reset",
        },
    ]
    tables["kill_switch_requests"] = [{
        "request_id": "ksr-demo000000000001", "ts_utc": ks_ts - timedelta(minutes=2),
        "session_date": ks_day, "requested_by": "demo_operator",
        "reason": "Feed looks stale on the dashboard, requesting flatten + halt.",
        "status": "CONSUMED", "source": "dashboard",
    }]

    # -------------------------------------------------------------------- alerts
    alerts: list[dict[str, Any]] = []

    def add_alert(ts_utc: datetime, severity: str, category: str, message: str,
                  channel: str = "console", sent: bool = True, error: str | None = None) -> None:
        day = ts_utc.astimezone(NY).date()
        alerts.append({
            "alert_id": f"al-{len(alerts) + 1:05d}", "ts_utc": ts_utc, "session_date": day,
            "channel": channel, "severity": severity, "category": category, "message": message,
            "sent": sent, "error": error, "mode": mode,
        })

    add_alert(worst_ts, "WARN", "risk", "Daily loss warning: daily loss reached 80% of limit.", channel="telegram", sent=False, error="Telegram not configured (demo)")
    add_alert(worst_ts + timedelta(minutes=3), "WARN", "execution", "Order rejected: spread too wide (XLK).", channel="console")
    add_alert(worst_ts + timedelta(minutes=4), "ERROR", "execution", "Reject streak: 5 rejections within 60 seconds.", channel="telegram", sent=False, error="Telegram not configured (demo)")
    add_alert(ny_ts(ks_day, 11, 4, 22), "ERROR", "risk", "Kill switch tripped: data feed stale > 30s.", channel="email", sent=True)
    add_alert(ny_ts(ks_day, 11, 10, 34), "INFO", "risk", "Kill switch reset manually; paper session resumed.", channel="email", sent=True)
    stag_day = session_dates[max(0, n_days - 12)]
    add_alert(ny_ts(stag_day, 12, 45), "WARN", "stagnation", "No signals or trades for 30 minutes (threshold 25 min) - stagnation warning.", channel="console")
    add_alert(ny_ts(session_dates[max(0, n_days - 20)], 10, 16), "WARN", "data_feed", "Data feed disconnected; reconnected after 8s.", channel="console")
    add_alert(ny_ts(session_dates[max(0, n_days - 17)], 14, 2), "WARN", "broker", "Broker API latency spike (p99 1,850 ms).", channel="console")
    add_alert(ny_ts(session_dates[max(0, n_days - 9)], 9, 32), "INFO", "system", "Session started in PAPER mode; risk limits loaded.", channel="console")
    add_alert(ny_ts(latest_day, 9, 30, 30), "INFO", "system", "Daily pre-market checks passed (data, broker, risk).", channel="console")
    add_alert(ny_ts(latest_day, 11, 22), "WARN", "stagnation", "Strategy ml_ensemble produced no signals for 25 minutes.", channel="console")
    add_alert(ny_ts(latest_day, 14, 48), "WARN", "broker", "Broker API latency elevated (p99 720 ms).", channel="console")
    add_alert(ny_ts(latest_day, 15, 57), "INFO", "system", "Session ended; reconciliation OK; 0 open orders.", channel="console")
    add_alert(ny_ts(latest_day, 16, 1), "WARN", "system", "Alert channel 'telegram' is not configured; alerts logged only.", channel="console")
    tables["alerts"] = alerts

    # ---------------------------------------------------------------------- logs
    logs: list[dict[str, Any]] = []

    def add_log(ts_utc: datetime, level: str, component: str, message: str) -> None:
        logs.append({
            "log_id": f"lg-{len(logs) + 1:05d}", "ts_utc": ts_utc,
            "session_date": ts_utc.astimezone(NY).date(), "level": level,
            "component": component, "message": message, "mode": mode,
        })

    for offset, day in enumerate(session_dates):
        add_log(ny_ts(day, 9, 25), "INFO", "risk", "Pre-session risk checks passed; limits loaded from risk.yaml.")
        add_log(ny_ts(day, 9, 26), "INFO", "feed", "Market data feed connected (synthetic provider, demo).")
        add_log(ny_ts(day, 9, 27), "INFO", "broker", "Broker adapter ready (paper simulation).")
        if offset % 3 == 0:
            add_log(ny_ts(day, 9, 31), "INFO", "strategies", "Signals generated across 5 strategies.")
        if offset % 4 == 0:
            add_log(ny_ts(day, 11, 12), "WARN", "feed", "Quote latency spike: 420 ms (p99); recovered within 2s.")
        if offset % 5 == 0:
            add_log(ny_ts(day, 13, 7), "WARN", "execution", "Order rejected: spread_too_wide; retrying later.")
        if _is_stress_day(day, session_dates):
            add_log(ny_ts(day, 14, 32, 11), "WARN", "risk", "Daily loss warning threshold reached.")
            add_log(ny_ts(day, 14, 36, 5), "ERROR", "execution", "Reject streak detected; entries halted for 5 minutes.")
        add_log(ny_ts(day, 16, 2), "INFO", "monitoring", "EOD summary written; reconciliation OK.")

    # Latest-session recent logs (kept fresh for the Health page).
    add_log(ny_ts(latest_day, 15, 58), "INFO", "portfolio", "Positions marked to close; PnL snapshot written.")
    add_log(datetime.now(UTC) - timedelta(seconds=45), "INFO", "monitoring", "Heartbeat published; dashboard read-only connection OK.")
    tables["logs"] = sorted(logs, key=lambda r: r["ts_utc"])

    # -------------------------------------------------------------- system health
    health_rows: list[dict[str, Any]] = []
    components = {
        "data_feed": ("OK", 28.0, "Feed streaming normally (synthetic feed, demo)"),
        "broker": ("WARN", 240.0, "Elevated broker API latency (demo warning)"),
        "risk_engine": ("OK", 6.0, "Risk checks running"),
        "execution_gateway": ("OK", 14.0, "Paper execution gateway ready"),
        "strategy_engine": ("OK", 11.0, "All strategies evaluated"),
        "heartbeat": ("OK", None, "Runtime heartbeat"),
    }
    # Historical bars on the last 3 sessions every 15 minutes.
    for day in session_dates[-3:]:
        for ts in pd.date_range("09:30", "16:00", freq="15min"):
            ts_utc = ts.to_pydatetime().replace(tzinfo=NY).astimezone(UTC)
            for comp, (base_status, base_lat, _msg) in components.items():
                status = base_status
                if rng.random() < 0.06:
                    status = "WARN"
                if status == "WARN":
                    message = "Latency spike / warning sampled (demo)"
                else:
                    message = "Nominal"
                latency = None if base_lat is None else round(max(1.0, rng.normal(base_lat * (2.0 if status == "WARN" else 1.0), max(1.0, base_lat * 0.25))), 1)
                health_rows.append({
                    "component": comp, "ts_utc": ts_utc, "session_date": day, "status": status,
                    "latency_ms": latency, "message": message,
                    "details_json": json.dumps({"demo": True}), "mode": mode,
                })
    # Fresh records "now" so the header status is meaningful during testing.
    now = datetime.now(UTC)
    for comp, (status, latency, message) in components.items():
        health_rows.append({
            "component": comp, "ts_utc": now - timedelta(seconds=8 if comp == "heartbeat" else 15),
            "session_date": latest_day,
            "status": status,
            "latency_ms": None if latency is None else round(float(latency), 1),
            "message": message, "details_json": json.dumps({"demo": True}), "mode": mode,
        })
    tables["system_health"] = health_rows

    # ----------------------------------------------------------------- system mode
    tables["system_mode"] = [{
        "id": 1, "mode": mode, "updated_ts": now - timedelta(days=3, hours=2),
        "updated_by": "risk_controller",
    }]

    # Latest portfolio curve is consistent with positions.
    return dict(tables)


def _portfolio_peaks(session_dates: list[date], daily_all_by_day: dict[date, dict[str, Any]]) -> list[dict[str, Any]]:
    """Cumulative portfolio PnL peaks from the seeded 'ALL' rows."""
    out = []
    cum = 0.0
    for d in session_dates:
        cum += daily_all_by_day[d]["net_pnl"]
        out.append({"day": d, "cum": cum})
    return out


def seed_database(cfg: DashboardConfig, *, db_url: str | None = None, days: int = 90,
                  mode: str = "PAPER", reset: bool = False, seed: int = 51) -> dict[str, int]:
    """Generate data and write it to the configured dashboard database."""
    url = db_url or cfg.database_url
    resolved = resolve_database_url(url, cfg.dashboard_dir)
    if resolved.startswith("sqlite:///"):
        from pathlib import Path

        file_part = resolved[len("sqlite:///"):].split("?", 1)[0]
        if file_part and file_part != ":memory:":
            Path(file_part).parent.mkdir(parents=True, exist_ok=True)
    engine = make_engine(resolved, read_only=False, timeout_seconds=cfg.query_timeout_seconds,
                         base_dir=cfg.dashboard_dir)
    try:
        if reset:
            schema.drop_schema(engine)
            schema.create_schema(engine)
        else:
            schema.create_schema(engine)
        tables = generate_dataset(days=days, mode=mode.upper(), starting_capital=cfg.starting_capital, seed=seed)
        with engine.begin() as conn:
            _clear_tables(conn)
            for name, rows in tables.items():
                if not rows:
                    continue
                table = schema.metadata.tables[name]
                normalized = [_normalize_row(table, row) for row in rows]
                conn.execute(table.insert(), normalized)
        return {name: len(rows) for name, rows in tables.items()}
    finally:
        engine.dispose()


def _normalize_row(table: Any, row: dict[str, Any]) -> dict[str, Any]:
    """Fill defaults / coerce booleans for tables with server-side defaults."""
    out: dict[str, Any] = {}
    for col in table.columns:
        if col.name in row:
            out[col.name] = row[col.name]
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Seed realistic demo data into the dashboard schema.")
    parser.add_argument("--db", default=None, help="SQLAlchemy URL (default: dashboard/config.yaml or env)")
    parser.add_argument("--days", type=int, default=90, help="Number of business days of history (default 90)")
    parser.add_argument("--mode", default="PAPER", choices=["PAPER", "BACKTEST", "LIVE"], help="Trading mode label")
    parser.add_argument("--seed", type=int, default=51, help="Random seed")
    parser.add_argument("--reset", action="store_true", help="Drop and recreate dashboard tables and views first")
    parser.add_argument("--config", default=None, help="Path to config.yaml")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    counts = seed_database(cfg, db_url=args.db, days=max(20, args.days), mode=args.mode,
                           reset=args.reset, seed=args.seed)
    print("Seeded dashboard demo data:")
    for name, count in counts.items():
        print(f"  {name:<24} {count:>7} rows")
    print("Done. Start the dashboard with: streamlit run streamlit_app.py")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
