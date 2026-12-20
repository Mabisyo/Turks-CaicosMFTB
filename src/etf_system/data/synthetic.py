"""Deterministic synthetic US ETF intraday data generator.

This exists ONLY for development and automated testing when no market-data
credentials are available. Rows are tagged ``source='synthetic'`` and must
never be mistaken for market data or used to justify LIVE trading. The process
includes an Ornstein-Uhlenbeck mean-reverting component and cointegrated pairs,
so mean-reversion strategies will legitimately look profitable on it -- that is
a property of the generator, not evidence of alpha.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from ..timeutils import ET, UTC, ExchangeCalendar
from .corporate_actions import (
    DIVIDEND,
    SPLIT,
    CorporateAction,
    actions_to_frame,
    adjust_bars,
    raw_multiplier,
)

# symbol -> generation parameters
# start: initial price, beta: market beta, idio: daily idio vol,
# adv: average daily shares, spread_bps: typical quoted spread,
# mr_std: stationary std of the OU deviation in log-price, mr_theta: per-bar mean reversion
# pair_group: members share the same fair-value process (cointegrated pairs)
DEFAULT_SYMBOL_PARAMS: dict[str, dict[str, Any]] = {
    "SPY": dict(start=520.00, beta=1.00, idio=0.0, adv=70_000_000, spread_bps=0.35, mr_std=0.0009, mr_theta=0.025, pair_group="sp500"),
    "IVV": dict(start=522.50, beta=1.00, idio=0.0, adv=6_000_000, spread_bps=0.55, mr_std=0.0009, mr_theta=0.025, pair_group="sp500"),
    "VOO": dict(start=478.00, beta=1.00, idio=0.0, adv=5_500_000, spread_bps=0.60, mr_std=0.0009, mr_theta=0.025, pair_group="sp500"),
    "QQQ": dict(start=450.00, beta=1.12, idio=0.0, adv=35_000_000, spread_bps=0.40, mr_std=0.0011, mr_theta=0.022, pair_group="nasdaq100"),
    "QQQM": dict(start=185.00, beta=1.12, idio=0.0, adv=3_500_000, spread_bps=0.90, mr_std=0.0011, mr_theta=0.022, pair_group="nasdaq100"),
    "IWM": dict(start=205.00, beta=1.18, idio=0.0040, adv=28_000_000, spread_bps=0.70, mr_std=0.0014, mr_theta=0.022, pair_group=None),
    "DIA": dict(start=395.00, beta=0.95, idio=0.0025, adv=3_200_000, spread_bps=0.90, mr_std=0.0010, mr_theta=0.020, pair_group=None),
    "XLK": dict(start=225.00, beta=1.15, idio=0.0055, adv=6_000_000, spread_bps=0.95, mr_std=0.0013, mr_theta=0.022, pair_group=None),
    "XLF": dict(start=42.00, beta=1.05, idio=0.0040, adv=35_000_000, spread_bps=0.75, mr_std=0.0012, mr_theta=0.025, pair_group=None),
    "XLE": dict(start=90.00, beta=0.85, idio=0.0060, adv=14_000_000, spread_bps=0.80, mr_std=0.0014, mr_theta=0.022, pair_group=None),
    "XLV": dict(start=140.00, beta=0.72, idio=0.0035, adv=8_500_000, spread_bps=0.85, mr_std=0.0012, mr_theta=0.025, pair_group=None),
    "XLI": dict(start=128.00, beta=1.02, idio=0.0035, adv=4_500_000, spread_bps=1.10, mr_std=0.0011, mr_theta=0.020, pair_group=None),
    "XLY": dict(start=190.00, beta=1.10, idio=0.0045, adv=3_800_000, spread_bps=1.10, mr_std=0.0012, mr_theta=0.020, pair_group=None),
    "XLP": dict(start=78.00, beta=0.55, idio=0.0025, adv=9_000_000, spread_bps=0.95, mr_std=0.0010, mr_theta=0.022, pair_group=None),
    "XLU": dict(start=70.00, beta=0.55, idio=0.0030, adv=15_000_000, spread_bps=0.90, mr_std=0.0011, mr_theta=0.022, pair_group=None),
    "XLB": dict(start=92.00, beta=0.95, idio=0.0040, adv=5_500_000, spread_bps=1.05, mr_std=0.0011, mr_theta=0.020, pair_group=None),
    "XLRE": dict(start=40.00, beta=0.90, idio=0.0035, adv=7_000_000, spread_bps=1.00, mr_std=0.0011, mr_theta=0.022, pair_group=None),
}

# (month, day, amount) recurring synthetic distributions
DEFAULT_DIVIDEND_SCHEDULE: dict[str, list[tuple[int, int, float]]] = {
    "SPY": [(3, 21, 1.70), (6, 20, 1.75), (9, 19, 1.78), (12, 19, 1.80)],
    "IVV": [(3, 26, 1.62), (6, 27, 1.68)],
    "VOO": [(3, 27, 1.74), (6, 30, 1.79)],
    "QQQ": [(3, 21, 0.72), (6, 23, 0.75)],
    "QQQM": [(3, 21, 0.28), (6, 23, 0.30)],
    "DIA": [(3, 14, 0.48), (6, 13, 0.51)],
    "XLF": [(3, 21, 0.19), (6, 20, 0.21)],
    "XLV": [(3, 21, 0.55), (6, 20, 0.57)],
    "XLK": [(3, 21, 0.36), (6, 20, 0.39)],
    "XLE": [(3, 21, 0.66), (6, 20, 0.69)],
}


def synthetic_corporate_actions(symbols: Sequence[str], start: date, end: date) -> list[CorporateAction]:
    """Recurring synthetic dividends in the date range plus one 2:1 XLK split."""
    actions: list[CorporateAction] = []
    for sym in symbols:
        for (month, day, amount) in DEFAULT_DIVIDEND_SCHEDULE.get(sym, []):
            for year in range(start.year, end.year + 1):
                try:
                    ex = date(year, month, day)
                except ValueError:
                    continue
                if start < ex <= end:
                    actions.append(
                        CorporateAction(sym, ex, DIVIDEND, amount, dividend_type="cash", source="synthetic",
                                        pay_date=ex + timedelta(days=10))
                    )
    split_date = date(2025, 4, 15)
    if "XLK" in symbols and start < split_date <= end:
        actions.append(CorporateAction("XLK", split_date, SPLIT, 2.0, source="synthetic"))
    return sorted(actions, key=lambda a: (a.ex_date, a.symbol))


def generate_synthetic_data(
    symbols: Sequence[str] | None = None,
    *,
    n_days: int = 120,
    end_date: date | str = "2025-06-30",
    seed: int = 7,
    calendar: ExchangeCalendar | None = None,
    bar_minutes: int = 1,
    include_splits: bool = True,
) -> dict[str, pd.DataFrame]:
    """Generate raw + adjusted bars, quotes, corporate actions and instruments.

    Returns a dict with keys ``bars`` (raw and adjusted stacked), ``quotes``,
    ``corporate_actions``, ``instruments``.
    """
    cal = calendar or ExchangeCalendar()
    if isinstance(end_date, str):
        end_date = date.fromisoformat(end_date)
    symbols = list(symbols or ["SPY", "QQQ", "IWM", "DIA", "XLK", "XLF", "XLE", "XLV"])
    for s in symbols:
        if s not in DEFAULT_SYMBOL_PARAMS:
            DEFAULT_SYMBOL_PARAMS[s] = dict(
                start=100.0, beta=1.0, idio=0.003, adv=3_000_000, spread_bps=1.5,
                mr_std=0.0012, mr_theta=0.02, pair_group=None,
            )
    rng = np.random.default_rng(seed)

    all_days: list[date] = []
    d = end_date
    while len(all_days) < n_days:
        if cal.is_trading_day(d):
            all_days.append(d)
        d -= timedelta(days=1)
    all_days.sort()
    start = all_days[0]

    # State per symbol / pair group carried across days.
    lp_prev: dict[str, float] = {s: float(np.log(DEFAULT_SYMBOL_PARAMS[s]["start"])) for s in symbols}
    x_prev: dict[str, float] = {s: 0.0 for s in symbols}
    group_fair_prev: dict[str, float] = {}
    carried = np.zeros(len(symbols))
    vol_state = 0.0
    daily_sigma = 0.010
    is_first_day = True

    bars_parts: list[pd.DataFrame] = []
    quote_parts: list[pd.DataFrame] = []
    ingested_at = datetime(2025, 7, 1, tzinfo=UTC)

    for day in all_days:
        ts_list = cal.bar_timestamps_utc(day, bar_minutes)
        L = len(ts_list)
        ts_utc = pd.DatetimeIndex(ts_list).tz_convert("UTC")
        ts_et = ts_utc.tz_convert("America/New_York")

        # --- market factor for the day -------------------------------------
        vol_state = 0.92 * vol_state + 0.30 * rng.standard_normal()
        vol_mult = float(np.exp(0.22 * vol_state))
        if rng.random() < 0.03:
            vol_mult *= 1.9
        sigma_bar = daily_sigma / np.sqrt(390.0) * vol_mult
        z_mkt = rng.standard_normal(L)
        r_mkt = sigma_bar * z_mkt
        # overnight gap in the first bar (large relative to a single bar)
        r_mkt[0] += rng.normal(0.0, 0.0035) + 0.0002
        # slow intraday drift regimes
        drift = rng.normal(0.0, 0.00012)
        r_mkt += drift

        # OU market deviation
        theta_m = 0.03
        sig_xm = 0.0005
        x_mkt = np.zeros(L)
        xm_prev = x_prev.get("__mkt__", 0.0)
        for t in range(L):
            xm_prev = np.exp(-theta_m) * xm_prev + sig_xm * np.sqrt(1 - np.exp(-2 * theta_m)) * rng.standard_normal()
            x_mkt[t] = xm_prev
        x_prev["__mkt__"] = xm_prev

        # --- per symbol -----------------------------------------------------
        closes: dict[str, np.ndarray] = {}
        opens: dict[str, np.ndarray] = {}
        vols: dict[str, np.ndarray] = {}
        t_idx = np.arange(L, dtype=float)
        u_shape = 1.0 + 1.8 * np.exp(-t_idx / 25.0) + 1.1 * np.exp(-(L - 1 - t_idx) / 22.0)
        for s in symbols:
            p = DEFAULT_SYMBOL_PARAMS[s]
            beta = float(p["beta"])
            group = p.get("pair_group")
            if group is not None:
                # Shared fair-value process across the pair group.
                if group not in group_fair_prev:
                    group_fair_prev[group] = 0.0
                # tracking noise keeps pair spreads stationary
                tracking = 0.00006 * rng.standard_normal(L)
                f_inc = beta * r_mkt + tracking
                cum = np.cumsum(f_inc)
                fair_start = group_fair_prev[group]
                group_fair_prev[group] = fair_start + float(cum[-1])
                # anchor log-price at previous close minus previous OU state
                base_log = lp_prev[s] - x_prev[s]
                f_abs = base_log + cum
            else:
                idio_bar = float(p["idio"]) / np.sqrt(390.0)
                idio = idio_bar * rng.standard_normal(L)
                idio[0] += rng.normal(0.0, 0.12 * float(p["idio"]) + 0.0008)
                cum = np.cumsum(beta * r_mkt + idio)
                f_abs = (lp_prev[s] - x_prev[s]) + cum
            # OU deviation
            theta = float(p["mr_theta"])
            sigx = float(p["mr_std"])
            phi = float(np.exp(-theta))
            zx = rng.standard_normal(L)
            x_series = np.empty(L)
            xv = x_prev[s]
            for t in range(L):
                xv = phi * xv + sigx * np.sqrt(1 - phi * phi) * zx[t]
                x_series[t] = xv
            x_prev[s] = float(xv)
            lp = f_abs + x_series
            close = np.maximum(np.exp(lp).round(2), 0.5)
            # Open of the first bar sits between the prior close and the first
            # close (overnight gap); later bars open at the previous close.
            open_ = np.empty(L)
            open_[0] = max(0.5, round(float(np.exp(lp_prev[s] + 0.55 * (lp[0] - lp_prev[s]))), 2))
            open_[1:] = close[:-1]
            base_minute = float(p["adv"]) * bar_minutes / 390.0
            volume = base_minute * u_shape * rng.lognormal(-0.18, 0.55, L)
            volume *= 1.0 + 0.8 * np.abs(z_mkt)
            volume = np.maximum(100.0, np.round(volume))
            closes[s] = close
            opens[s] = open_
            vols[s] = volume
            lp_prev[s] = float(np.log(close[-1]))

        n_sym = len(symbols)
        O = np.column_stack([opens[s] for s in symbols])
        C = np.column_stack([closes[s] for s in symbols])
        V = np.column_stack([vols[s] for s in symbols])
        wick_scale = 0.00035 * vol_mult
        wicks = np.abs(rng.standard_normal((L, n_sym))) * C * wick_scale
        H = np.maximum(O, C) + wicks
        Lo = np.maximum(0.01, np.minimum(O, C) - wicks)
        H = H.round(2)
        Lo = Lo.round(2)
        H = np.maximum.reduce([H, O, C])
        Lo = np.minimum.reduce([Lo, O, C])
        vwap = ((H + Lo + C + O) / 4.0).round(4)
        trades = np.maximum(1, np.round(V / (180.0 * rng.lognormal(0, 0.4, (L, n_sym))))).astype(int)

        # Tiling tz-aware timestamps: keep UTC tz on the resulting columns.
        ts_naive = ts_utc.tz_convert("UTC").tz_localize(None).to_numpy()
        tiled_utc = pd.DatetimeIndex(np.tile(ts_naive, n_sym)).tz_localize("UTC")
        day_df = pd.DataFrame(
            {
                "symbol": np.repeat(symbols, L),
                "interval": f"{bar_minutes}m",
                "ts_utc": tiled_utc,
                "ts_et": tiled_utc.tz_convert(ET),
                "session_date": day,
                "open": O.T.ravel(),
                "high": H.T.ravel(),
                "low": Lo.T.ravel(),
                "close": C.T.ravel(),
                "volume": V.T.ravel(),
                "vwap": vwap.T.ravel(),
                "trades": trades.T.ravel(),
                "is_adjusted": False,
                "adj_factor": 1.0,
                "source": "synthetic",
                "ingested_at": ingested_at,
            }
        )
        bars_parts.append(day_df)

        # --- quotes at each bar close ------------------------------------------
        hs_bps = np.array([DEFAULT_SYMBOL_PARAMS[s]["spread_bps"] for s in symbols])[None, :] / 2.0 / 1e4
        widen = (1.0 + 1.5 * (rng.random((L, n_sym)) < 0.02))
        half_spread = np.maximum(0.01, C * hs_bps * widen)
        bid = np.floor((C - half_spread) * 100.0) / 100.0
        ask = np.ceil((C + half_spread) * 100.0) / 100.0
        ask = np.maximum(ask, bid + 0.01)
        adv_minute = np.array([DEFAULT_SYMBOL_PARAMS[s]["adv"] for s in symbols])[None, :] / 390.0
        bid_size = np.maximum(100.0, np.round(adv_minute * 0.35 * rng.lognormal(0, 0.6, (L, n_sym)) / 100.0) * 100.0)
        ask_size = np.maximum(100.0, np.round(adv_minute * 0.35 * rng.lognormal(0, 0.6, (L, n_sym)) / 100.0) * 100.0)
        q_ts = (ts_utc + pd.Timedelta(minutes=bar_minutes)).tz_convert("UTC")
        q_naive = q_ts.tz_localize(None).to_numpy()
        quote_parts.append(
            pd.DataFrame(
                {
                    "symbol": np.repeat(symbols, L),
                    "ts_utc": pd.DatetimeIndex(np.tile(q_naive, n_sym)).tz_localize("UTC"),
                    "bid": bid.T.ravel(),
                    "ask": ask.T.ravel(),
                    "bid_size": bid_size.T.ravel(),
                    "ask_size": ask_size.T.ravel(),
                    "last": C.T.ravel(),
                    "exchange": "SYNTH",
                    "source": "synthetic",
                }
            )
        )
        is_first_day = False

    raw_bars = pd.concat(bars_parts, ignore_index=True)
    quotes = pd.concat(quote_parts, ignore_index=True)
    quotes = quotes.sort_values(["ts_utc", "symbol"]).reset_index(drop=True)
    raw_bars = raw_bars.sort_values(["ts_utc", "symbol"]).reset_index(drop=True)

    actions = synthetic_corporate_actions(symbols, start, end_date) if include_splits else []
    raw_bars = _apply_actions_to_raw_bars(raw_bars, actions, cal)
    if actions and not quotes.empty:
        # Quotes must track the *raw execution* price series: apply the same split
        # and ex-dividend drops as the raw bars. Generated quote timestamps are the
        # bar-close instants (bar open + bar_minutes) and ``last`` is the unadjusted
        # close of that bar, so the scaling factor is raw_close / last.
        rb = raw_bars[["symbol", "ts_utc", "close"]].copy()
        rb["quote_ts"] = pd.to_datetime(rb["ts_utc"], utc=True) + pd.Timedelta(minutes=bar_minutes)
        rb = rb.rename(columns={"close": "raw_close"})
        quotes = quotes.merge(
            rb[["symbol", "quote_ts", "raw_close"]],
            left_on=["symbol", "ts_utc"], right_on=["symbol", "quote_ts"], how="left",
        )
        has_raw = quotes["raw_close"].notna() & (quotes["last"] > 0)
        mult = np.where(has_raw, quotes["raw_close"] / quotes["last"], 1.0)
        quotes["bid"] = np.maximum(0.01, (quotes["bid"].to_numpy(dtype=float) * mult).round(2))
        quotes["ask"] = (quotes["ask"].to_numpy(dtype=float) * mult).round(2)
        quotes["last"] = np.where(has_raw, quotes["raw_close"], quotes["last"])
        quotes["last"] = quotes["last"].astype(float).round(2)
        quotes["ask"] = np.maximum(quotes["ask"], quotes["bid"] + 0.01).round(2)
        quotes = quotes.drop(columns=["raw_close", "quote_ts"])
        quotes = quotes.sort_values(["ts_utc", "symbol"]).reset_index(drop=True)
    adjusted_bars = adjust_bars(raw_bars, actions)
    bars = pd.concat([raw_bars, adjusted_bars], ignore_index=True)
    bars = bars.sort_values(["symbol", "ts_utc", "is_adjusted"]).reset_index(drop=True)

    instruments = pd.DataFrame(
        [
            {
                "symbol": s,
                "name": f"{s} synthetic ETF",
                "asset_class": "ETF",
                "sector": "Synthetic",
                "group_name": DEFAULT_SYMBOL_PARAMS[s].get("pair_group"),
                "leveraged": False,
                "inverse": False,
                "etn": False,
                "expense_ratio": 0.1,
                "active": True,
            }
            for s in symbols
        ]
    )
    return {
        "bars": bars,
        "quotes": quotes,
        "corporate_actions": actions_to_frame(actions),
        "instruments": instruments,
    }


def _apply_actions_to_raw_bars(bars: pd.DataFrame, actions: Sequence[CorporateAction], cal: ExchangeCalendar) -> pd.DataFrame:
    """Apply splits and ex-dividend drops to a contiguous raw price series."""
    if not actions or bars.empty:
        return bars
    out = bars.copy()
    by_symbol_actions: dict[str, list[CorporateAction]] = {}
    for a in actions:
        by_symbol_actions.setdefault(a.symbol, []).append(a)
    for symbol, acts in by_symbol_actions.items():
        idx_all = out.index[out["symbol"] == symbol]
        if len(idx_all) == 0:
            continue
        sub = out.loc[idx_all].sort_values("ts_utc")
        ts = sub["ts_utc"].dt.tz_convert("UTC").dt.tz_localize(None).to_numpy()
        close = sub["close"].to_numpy(dtype=float)
        mult = np.ones(len(sub))
        for a in sorted(acts, key=lambda x: x.ex_date):
            # bars on/after the ex-date open carry the adjusted raw price
            ex_open_utc = pd.Timestamp(cal.session_open(a.ex_date)).tz_convert("UTC").tz_localize(None).to_datetime64()
            idx = int(np.searchsorted(ts, ex_open_utc, side="left"))
            if idx <= 0 or idx >= len(sub):
                continue
            # Raw close immediately before this ex-date (includes any earlier actions).
            prev_close = float(close[idx - 1] * mult[idx - 1])
            m = raw_multiplier(a, prev_close)
            mult[idx:] *= m
            if a.action_type == SPLIT:
                vols = sub["volume"].to_numpy(dtype=float, copy=True)
                vols[idx:] = np.round(vols[idx:] * a.value)
                sub = sub.copy()
                sub["volume"] = vols
        for col in ("open", "high", "low", "close", "vwap"):
            vals = sub[col].to_numpy(dtype=float) * mult
            sub[col] = np.round(vals, 4 if col == "vwap" else 2)
        sub["high"] = np.maximum.reduce([sub["high"], sub["open"], sub["close"]])
        sub["low"] = np.minimum.reduce([sub["low"], sub["open"], sub["close"]])
        out.loc[sub.index, ["open", "high", "low", "close", "vwap", "volume"]] = sub[
            ["open", "high", "low", "close", "vwap", "volume"]
        ]
    return out.sort_values(["ts_utc", "symbol"]).reset_index(drop=True)
