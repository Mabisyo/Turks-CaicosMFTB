"""Causal feature-matrix construction and forward-return labels for ML models.

Only information available at each bar's close (and on prior bars) is used.
Every indicator is computed by the compiled C++ core so the ML research and
live paths share identical math.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from .. import core_bridge as cb
from ..strategies._common import (
    base_slippage_bps,
    commission_per_share,
    fallback_spread_bps,
    row_clock,
)
from ..timeutils import ET

TECHNICAL_COLUMNS = [
    "ret_1", "sma_20", "sma_50", "ema_12", "rsi_14", "macd", "macd_signal", "macd_hist",
    "bb_pctb", "bb_bandwidth", "vol_ratio", "vwap_dev_pct", "realized_vol_30",
    "px_sma20", "px_sma50", "sma_20_50", "range_pct", "log_volume", "vol_ma_20",
]
ORDERBOOK_COLUMNS = ["spread_bps", "book_imbalance"]
TIME_COLUMNS = ["time_of_day", "minutes_since_open"]
LEGACY_COLUMNS = ["legacy_score"]
FUNDAMENTAL_COLUMNS = ["forward_pe", "pb", "beta", "dividend_yield", "profit_margin"]
PAIR_COLUMNS = ["pair_z"]
MARKET_COLUMNS = ["mkt_ret_1", "mkt_vol_30", "xs_mean_ret_1", "xs_disp_ret_1", "xs_mean_rvol"]


def _sorted_work(features: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    work = features.copy().reset_index(drop=True)
    n = len(work)
    work["_orig"] = np.arange(n, dtype=int)
    work["symbol"] = work["symbol"].astype(str).str.upper()
    work["ts_utc"] = pd.to_datetime(work["ts_utc"], utc=True)
    if "session_date" not in work.columns:
        work["session_date"] = work["ts_utc"].dt.tz_convert(ET).dt.date
    srt = work.sort_values(["symbol", "ts_utc"], kind="mergesort").reset_index(drop=True)
    return srt, srt["_orig"].to_numpy(dtype=int)


def _ensure_columns(srt: pd.DataFrame) -> pd.DataFrame:
    """Add any base technical/session columns missing from lightweight test frames."""
    g = srt.copy()
    n = len(g)
    for col in ("ret_1", "sma_20", "sma_50", "ema_12", "rsi_14", "macd", "macd_signal", "macd_hist",
                "bb_pctb", "bb_bandwidth", "vol_ratio", "vwap_dev_pct", "realized_vol_30",
                "vwap_session", "spread_bps", "book_imbalance", "minutes_since_open", "time_of_day"):
        if col not in g.columns:
            g[col] = np.nan
        else:
            g[col] = pd.to_numeric(g[col], errors="coerce")
    # bars columns
    if "close" not in g.columns:
        raise ValueError("ML features require a 'close' column")
    for col in ("open", "high", "low", "volume"):
        if col not in g.columns:
            g[col] = np.nan
        else:
            g[col] = pd.to_numeric(g[col], errors="coerce")
    if "symbol" not in g.columns:
        raise ValueError("ML features require a 'symbol' column")
    return g


def build_ml_features(features: pd.DataFrame, cfg: Mapping[str, Any] | None = None) -> pd.DataFrame:
    """Return the causal ML feature matrix in the *input row order*.

    Column selection follows ``ml.features`` flags (technical, orderbook,
    time_of_day, legacy_score, fundamentals_context, pair_zscore, market_regime).
    """
    if features is None or features.empty:
        return pd.DataFrame()
    cfg = cfg or {}
    ml_cfg = cfg.get("ml") or {}
    flags = ml_cfg.get("features") or {}
    srt, orig = _sorted_work(features)
    srt = _ensure_columns(srt)
    n = len(srt)
    sym = srt["symbol"].to_numpy()
    close_s = srt["close"].to_numpy(dtype=float)
    vol_s = srt["volume"].to_numpy(dtype=float)

    # buffers in sorted order, scattered to original order at the end
    arr: dict[str, np.ndarray] = {}

    def put(name: str, vals: np.ndarray, pos: np.ndarray) -> None:
        buf = arr.setdefault(name, np.full(n, np.nan, dtype=float))
        buf[pos] = vals

    unique_syms = pd.unique(sym)
    for s in unique_syms:
        pos = np.flatnonzero(sym == s)
        g = srt.iloc[pos]
        c = g["close"].to_numpy(dtype=float)
        o = g["open"].to_numpy(dtype=float)
        h = g["high"].to_numpy(dtype=float)
        l = g["low"].to_numpy(dtype=float)
        v = g["volume"].to_numpy(dtype=float)

        def existing(col: str) -> np.ndarray | None:
            if col not in g.columns:
                return None
            a = g[col].to_numpy(dtype=float)
            return a if np.isfinite(a).any() else None

        ret = existing("ret_1")
        if ret is None:
            ret = cb.log_returns(c)
        put("ret_1", ret, pos)

        sma20 = existing("sma_20")
        if sma20 is None:
            sma20 = cb.sma(c, 20)
        put("sma_20", sma20, pos)
        sma50 = existing("sma_50")
        if sma50 is None:
            sma50 = cb.sma(c, 50)
        put("sma_50", sma50, pos)
        ema12 = existing("ema_12")
        if ema12 is None:
            ema12 = cb.ema(c, 12)
        put("ema_12", ema12, pos)
        rsi14 = existing("rsi_14")
        if rsi14 is None:
            rsi14 = cb.rsi(c, 14)
        put("rsi_14", rsi14, pos)

        macd_l = existing("macd")
        macd_s = existing("macd_signal")
        macd_h = existing("macd_hist")
        if macd_l is None or macd_s is None or macd_h is None:
            ml_, ms_, mh_ = cb.macd(c, 12, 26, 9)
            macd_l = ml_ if macd_l is None else macd_l
            macd_s = ms_ if macd_s is None else macd_s
            macd_h = mh_ if macd_h is None else macd_h
        put("macd", macd_l, pos)
        put("macd_signal", macd_s, pos)
        put("macd_hist", macd_h, pos)

        pctb = existing("bb_pctb")
        bw = existing("bb_bandwidth")
        if pctb is None or bw is None:
            _mid, _up, _lo, pctb_, bw_ = cb.bollinger(c, 20, 2.0)
            pctb = pctb_ if pctb is None else pctb
            bw = bw_ if bw is None else bw
        put("bb_pctb", pctb, pos)
        put("bb_bandwidth", bw, pos)

        vr = existing("vol_ratio")
        if vr is None:
            with np.errstate(divide="ignore", invalid="ignore"):
                vr = cb.volume_ratio(v, 20)
        put("vol_ratio", vr, pos)

        vwap = existing("vwap_session")
        if vwap is None:
            with np.errstate(divide="ignore", invalid="ignore"):
                vwap = cb.rolling_vwap(c, v, 20)
        with np.errstate(divide="ignore", invalid="ignore"):
            vwap_dev = existing("vwap_dev_pct")
            if vwap_dev is None:
                vwap_dev = c / vwap - 1.0
        put("vwap_dev_pct", vwap_dev, pos)

        rvol = existing("realized_vol_30")
        if rvol is None:
            rvol = cb.realized_vol(cb.log_returns(c), 30, 252.0 * 390.0, 1)
        put("realized_vol_30", rvol, pos)

        with np.errstate(divide="ignore", invalid="ignore"):
            put("px_sma20", c / sma20 - 1.0, pos)
            put("px_sma50", c / sma50 - 1.0, pos)
            put("sma_20_50", sma20 / sma50 - 1.0, pos)
            put("range_pct", (h - l) / c, pos)
        put("log_volume", np.log1p(np.maximum(v, 0.0)), pos)
        vol_ma = existing("vol_ma_20")
        if vol_ma is None:
            vol_ma = cb.sma(v, 20)
        put("vol_ma_20", vol_ma, pos)

    # --- orderbook ------------------------------------------------------------
    put("spread_bps", srt["spread_bps"].to_numpy(dtype=float), np.arange(n))
    put("book_imbalance", srt["book_imbalance"].to_numpy(dtype=float), np.arange(n))

    # --- time of day (exchange local, early-close aware) ----------------------
    tod = pd.to_numeric(srt["time_of_day"], errors="coerce").to_numpy(dtype=float)
    mins = pd.to_numeric(srt["minutes_since_open"], errors="coerce").to_numpy(dtype=float)
    if not (np.isfinite(tod).any() and np.isfinite(mins).any()):
        m_, sl_ = row_clock(srt)
        with np.errstate(divide="ignore", invalid="ignore"):
            tod = np.where(np.isfinite(tod), tod, np.clip(m_ / sl_, 0.0, 1.0))
        mins = np.where(np.isfinite(mins), mins, m_)
    put("time_of_day", tod, np.arange(n))
    put("minutes_since_open", mins, np.arange(n))

    # --- legacy vote score (computed from the same causal rules) --------------
    try:
        from ..strategies.legacy import LegacyVoteStrategy

        leg = LegacyVoteStrategy(cfg=cfg).generate(srt)
        leg_score = pd.to_numeric(leg["_score"], errors="coerce").to_numpy(dtype=float)
    except Exception:  # pragma: no cover - degraded frames simply lack this feature
        leg_score = np.full(n, np.nan)
    put("legacy_score", leg_score, np.arange(n))

    # --- fundamentals context -------------------------------------------------
    for col in FUNDAMENTAL_COLUMNS:
        if col in srt.columns:
            put(col, pd.to_numeric(srt[col], errors="coerce").to_numpy(dtype=float), np.arange(n))

    # --- pair z-scores (cointegrated spreads, causal C++ hedge) ---------------
    pair_z = np.full(n, np.nan, dtype=float)
    ts_idx_all = pd.DatetimeIndex(srt["ts_utc"])
    row0 = srt.reset_index(drop=True)
    ts_series = row0["ts_utc"]
    sym_to_pos = {s: np.flatnonzero(sym == s) for s in unique_syms}
    pairs_cfg = ((cfg.get("universe") or {}).get("pairs") or [])
    for pair in pairs_cfg:
        if not isinstance(pair, Mapping):
            continue
        y, x = str(pair.get("y", "")).upper(), str(pair.get("x", "")).upper()
        if y not in sym_to_pos or x not in sym_to_pos:
            continue
        py_pos, px_pos = sym_to_pos[y], sym_to_pos[x]
        y_times = ts_idx_all[py_pos]
        x_times = ts_idx_all[px_pos]
        sy = pd.Series(close_s[py_pos], index=y_times)
        sx = pd.Series(close_s[px_pos], index=x_times)
        sy = sy[~sy.index.duplicated(keep="last")]
        sx = sx[~sx.index.duplicated(keep="last")]
        common = sy.index.intersection(sx.index).sort_values()
        lb = int(pair.get("lookback_bars", 120))
        zw = int((cfg.get("strategies") or {}).get("stat_arb", {}).get("zscore_window", 60))
        if len(common) < max(lb, zw) + 2:
            continue
        yv = sy.loc[common].to_numpy(dtype=float)
        xv = sx.loc[common].to_numpy(dtype=float)
        hedge = str(pair.get("hedge", "ols_rolling")).lower()
        if hedge == "kalman":
            kf = cb.kalman_hedge_ratio(yv.tolist(), xv.tolist(), 1e-4, 1e-3, 1.0)
            beta = np.asarray(kf["beta"], dtype=float)
            spread = np.asarray(kf["spread"], dtype=float)
        else:
            beta = cb.rolling_ols_slope(yv, xv, lb)
            with np.errstate(invalid="ignore"):
                alpha = cb.rolling_mean(yv, lb) - beta * cb.rolling_mean(xv, lb)
            spread = yv - alpha - beta * xv
        z = cb.rolling_zscore(spread, max(2, zw), 0)
        sign_beta = np.where(np.isfinite(beta) & (beta < 0.0), -1.0, 1.0)
        # map common timestamps to sorted row positions for y and x
        y_lookup = pd.Series(np.arange(len(py_pos)), index=y_times)
        x_lookup = pd.Series(np.arange(len(px_pos)), index=x_times)
        y_loc = y_lookup.reindex(common).to_numpy()
        x_loc = x_lookup.reindex(common).to_numpy()
        ok_y = np.isfinite(z) & np.isfinite(y_loc)
        ok_x = np.isfinite(z) & np.isfinite(x_loc)
        if ok_y.any():
            rows_y = py_pos[y_loc[ok_y].astype(int)]
            zy = z[ok_y]
            cur = pair_z[rows_y]
            better = ~np.isfinite(cur) | (np.abs(zy) > np.abs(cur))
            pair_z[rows_y[better]] = zy[better]
        if ok_x.any():
            rows_x = px_pos[x_loc[ok_x].astype(int)]
            zx = -z[ok_x] * sign_beta[ok_x]
            cur = pair_z[rows_x]
            better = ~np.isfinite(cur) | (np.abs(zx) > np.abs(cur))
            pair_z[rows_x[better]] = zx[better]
    put("pair_z", pair_z, np.arange(n))

    # --- market regime (benchmark + cross-sectional aggregates) ---------------
    bench = str(((cfg.get("backtest") or {}).get("benchmark", "SPY")) or "SPY").upper()
    df_aux = pd.DataFrame({
        "ts": srt["ts_utc"].to_numpy(), "symbol": sym,
        "ret_1": arr["ret_1"], "rvol": arr["realized_vol_30"],
    })
    grp = df_aux.groupby("ts")["ret_1"]
    xs_mean = grp.mean()
    xs_std = grp.std(ddof=0)
    xs_rvol = df_aux.groupby("ts")["rvol"].mean()
    b = df_aux[df_aux["symbol"] == bench]
    if b.empty:
        b = df_aux[df_aux["symbol"] == sorted(unique_syms)[0]]
    b = b.drop_duplicates("ts", keep="last").set_index("ts")
    ts_row = srt["ts_utc"]
    put("mkt_ret_1", b["ret_1"].reindex(ts_row).to_numpy(dtype=float), np.arange(n))
    put("mkt_vol_30", b["rvol"].reindex(ts_row).to_numpy(dtype=float), np.arange(n))
    put("xs_mean_ret_1", xs_mean.reindex(ts_row).to_numpy(dtype=float), np.arange(n))
    put("xs_disp_ret_1", xs_std.reindex(ts_row).to_numpy(dtype=float), np.arange(n))
    put("xs_mean_rvol", xs_rvol.reindex(ts_row).to_numpy(dtype=float), np.arange(n))

    # --- select groups --------------------------------------------------------
    def enabled(key: str, default: bool = True) -> bool:
        v = flags.get(key, default)
        return bool(v) if v is not None else default

    cols: list[str] = []
    if enabled("technical", True):
        cols += TECHNICAL_COLUMNS
    if enabled("orderbook", True):
        cols += ORDERBOOK_COLUMNS
    if enabled("time_of_day", True):
        cols += TIME_COLUMNS
    if enabled("legacy_score", True):
        cols += LEGACY_COLUMNS
    if enabled("fundamentals_context", True):
        cols += FUNDAMENTAL_COLUMNS
    if enabled("pair_zscore", True):
        cols += PAIR_COLUMNS
    if enabled("market_regime", True):
        cols += MARKET_COLUMNS

    out_sorted = {}
    for c in cols:
        v = np.asarray(arr.get(c, np.full(n, np.nan, dtype=float)), dtype=float)
        v = v.copy()
        v[~np.isfinite(v)] = np.nan
        out_sorted[c] = v
    X_sorted = pd.DataFrame(out_sorted, index=np.arange(n))
    # Scatter back to original input order.  The column set depends only on
    # config flags (never on data), so prefix/truncation tests stay invariant.
    inv = np.empty(n, dtype=int)
    inv[orig] = np.arange(n)
    X = X_sorted.iloc[inv].reset_index(drop=True)
    return X.astype(np.float64)


def build_labels(
    features: pd.DataFrame,
    cfg: Mapping[str, Any] | None = None,
    *,
    horizon_bars: int = 15,
    cost_buffer_bps: float = 1.0,
    flat_threshold_bps: float = 0.0,
    task: str = "classification",
) -> pd.DataFrame:
    """Forward-return labels aligned to the input row order.

    ``net_fwd = fwd_ret - round_trip_cost`` where the round-trip cost covers the
    quoted spread, two-sided base slippage, commissions and ``cost_buffer_bps``.
    Classification labels are 1 when ``net_fwd > 0``.  Regression labels are
    ``net_fwd``; rows with ``|net_fwd|`` below ``flat_threshold_bps`` are marked
    invalid when ``flat_threshold_bps > 0``.
    """
    if features is None or features.empty:
        return pd.DataFrame(columns=["fwd_ret", "cost_bps", "net_fwd", "label", "label_valid"])
    cfg = cfg or {}
    srt, orig = _sorted_work(features)
    srt = _ensure_columns(srt)
    n = len(srt)
    h = max(1, int(horizon_bars))
    sym = srt["symbol"].to_numpy()
    close = srt["close"].to_numpy(dtype=float)
    spread_s = pd.to_numeric(srt["spread_bps"], errors="coerce").to_numpy(dtype=float)
    fallback = fallback_spread_bps(cfg)
    slip = base_slippage_bps(cfg)
    comm_ps = commission_per_share(cfg)

    fwd = np.full(n, np.nan, dtype=float)
    if "session_date" in srt.columns and srt["session_date"].notna().any():
        session_all = srt["session_date"].astype(str).to_numpy()
    else:
        session_all = srt["ts_utc"].dt.tz_convert(ET).dt.date.astype(str).to_numpy()
    for s in pd.unique(sym):
        pos = np.flatnonzero(sym == s)
        c = close[pos]
        sd = session_all[pos]
        m = len(pos)
        if m <= h:
            continue
        same_session = sd[:m - h] == sd[h:]
        f = np.full(m, np.nan, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = c[h:] / c[:m - h] - 1.0
        # An intraday horizon cannot span the overnight gap / session close:
        # positions are flattened at the close, so such labels are unattainable.
        f[:m - h] = np.where(same_session, ratio, np.nan)
        f[~np.isfinite(f)] = np.nan
        fwd[pos] = f

    spread = np.where(np.isfinite(spread_s), np.maximum(spread_s, 0.0), fallback)
    with np.errstate(divide="ignore", invalid="ignore"):
        comm_bps = np.where(close > 0.0, 2.0 * comm_ps / close * 1e4, np.nan)
    cost_bps = spread + 2.0 * slip + comm_bps + float(cost_buffer_bps)
    with np.errstate(divide="ignore", invalid="ignore"):
        net = fwd - cost_bps / 1e4
    valid = np.isfinite(fwd) & np.isfinite(net) & (close > 0.0)

    if str(task).lower().startswith("reg"):
        if flat_threshold_bps and flat_threshold_bps > 0:
            valid &= np.abs(net) * 1e4 > float(flat_threshold_bps)
        label = np.where(valid, net, np.nan)
    else:
        label = np.where(valid, (net > 0.0).astype(float), np.nan)
    df = pd.DataFrame({
        "fwd_ret": fwd, "cost_bps": cost_bps, "net_fwd": net, "label": label, "label_valid": valid,
    })
    # scatter back to original order
    df_sorted = df.copy()
    inv = np.empty(n, dtype=int)
    inv[orig] = np.arange(n)
    return df_sorted.iloc[inv].reset_index(drop=True)


__all__ = [
    "build_ml_features", "build_labels", "TECHNICAL_COLUMNS", "ORDERBOOK_COLUMNS",
    "TIME_COLUMNS", "LEGACY_COLUMNS", "FUNDAMENTAL_COLUMNS", "PAIR_COLUMNS", "MARKET_COLUMNS",
]
