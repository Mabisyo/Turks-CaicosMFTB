"""Feature engineering for research, ML and strategies.

Features are causal: every value on a bar row is computed only from that bar
and earlier bars (plus the latest quote at or before the bar's decision time).
Signals are computed on split/dividend-adjusted bars (research data) while the
``raw_*`` columns carry the unadjusted execution prices used for order sizing,
fills and valuation in the backtester.

Timing convention
-----------------
A bar labelled ``ts_utc`` covers ``[ts_utc, ts_utc + interval)``. The decision
for that bar happens at ``decision_ts = ts_utc + interval`` (the bar close).
Quotes are aligned as-of ``decision_ts`` (latest quote at or before it, within
one bar) so ``spread_bps`` and ``book_imbalance`` describe the book at the
moment the strategy would act. Execution in the backtester happens on the next
bar's open/quote.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .. import core_bridge as cb
from ..timeutils import ET, ExchangeCalendar

FEATURE_SET = "core_v1"
BAR_COLUMNS = ("symbol", "interval", "ts_utc", "decision_ts", "session_date",
               "open", "high", "low", "close", "volume", "vwap")
RAW_COLUMNS = ("raw_open", "raw_high", "raw_low", "raw_close", "raw_volume", "raw_vwap")
CONTEXT_COLUMNS = ("forward_pe", "pb", "beta", "dividend_yield", "profit_margin")
FEATURE_COLUMNS = (
    "ret_1",
    "sma_20",
    "sma_50",
    "ema_12",
    "rsi_14",
    "macd",
    "macd_signal",
    "macd_hist",
    "bb_mid",
    "bb_upper",
    "bb_lower",
    "bb_pctb",
    "bb_bandwidth",
    "vol_ma_20",
    "vol_ratio",
    "vwap_session",
    "vwap_dev_pct",
    "realized_vol_30",
    "spread_bps",
    "book_imbalance",
    "minutes_since_open",
    "time_of_day",
)


# ----------------------------------------------------------------- helpers
def _interval_minutes(interval: Any, default: int = 1) -> int:
    if isinstance(interval, (int, np.integer)):
        return max(1, int(interval))
    if isinstance(interval, str) and interval.lower().endswith("m"):
        try:
            return max(1, int(interval[:-1]))
        except ValueError:
            pass
    return max(1, int(default))


def _to_session_date(values: pd.Series) -> pd.Series:
    """Normalise session_date (python dates, timestamps, tz-aware) to date objects."""
    s = pd.Series(values).reset_index(drop=True)
    if pd.api.types.is_datetime64_any_dtype(s):
        if getattr(s.dt, "tz", None) is not None:
            s = s.dt.tz_convert(ET)
        return s.dt.date
    return s.map(lambda v: pd.Timestamp(v).date() if isinstance(v, pd.Timestamp) else v).astype(object)


def _ensure_date_col(df: pd.DataFrame, ts_col: str = "ts_utc") -> pd.DataFrame:
    if "session_date" not in df.columns:
        df = df.copy()
        df["session_date"] = pd.to_datetime(df[ts_col], utc=True).dt.tz_convert(ET).dt.date
    else:
        df = df.copy()
        df["session_date"] = _to_session_date(df["session_date"]).to_numpy()
    return df


def _prepare_quotes(quotes: pd.DataFrame | None) -> pd.DataFrame | None:
    if quotes is None or quotes.empty:
        return None
    q = quotes.copy()
    q["symbol"] = q["symbol"].astype(str).str.upper()
    q["ts_utc"] = pd.to_datetime(q["ts_utc"], utc=True)
    for c in ("bid", "ask", "bid_size", "ask_size"):
        if c not in q.columns:
            q[c] = np.nan
        q[c] = pd.to_numeric(q[c], errors="coerce")
    valid = (q["bid"] > 0) & (q["ask"] > 0) & (q["ask"] >= q["bid"])
    q = q[valid].copy()
    if q.empty:
        return None
    mid = 0.5 * (q["ask"] + q["bid"])
    q["spread_bps"] = (q["ask"] - q["bid"]) / mid * 1e4
    size_sum = q["bid_size"] + q["ask_size"]
    has_sizes = size_sum.notna() & (size_sum > 0)
    q["book_imbalance"] = np.where(has_sizes, (q["bid_size"] - q["ask_size"]) / size_sum.replace(0.0, np.nan), np.nan)
    q = q[["symbol", "ts_utc", "bid", "ask", "bid_size", "ask_size", "spread_bps", "book_imbalance"]]
    q = q.sort_values(["symbol", "ts_utc"]).drop_duplicates(["symbol", "ts_utc"], keep="last")
    return q.reset_index(drop=True)


def _prepare_fundamentals(fundamentals: pd.DataFrame | None) -> pd.DataFrame | None:
    if fundamentals is None or fundamentals.empty:
        return None
    f = fundamentals.copy()
    if "as_of_date" not in f.columns:
        return None
    f["symbol"] = f["symbol"].astype(str).str.upper()
    f["as_of_dt"] = pd.to_datetime(f["as_of_date"]).dt.tz_localize(None).dt.normalize().astype("datetime64[ns]")
    for c in CONTEXT_COLUMNS:
        if c not in f.columns:
            f[c] = np.nan
        f[c] = pd.to_numeric(f[c], errors="coerce")
    f = f[["symbol", "as_of_dt", *CONTEXT_COLUMNS]].sort_values(["symbol", "as_of_dt"])
    return f.drop_duplicates(["symbol", "as_of_dt"], keep="last").reset_index(drop=True)


def _session_timing(session_dates: Sequence[date], cal: ExchangeCalendar) -> dict[date, tuple[float, float]]:
    """(open_epoch_ns, session_minutes) per session date.

    Returns the UTC epoch nanoseconds of the session open and the session
    length in minutes (handles DST and early closes).
    """
    out: dict[date, tuple[float, float]] = {}
    for d in pd.unique(pd.Series(list(session_dates))):
        if d is None or (isinstance(d, float) and np.isnan(d)):
            continue
        dd = d if isinstance(d, date) else pd.Timestamp(d).date()
        o = cal.session_open(dd)
        out[dd] = (float(pd.Timestamp(o).value), float(cal.session_minutes(dd)))
    return out


# ----------------------------------------------------------------- main
def compute_features(
    adjusted_bars: pd.DataFrame,
    *,
    raw_bars: pd.DataFrame | None = None,
    quotes: pd.DataFrame | None = None,
    fundamentals: pd.DataFrame | None = None,
    cfg: Mapping[str, Any] | None = None,
    calendar: ExchangeCalendar | None = None,
) -> pd.DataFrame:
    """Compute the core feature frame.

    Parameters
    ----------
    adjusted_bars:
        Canonical bars (split/dividend adjusted). If ``is_adjusted`` is present
        only ``True`` rows are used. Required columns: ``symbol``, ``ts_utc``,
        ``open``, ``high``, ``low``, ``close``, ``volume`` (``vwap`` and
        ``session_date`` / ``interval`` are derived if absent).
    raw_bars:
        Raw (unadjusted) bars used for execution prices; merged as ``raw_*``.
        When omitted the adjusted values are copied into the ``raw_*`` columns
        (only valid when no corporate actions occur inside the data window).
    quotes:
        L1 quotes with ``symbol``, ``ts_utc``, ``bid``, ``ask``, ``bid_size``,
        ``ask_size`` aligned as-of each bar's ``decision_ts``.
    fundamentals:
        Daily ETF fundamentals (``as_of_date`` join, backward-looking context).
    """
    if adjusted_bars is None or adjusted_bars.empty:
        raise ValueError("compute_features requires non-empty adjusted bars")
    bars = adjusted_bars.copy()
    if "is_adjusted" in bars.columns:
        bars = bars[bars["is_adjusted"].astype(bool)]
    if bars.empty:
        raise ValueError("compute_features: no adjusted bars found (is_adjusted == True)")

    bars["symbol"] = bars["symbol"].astype(str).str.upper()
    bars["ts_utc"] = pd.to_datetime(bars["ts_utc"], utc=True)
    for c in ("open", "high", "low", "close", "volume"):
        bars[c] = pd.to_numeric(bars[c], errors="coerce")
    if "vwap" not in bars.columns:
        bars["vwap"] = np.nan
    bars["vwap"] = pd.to_numeric(bars["vwap"], errors="coerce")
    fallback_vwap = (bars["high"] + bars["low"] + bars["close"]) / 3.0
    bars["vwap"] = bars["vwap"].where(bars["vwap"].notna() & (bars["vwap"] > 0), fallback_vwap)
    if "interval" not in bars.columns:
        bars["interval"] = "1m"
    bars = _ensure_date_col(bars)

    # A single interval per call keeps the timing convention unambiguous.
    interval_values = bars["interval"].dropna().astype(str).unique().tolist()
    default_minutes = int(cfg.get("data", {}).get("bar_minutes", 1)) if isinstance(cfg, Mapping) else 1
    if len(interval_values) == 1:
        bar_minutes = _interval_minutes(interval_values[0], default_minutes)
    elif len(interval_values) > 1:
        raise ValueError(f"compute_features expects one bar interval, got {sorted(interval_values)}")
    else:
        bar_minutes = max(1, default_minutes)
        bars["interval"] = f"{bar_minutes}m"
    bars["decision_ts"] = bars["ts_utc"] + pd.Timedelta(minutes=bar_minutes)
    if bars.duplicated(["symbol", "ts_utc"]).any():
        raise ValueError("duplicate (symbol, ts_utc) rows in adjusted bars")

    # ---- raw execution prices ------------------------------------------
    if raw_bars is None:
        for c in ("open", "high", "low", "close", "volume", "vwap"):
            bars[f"raw_{c}"] = bars[c]
    else:
        rb = raw_bars.copy()
        if "is_adjusted" in rb.columns:
            rb = rb[rb["is_adjusted"].astype(bool) == False]  # noqa: E712
        rb["symbol"] = rb["symbol"].astype(str).str.upper()
        rb["ts_utc"] = pd.to_datetime(rb["ts_utc"], utc=True)
        for c in ("open", "high", "low", "close", "volume"):
            rb[c] = pd.to_numeric(rb[c], errors="coerce")
        if "vwap" not in rb.columns:
            rb["vwap"] = (rb["high"] + rb["low"] + rb["close"]) / 3.0
        rb["vwap"] = pd.to_numeric(rb["vwap"], errors="coerce")
        rb = rb.rename(columns={
            "open": "raw_open", "high": "raw_high", "low": "raw_low", "close": "raw_close",
            "volume": "raw_volume", "vwap": "raw_vwap",
        })[["symbol", "ts_utc", *RAW_COLUMNS]]
        rb = rb.drop_duplicates(["symbol", "ts_utc"], keep="last")
        bars = bars.drop(columns=[c for c in RAW_COLUMNS if c in bars.columns])
        bars = bars.merge(rb, on=["symbol", "ts_utc"], how="left", validate="one_to_one")

    # ---- quotes (as-of decision time) ----------------------------------
    q = _prepare_quotes(quotes)
    # Tolerance: a quote at the bar close matches exactly; slightly older
    # quotes from vendor snapshot feeds are accepted up to one bar.
    tol = pd.Timedelta(minutes=bar_minutes * max(1.0, float((cfg or {}).get("data", {}).get("quote_feature_tolerance_bars", 1.0))))
    # ---- fundamentals (as-of session date, backfilled) ------------------
    fund = _prepare_fundamentals(fundamentals)

    cal = calendar or ExchangeCalendar()
    parts: list[pd.DataFrame] = []
    for sym, g in bars.groupby("symbol", sort=True):
        g = g.sort_values("ts_utc").reset_index(drop=True)
        close = g["close"].to_numpy(dtype=float)
        volume = g["volume"].to_numpy(dtype=float)
        vwap_px = g["vwap"].to_numpy(dtype=float)
        high = g["high"].to_numpy(dtype=float)
        low = g["low"].to_numpy(dtype=float)

        # price / trend / momentum features via the C++ core
        ret = cb.log_returns(close)
        sma20 = cb.sma(close, 20)
        sma50 = cb.sma(close, 50)
        ema12 = cb.ema(close, 12)
        rsi14 = cb.rsi(close, 14)
        macd_l, macd_s, macd_h = cb.macd(close, 12, 26, 9)
        bb_mid, bb_up, bb_lo, bb_pctb, bb_bw = cb.bollinger(close, 20, 2.0)
        vol_ma20 = cb.sma(volume, 20)
        with np.errstate(divide="ignore", invalid="ignore"):
            vol_ratio = cb.volume_ratio(volume, 20)
        # session VWAP resets on the first bar of each session
        sd = g["session_date"].to_numpy()
        reset = np.ones(len(g), dtype=int)
        reset[1:] = (sd[1:] != sd[:-1]).astype(int)
        vwap_session = cb.session_vwap(vwap_px, volume, reset.tolist())
        with np.errstate(divide="ignore", invalid="ignore"):
            vwap_dev = close / vwap_session - 1.0
        rvol30 = cb.realized_vol(ret, 30, 252.0 * 390.0, ddof=1)

        g["ret_1"] = ret
        g["sma_20"] = sma20
        g["sma_50"] = sma50
        g["ema_12"] = ema12
        g["rsi_14"] = rsi14
        g["macd"] = macd_l
        g["macd_signal"] = macd_s
        g["macd_hist"] = macd_h
        g["bb_mid"] = bb_mid
        g["bb_upper"] = bb_up
        g["bb_lower"] = bb_lo
        g["bb_pctb"] = bb_pctb
        g["bb_bandwidth"] = bb_bw
        g["vol_ma_20"] = vol_ma20
        g["vol_ratio"] = vol_ratio
        g["vwap_session"] = vwap_session
        g["vwap_dev_pct"] = vwap_dev
        g["realized_vol_30"] = rvol30

        # order-flow features from quotes
        if q is not None:
            qs = q[q["symbol"] == sym]
            if not qs.empty:
                left = g[["decision_ts"]].sort_values("decision_ts")
                merged = pd.merge_asof(
                    left, qs[["ts_utc", "spread_bps", "book_imbalance"]].rename(columns={"ts_utc": "decision_ts"}),
                    on="decision_ts", direction="backward", tolerance=tol,
                )
                g["spread_bps"] = merged["spread_bps"].to_numpy()
                g["book_imbalance"] = merged["book_imbalance"].to_numpy()
            else:
                g["spread_bps"] = np.nan
                g["book_imbalance"] = np.nan
        else:
            g["spread_bps"] = np.nan
            g["book_imbalance"] = np.nan

        # time of day (exchange local, DST-safe, early-close aware)
        et = g["ts_utc"].dt.tz_convert(ET)
        et_ns = pd.DatetimeIndex(et).as_unit("ns").asi8.astype(float)
        opens = _session_timing(g["session_date"].tolist(), cal)
        open_ns = np.array([opens[d][0] for d in g["session_date"]], dtype=float)
        sess_len = np.array([opens[d][1] for d in g["session_date"]], dtype=float)
        mins = (et_ns - open_ns) / 6e10  # nanoseconds -> minutes
        g["minutes_since_open"] = mins
        with np.errstate(divide="ignore", invalid="ignore"):
            g["time_of_day"] = np.clip(mins / sess_len, 0.0, 1.0)

        # fundamentals context (backward as-of join on session date)
        for c in CONTEXT_COLUMNS:
            g[c] = np.nan
        if fund is not None:
            fs = fund[fund["symbol"] == sym]
            if not fs.empty:
                left = pd.DataFrame({"sd_dt": pd.to_datetime(pd.Series(g["session_date"])).astype("datetime64[ns]")}).sort_values("sd_dt")
                m = pd.merge_asof(left, fs[["as_of_dt", *CONTEXT_COLUMNS]], left_on="sd_dt", right_on="as_of_dt",
                                  direction="backward", allow_exact_matches=True)
                for c in CONTEXT_COLUMNS:
                    g[c] = m[c].to_numpy()
        parts.append(g)

    out = pd.concat(parts, ignore_index=True)
    out = out.sort_values(["ts_utc", "symbol"]).reset_index(drop=True)
    # stable column order
    lead = list(BAR_COLUMNS) + list(RAW_COLUMNS) + list(FEATURE_COLUMNS) + list(CONTEXT_COLUMNS)
    others = [c for c in out.columns if c not in lead]
    return out[lead + others]


# ----------------------------------------------------------------- storage
def features_to_long(features: pd.DataFrame, feature_set: str = FEATURE_SET,
                     value_vars: Sequence[str] | None = None) -> pd.DataFrame:
    """Melt a wide feature frame into the ``features`` table layout."""
    vars_ = [c for c in (value_vars or FEATURE_COLUMNS) if c in features.columns]
    if not vars_:
        return pd.DataFrame(columns=["symbol", "ts_utc", "feature_set", "feature_name", "value", "session_date"])
    long = features.melt(
        id_vars=["symbol", "ts_utc", "session_date"],
        value_vars=vars_,
        var_name="feature_name",
        value_name="value",
    )
    long["value"] = pd.to_numeric(long["value"], errors="coerce")
    long = long[long["value"].notna()].copy()
    long["feature_set"] = feature_set
    long["ts_utc"] = pd.to_datetime(long["ts_utc"], utc=True)
    long = long[["symbol", "ts_utc", "feature_set", "feature_name", "value", "session_date"]]
    return long.sort_values(["symbol", "ts_utc", "feature_name"]).reset_index(drop=True)


def store_features(
    warehouse,
    features: pd.DataFrame,
    *,
    cfg: Mapping[str, Any] | None = None,
    feature_set: str = FEATURE_SET,
    value_vars: Sequence[str] | None = None,
    parquet: bool = True,
    write_sql: bool = True,
) -> dict[str, Any]:
    """Persist features in long format to the warehouse (SQL + Parquet)."""
    long = features_to_long(features, feature_set=feature_set, value_vars=value_vars)
    if long.empty:
        return {"wide_rows": len(features), "long_rows": 0, "features": 0, "sql_rows": 0}
    n_features = long["feature_name"].nunique()
    sql_rows = 0
    if parquet:
        warehouse.parquet.write("features", long, date_col="session_date")
    if write_sql:
        # project away session_date/other helpers via the warehouse facade
        if parquet:
            sql_rows = warehouse.sql.upsert_df(
                "features",
                long[["symbol", "ts_utc", "feature_set", "feature_name", "value"]],
            )
        else:
            sql_rows = warehouse.write("features", long, parquet=False, date_col="session_date")
    return {"wide_rows": len(features), "long_rows": len(long), "features": int(n_features), "sql_rows": int(sql_rows)}


def load_features_long(warehouse, symbols: Sequence[str] | None = None) -> pd.DataFrame:
    """Read stored long-format features from the Parquet feature store."""
    df = warehouse.parquet.read("features", symbols=symbols)
    if df.empty and "features" in getattr(warehouse.sql, "table_names", lambda: [])():
        df = warehouse.sql.query_df("SELECT * FROM features")
    if df.empty:
        return df
    df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True)
    return df


def pivot_features(long: pd.DataFrame) -> pd.DataFrame:
    """Pivot long features back to (symbol, ts_utc) wide columns."""
    if long is None or long.empty:
        return pd.DataFrame()
    wide = long.pivot_table(index=["symbol", "ts_utc"], columns="feature_name", values="value", aggfunc="last")
    wide = wide.reset_index()
    wide.columns.name = None
    return wide.sort_values(["ts_utc", "symbol"]).reset_index(drop=True)
