"""Shared helpers for the Phase 3 strategy modules.

These helpers intentionally contain only plumbing (ordering, session clock,
account/config lookups) – every indicator, statistical test and optimisation
is executed by the compiled C++ core through :mod:`etf_system.core_bridge` so
research and live paths share identical math.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Mapping

import numpy as np
import pandas as pd

from ..timeutils import ET, ExchangeCalendar

_CAL = ExchangeCalendar()


# ----------------------------------------------------------------- ordering
def sorted_work(features: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Return a copy sorted by ``(symbol, ts_utc)`` and the original positions.

    ``order[k]`` is the row position in ``features`` of sorted row ``k`` so
    results computed in sorted order can be scattered back with
    :func:`unsort`.
    """
    work = features.copy()
    work["_orig_pos"] = np.arange(len(work), dtype=int)
    work["symbol"] = work["symbol"].astype(str).str.upper()
    work["ts_utc"] = pd.to_datetime(work["ts_utc"], utc=True)
    work = work.sort_values(["symbol", "ts_utc"], kind="mergesort").reset_index(drop=True)
    order = work["_orig_pos"].to_numpy(dtype=int)
    work = work.drop(columns=["_orig_pos"])
    return work, order


def unsort(values: Any, order: np.ndarray) -> np.ndarray:
    """Scatter an array computed in sorted order back to the input row order."""
    arr = np.asarray(values)
    out = np.empty(len(order), dtype=arr.dtype)
    out[order] = arr
    return out


# -------------------------------------------------------------- session clock
def _to_date(v: Any) -> date | None:
    if v is None:
        return None
    if isinstance(v, pd.Timestamp):
        return None if pd.isna(v) else v.date()
    if isinstance(v, date):
        return v
    try:
        t = pd.Timestamp(v)
        return None if pd.isna(t) else t.date()
    except Exception:
        return None


def row_clock(work: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Minutes since session open and session length (minutes) per row.

    Uses the ``minutes_since_open`` feature when present and finite (it already
    handles DST and early closes) and otherwise derives the value from the UTC
    timestamp and the exchange calendar.
    """
    n = len(work)
    if "minutes_since_open" in work.columns:
        mins = pd.to_numeric(work["minutes_since_open"], errors="coerce").to_numpy(dtype=float)
    else:
        mins = np.full(n, np.nan, dtype=float)

    if "session_date" in work.columns:
        sd = [_to_date(v) for v in work["session_date"].tolist()]
    else:
        ts_et = pd.to_datetime(work["ts_utc"], utc=True).dt.tz_convert(ET)
        sd = list(ts_et.dt.date)

    slen_map: dict[date, float] = {}
    open_map: dict[date, pd.Timestamp] = {}
    for d in pd.unique(np.asarray(sd, dtype=object)):
        if d is None:
            continue
        slen_map[d] = float(_CAL.session_minutes(d))
        open_map[d] = pd.Timestamp(_CAL.session_open(d)).tz_convert("UTC")
    slen = np.array([slen_map.get(d, 390.0) if d is not None else 390.0 for d in sd], dtype=float)

    need = ~np.isfinite(mins)
    if need.any():
        ts = pd.to_datetime(work["ts_utc"], utc=True)
        opens = pd.to_datetime(pd.Series(sd, index=work.index).map(open_map), utc=True)
        calc = ((ts - opens).dt.total_seconds() / 60.0).to_numpy(dtype=float)
        mins = np.where(need, calc, mins)
    return mins, slen


def entry_window_ok(mins: np.ndarray, slen: np.ndarray, open_skip: float, close_skip: float) -> np.ndarray:
    """True outside the opening and pre-close no-new-entry windows.

    ``open_skip`` minutes are skipped from the open (entry allowed at
    ``mins >= open_skip``); the final ``close_skip`` minutes are reserved for
    flattening (entry allowed only strictly before ``slen - close_skip``), so
    the no-entry window and :func:`session_flatten_now` never overlap.
    """
    return (mins >= float(open_skip) - 1e-9) & (mins < slen - float(close_skip) - 1e-9)


def session_flatten_now(mins: np.ndarray, slen: np.ndarray, close_skip: float) -> np.ndarray:
    """True inside the final ``close_skip`` minutes (strategy-level flatten)."""
    return mins >= slen - float(close_skip) - 1e-9


# ----------------------------------------------------------- config helpers
def starting_cash(cfg: Mapping[str, Any] | None, params: Mapping[str, Any] | None = None) -> float:
    if params and params.get("starting_cash") is not None:
        return float(params["starting_cash"])
    cap = ((cfg or {}).get("strategies") or {}).get("capital") or {}
    return float(cap.get("starting_cash", 100_000.0))


def allow_short_from_config(cfg: Mapping[str, Any] | None, params: Mapping[str, Any] | None = None) -> bool:
    """Resolve short-selling permission: explicit param > mode/account config > False.

    A strategy only decides whether to *emit* short targets; the risk layer
    remains the final authority and can still reject them.
    """
    if params and params.get("allow_short") is not None:
        return bool(params["allow_short"])
    cfg = cfg or {}
    bt = cfg.get("backtest") or {}
    if bt.get("allow_short_selling") is not None:
        return bool(bt.get("allow_short_selling"))
    acct = (cfg.get("risk") or {}).get("account") or {}
    return bool(acct.get("allow_short_selling", False))


def _cost_section(cfg: Mapping[str, Any] | None, section: str) -> dict[str, Any]:
    node = (cfg or {}).get("costs") or {}
    if not isinstance(node, Mapping):
        return {}
    sub = node.get(section) or {}
    return dict(sub) if isinstance(sub, Mapping) else {}


def commission_per_share(cfg: Mapping[str, Any] | None) -> float:
    return float(_cost_section(cfg, "commission").get("per_share", 0.0035))


def base_slippage_bps(cfg: Mapping[str, Any] | None) -> float:
    return float(_cost_section(cfg, "slippage").get("base_bps", 0.2))


def fallback_spread_bps(cfg: Mapping[str, Any] | None) -> float:
    return float(_cost_section(cfg, "spread").get("fallback_spread_bps", 1.0))


def spread_column(work: pd.DataFrame) -> np.ndarray:
    """Quoted spread in bps per row (NaN where no quote information exists)."""
    if "spread_bps" in work.columns:
        return pd.to_numeric(work["spread_bps"], errors="coerce").to_numpy(dtype=float)
    return np.full(len(work), np.nan, dtype=float)


def price_column(work: pd.DataFrame, raw: bool = False) -> np.ndarray:
    col = "raw_close" if raw and "raw_close" in work.columns else "close"
    return pd.to_numeric(work[col], errors="coerce").to_numpy(dtype=float)


def floor_to_lot(qty: float, lot: float = 1.0) -> float:
    lot = max(float(lot), 1e-9)
    return float(np.floor(abs(float(qty)) / lot + 1e-9) * lot)
