"""Instrument metadata and ETF universe eligibility filters."""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

_LOGGER = logging.getLogger("etf_system.universe")
MAX_CUSTOM_ETFS = 10
_SYMBOL_RE = re.compile(r"^[A-Z][A-Z0-9.\-]{0,9}$")
_DEFAULT_SYNTHETIC_FALLBACK = ["SPY", "QQQ", "IWM", "DIA", "XLK", "XLF", "XLE", "XLV"]


@dataclass(frozen=True)
class Instrument:
    symbol: str
    name: str
    sector: str = "Unknown"
    group: str | None = None
    leveraged: bool = False
    inverse: bool = False
    etn: bool = False
    expense_ratio: float | None = None
    inception: str | None = None
    asset_class: str = "ETF"

    def to_record(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "name": self.name,
            "asset_class": self.asset_class,
            "sector": self.sector,
            "group_name": self.group,
            "leveraged": self.leveraged,
            "inverse": self.inverse,
            "etn": self.etn,
            "expense_ratio": self.expense_ratio,
            "inception": self.inception,
            "active": True,
        }


@dataclass
class LiquidityMetrics:
    symbol: str
    adv_shares: float = 0.0
    adv_dollars: float = 0.0
    median_spread_bps: float = float("nan")
    last_price: float = float("nan")
    n_days: int = 0


@dataclass
class UniverseSelection:
    selected: list[str]
    rejected: dict[str, list[str]] = field(default_factory=dict)
    metrics: dict[str, LiquidityMetrics] = field(default_factory=dict)

    def explain(self) -> pd.DataFrame:
        rows = [{"symbol": s, "selected": True, "reasons": ""} for s in self.selected]
        for s, reasons in sorted(self.rejected.items()):
            rows.append({"symbol": s, "selected": False, "reasons": "; ".join(reasons)})
        return pd.DataFrame(rows, columns=["symbol", "selected", "reasons"])


def load_instruments(cfg: Mapping[str, Any]) -> dict[str, Instrument]:
    """Build instrument metadata from ``universe.instruments`` in config."""
    raw = cfg.get("universe", {}).get("instruments", {})
    out: dict[str, Instrument] = {}
    for sym, meta in raw.items():
        out[sym.upper()] = Instrument(
            symbol=sym.upper(),
            name=meta.get("name", sym),
            sector=meta.get("sector", "Unknown"),
            group=meta.get("group"),
            leveraged=bool(meta.get("leveraged", False)),
            inverse=bool(meta.get("inverse", False)),
            etn=bool(meta.get("etn", False)),
            expense_ratio=meta.get("expense_ratio"),
            inception=str(meta["inception"]) if meta.get("inception") else None,
        )
    return out


def instruments_frame(cfg: Mapping[str, Any]) -> pd.DataFrame:
    insts = load_instruments(cfg)
    return pd.DataFrame([i.to_record() for i in insts.values()])


def compute_liquidity_metrics(
    bars: pd.DataFrame,
    quotes: pd.DataFrame | None = None,
    *,
    lookback_days: int = 20,
    is_adjusted: bool = True,
) -> dict[str, LiquidityMetrics]:
    """ADV (shares and dollars), median quoted spread and last price per symbol."""
    if bars is None or bars.empty:
        return {}
    b = bars
    if "is_adjusted" in b.columns:
        b = b[b["is_adjusted"] == is_adjusted]
    if b.empty:
        return {}
    b = b.copy()
    b["session_date"] = b["session_date"].astype(str)
    dates = sorted(b["session_date"].unique())[-lookback_days:]
    b = b[b["session_date"].isin(dates)]
    b["dollar_volume"] = b["close"].astype(float) * b["volume"].astype(float)
    daily = b.groupby(["symbol", "session_date"]).agg(
        volume=("volume", "sum"),
        dollar_volume=("dollar_volume", "sum"),
        last_price=("close", "last"),
    )
    agg = daily.groupby("symbol").agg(
        adv_shares=("volume", "mean"),
        adv_dollars=("dollar_volume", "mean"),
        last_price=("last_price", "last"),
        n_days=("volume", "count"),
    )
    out: dict[str, LiquidityMetrics] = {}
    spread_by_symbol: dict[str, float] = {}
    if quotes is not None and not quotes.empty:
        q = quotes.copy()
        mid = 0.5 * (q["bid"].astype(float) + q["ask"].astype(float))
        q["spread_bps"] = (q["ask"].astype(float) - q["bid"].astype(float)) / mid * 10000.0
        spread_by_symbol = q.groupby("symbol")["spread_bps"].median().to_dict()
    for sym, row in agg.iterrows():
        out[str(sym)] = LiquidityMetrics(
            symbol=str(sym),
            adv_shares=float(row["adv_shares"]),
            adv_dollars=float(row["adv_dollars"]),
            median_spread_bps=float(spread_by_symbol.get(sym, float("nan"))),
            last_price=float(row["last_price"]),
            n_days=int(row["n_days"]),
        )
    return out


class UniverseFilter:
    """Applies product-type and liquidity filters to build the tradable universe."""

    def __init__(self, filters: Mapping[str, Any]):
        self.min_adv_shares = float(filters.get("min_adv_shares", 0.0))
        self.min_adv_dollars = float(filters.get("min_adv_dollars", 0.0))
        self.max_spread_bps = float(filters.get("max_spread_bps", float("inf")))
        self.min_price = float(filters.get("min_price", 0.0))
        self.exclude_leveraged = bool(filters.get("exclude_leveraged", True))
        self.exclude_inverse = bool(filters.get("exclude_inverse", True))
        self.exclude_etns = bool(filters.get("exclude_etns", True))

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> "UniverseFilter":
        return cls(cfg.get("universe", {}).get("filters", {}))

    def product_type_reasons(self, inst: Instrument) -> list[str]:
        reasons: list[str] = []
        if self.exclude_leveraged and inst.leveraged:
            reasons.append("leveraged")
        if self.exclude_inverse and inst.inverse:
            reasons.append("inverse")
        if self.exclude_etns and inst.etn:
            reasons.append("etn")
        return reasons

    def select(
        self,
        instruments: Mapping[str, Instrument],
        metrics: Mapping[str, LiquidityMetrics] | None = None,
        candidates: Sequence[str] | None = None,
    ) -> UniverseSelection:
        metrics = metrics or {}
        names = [s.upper() for s in (candidates if candidates is not None else instruments.keys())]
        selected: list[str] = []
        rejected: dict[str, list[str]] = {}
        for sym in names:
            inst = instruments.get(sym)
            reasons: list[str] = []
            if inst is None:
                reasons.append("not_in_instrument_master")
            else:
                reasons.extend(self.product_type_reasons(inst))
            m = metrics.get(sym)
            if metrics:
                if m is None or m.n_days == 0:
                    reasons.append("no_liquidity_data")
                else:
                    if m.adv_shares < self.min_adv_shares:
                        reasons.append(f"adv_shares<{self.min_adv_shares:g}")
                    if m.adv_dollars < self.min_adv_dollars:
                        reasons.append(f"adv_dollars<{self.min_adv_dollars:g}")
                    if np.isfinite(m.median_spread_bps) and m.median_spread_bps > self.max_spread_bps:
                        reasons.append(f"spread_bps>{self.max_spread_bps:g}")
                    if m.last_price < self.min_price:
                        reasons.append(f"price<{self.min_price:g}")
            if reasons:
                rejected[sym] = reasons
            else:
                selected.append(sym)
        return UniverseSelection(selected=selected, rejected=rejected, metrics=dict(metrics))


def build_universe_from_data(
    cfg: Mapping[str, Any],
    bars: pd.DataFrame,
    quotes: pd.DataFrame | None = None,
    *,
    candidates: Sequence[str] | None = None,
    lookback_days: int = 20,
) -> UniverseSelection:
    """Convenience helper: compute liquidity from stored data and apply filters."""
    instruments = load_instruments(cfg)
    metrics = compute_liquidity_metrics(bars, quotes, lookback_days=lookback_days)
    return UniverseFilter.from_config(cfg).select(instruments, metrics, candidates=candidates)


# ---------------------------------------------------------------------------
# User-supplied ETF universe (up to 10 symbols) and explicit synthetic fallback
# ---------------------------------------------------------------------------
class UniverseError(ValueError):
    """Raised when a user-supplied ETF universe is invalid."""


class UniverseDataError(UniverseError):
    """Raised when warehouse data cannot satisfy the requested universe."""


@dataclass
class CustomUniverse:
    """Validated user ETF list plus metadata/warnings."""

    symbols: list[str]
    source: str = "cli"
    requested: list[str] = field(default_factory=list)
    unlisted: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class UniversePlan:
    """Resolved universe decision for a backtest or paper run.

    ``symbols is None`` means no custom list was supplied and the caller should
    use its normal configured default (strategy universe / paper.symbols).
    """

    symbols: list[str] | None = None
    requested: list[str] = field(default_factory=list)
    source: str = "default"  # default | custom | synthetic_fallback
    custom: bool = False
    fallback: bool = False
    fallback_reason: str | None = None
    warnings: list[str] = field(default_factory=list)
    unlisted: list[str] = field(default_factory=list)
    requires_all_symbols: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbols": list(self.symbols or []),
            "requested": list(self.requested),
            "source": self.source,
            "custom": bool(self.custom),
            "fallback": bool(self.fallback),
            "fallback_reason": self.fallback_reason,
            "warnings": list(self.warnings),
            "unlisted": list(self.unlisted),
            "requires_all_symbols": bool(self.requires_all_symbols),
        }


def parse_symbol_list(raw: Any) -> list[str]:
    """Parse a comma/whitespace string or sequence of tickers into uppercase symbols.

    Preserves order, drops empty tokens and rejects case-insensitive duplicates.
    """
    if raw is None:
        return []
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return []
        if text.startswith("[") and text.endswith("]"):
            text = text[1:-1]
        tokens = [t for t in re.split(r"[\s,]+", text) if t]
    elif isinstance(raw, Mapping):
        raise UniverseError("ETF list must be a comma-separated string or a sequence of symbols")
    elif isinstance(raw, (list, tuple, set, frozenset)):
        tokens = [str(t).strip() for t in raw if str(t).strip()]
    else:
        try:
            tokens = [str(t).strip() for t in raw if str(t).strip()]
        except TypeError:
            tokens = [str(raw).strip()]
    symbols = [t.strip().strip("\"'").upper() for t in tokens]
    symbols = [s for s in symbols if s]
    seen: set[str] = set()
    duplicates: list[str] = []
    for sym in symbols:
        if sym in seen and sym not in duplicates:
            duplicates.append(sym)
        seen.add(sym)
    if duplicates:
        raise UniverseError(f"duplicate ETF symbols are not allowed: {', '.join(duplicates)}")
    return symbols


def _custom_config(cfg: Mapping[str, Any]) -> Mapping[str, Any]:
    uni = cfg.get("universe", {}) or {}
    return uni.get("custom", {}) or {}


def _symbol_limit(cfg: Mapping[str, Any]) -> int:
    try:
        configured = int(_custom_config(cfg).get("max_symbols", MAX_CUSTOM_ETFS))
    except (TypeError, ValueError):
        configured = MAX_CUSTOM_ETFS
    return max(1, min(MAX_CUSTOM_ETFS, configured))


def synthetic_fallback_enabled(cfg: Mapping[str, Any], allow_fallback: bool | None = None) -> bool:
    if allow_fallback is not None:
        return bool(allow_fallback)
    return bool(_custom_config(cfg).get("fallback_to_synthetic", True))


def synthetic_fallback_symbols(cfg: Mapping[str, Any]) -> list[str]:
    raw = _custom_config(cfg).get("fallback_symbols")
    if not raw:
        raw = (cfg.get("universe", {}) or {}).get("defaults") or _DEFAULT_SYNTHETIC_FALLBACK
    try:
        symbols = parse_symbol_list(raw)
    except UniverseError:
        symbols = list(_DEFAULT_SYNTHETIC_FALLBACK)
    if not symbols:
        symbols = list(_DEFAULT_SYNTHETIC_FALLBACK)
    return symbols[:MAX_CUSTOM_ETFS]


def validate_custom_universe(
    cfg: Mapping[str, Any],
    raw: Any,
    *,
    source: str = "cli",
) -> CustomUniverse:
    """Validate a user ETF list: 1-10 unique valid tickers, no known leveraged/inverse/ETN."""
    symbols = parse_symbol_list(raw)
    if not symbols:
        raise UniverseError("ETF list is empty; provide 1-10 ticker symbols")
    limit = _symbol_limit(cfg)
    if len(symbols) > limit:
        raise UniverseError(
            f"at most {limit} ETFs are allowed; got {len(symbols)}: {', '.join(symbols)}"
        )
    invalid = [s for s in symbols if not _SYMBOL_RE.match(s)]
    if invalid:
        raise UniverseError(f"invalid ETF symbol(s): {', '.join(invalid)}")

    instruments = load_instruments(cfg)
    blocked: list[str] = []
    for sym in symbols:
        inst = instruments.get(sym)
        if inst is None:
            continue
        reasons: list[str] = []
        if inst.leveraged:
            reasons.append("leveraged")
        if inst.inverse:
            reasons.append("inverse")
        if inst.etn:
            reasons.append("etn")
        if reasons:
            blocked.append(f"{sym} ({', '.join(reasons)})")
    if blocked:
        raise UniverseError(
            "ETF list contains products excluded by universe filters: " + ", ".join(blocked)
        )
    unlisted = [s for s in symbols if s not in instruments]
    warnings = [
        f"{s} is not in the configured instrument master; product-type exclusions only apply "
        "when metadata is known"
        for s in unlisted
    ]
    return CustomUniverse(
        symbols=symbols, source=source, requested=list(symbols), unlisted=unlisted, warnings=warnings
    )


def _best_effort_symbols(raw: Any) -> list[str]:
    try:
        return parse_symbol_list(raw)
    except Exception:
        if isinstance(raw, str):
            return [t.strip("\"'").upper() for t in re.split(r"[\s,]+", raw) if t.strip()]
        try:
            return [str(t).strip().upper() for t in raw if str(t).strip()]
        except Exception:
            return []


def _configured_custom_symbols(cfg: Mapping[str, Any], explicit: Any = None) -> tuple[Any, str]:
    if explicit is not None:
        if isinstance(explicit, str) and not explicit.strip():
            return None, ""
        if not isinstance(explicit, (str, Mapping)):
            try:
                if len(explicit) == 0:
                    return None, ""
            except TypeError:
                pass
        return explicit, "cli"
    for env_name in ("ETF_ETFS", "ETF_SYMBOLS"):
        value = os.environ.get(env_name)
        if value and value.strip():
            return value, "env"
    raw = _custom_config(cfg).get("symbols")
    if not raw:
        return None, ""
    if isinstance(raw, str) and not raw.strip():
        return None, ""
    return raw, "config"


def make_fallback_plan(
    cfg: Mapping[str, Any],
    *,
    requested: Sequence[str] | None = None,
    reason: str = "",
) -> UniversePlan:
    """Build an explicit, logged synthetic-universe fallback plan."""
    symbols = synthetic_fallback_symbols(cfg)
    message = (
        f"{reason}; falling back to synthetic universe {symbols}"
        if reason else f"falling back to synthetic universe {symbols}"
    )
    _LOGGER.warning("%s", message)
    warnings = [
        message,
        "synthetic fallback data is tagged source='synthetic' and never counts toward the paper gate",
    ]
    return UniversePlan(
        symbols=symbols,
        requested=list(requested or []),
        source="synthetic_fallback",
        custom=False,
        fallback=True,
        fallback_reason=message,
        warnings=warnings,
        requires_all_symbols=False,
    )


def resolve_universe_plan(
    cfg: Mapping[str, Any],
    explicit: Any = None,
    *,
    allow_fallback: bool | None = None,
) -> UniversePlan:
    """Resolve an explicit/env/config user ETF list into a validated plan.

    If no user list is supplied, returns a default plan (``symbols=None``).
    Validation failures fall back to the configured synthetic universe only
    when fallback is enabled; the fallback is always logged and returned in
    the plan metadata.
    """
    raw, source = _configured_custom_symbols(cfg, explicit)
    if raw is None:
        return UniversePlan(symbols=None, requested=[], source="default", custom=False)
    try:
        cu = validate_custom_universe(cfg, raw, source=source or "cli")
        return UniversePlan(
            symbols=cu.symbols,
            requested=list(cu.requested),
            source="custom",
            custom=True,
            warnings=list(cu.warnings),
            unlisted=list(cu.unlisted),
            requires_all_symbols=True,
        )
    except UniverseError as exc:
        if not synthetic_fallback_enabled(cfg, allow_fallback):
            raise
        return make_fallback_plan(
            cfg,
            requested=_best_effort_symbols(raw),
            reason=f"custom ETF list rejected: {exc}",
        )


__all__ = [
    "Instrument", "LiquidityMetrics", "UniverseFilter", "UniverseSelection",
    "build_universe_from_data", "compute_liquidity_metrics", "instruments_frame",
    "load_instruments", "MAX_CUSTOM_ETFS", "UniverseError", "UniverseDataError",
    "CustomUniverse", "UniversePlan", "parse_symbol_list", "validate_custom_universe",
    "synthetic_fallback_enabled", "synthetic_fallback_symbols", "make_fallback_plan",
    "resolve_universe_plan",
]
