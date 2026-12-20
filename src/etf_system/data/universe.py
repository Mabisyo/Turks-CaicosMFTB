"""Instrument metadata and ETF universe eligibility filters."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd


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
