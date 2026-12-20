"""Strategy registry: resolves a strategy name to an independent module."""

from __future__ import annotations

from typing import Any, Mapping, Type

from .base import SIGNAL_COLUMNS, Signal, Strategy
from .legacy import LegacyVoteStrategy
from .sanity import BuyAndHoldStrategy, SmaCrossStrategy

STRATEGIES: dict[str, Type[Strategy]] = {
    LegacyVoteStrategy.name: LegacyVoteStrategy,
    BuyAndHoldStrategy.name: BuyAndHoldStrategy,
    SmaCrossStrategy.name: SmaCrossStrategy,
}

_LAZY: dict[str, tuple[str, str]] = {
    # Phase 3 strategy modules are imported lazily so Phase 2 does not depend on ML libraries.
    "mean_reversion": (".mean_reversion", "MeanReversionStrategy"),
    "stat_arb": (".stat_arb", "StatArbStrategy"),
    "stochastic_control": (".stochastic_control", "StochasticControlStrategy"),
    "ml": (".ml_strategy", "MLStrategy"),
    "ensemble": (".ensemble", "EnsembleStrategy"),
}


def available_strategies() -> list[str]:
    return sorted(set(STRATEGIES) | set(_LAZY))


def get_strategy_class(name: str) -> Type[Strategy]:
    key = str(name).strip().lower()
    if key in STRATEGIES:
        return STRATEGIES[key]
    if key in _LAZY:
        import importlib

        module_name, cls_name = _LAZY[key]
        mod = importlib.import_module(module_name, package=__package__ or "etf_system.strategies")
        cls = getattr(mod, cls_name)
        STRATEGIES[key] = cls
        return cls
    raise KeyError(f"unknown strategy {name!r}; available: {', '.join(available_strategies())}")


def build_strategy(name: str, cfg: Mapping[str, Any] | None = None, *, params: Mapping[str, Any] | None = None) -> Strategy:
    """Instantiate ``name`` with ``strategies.<name>`` config (and optional overrides).

    Only explicit per-run ``params`` are passed to the constructor; the base
    class layers ``defaults < strategies.<name> < explicit params`` itself and
    keeps ``explicit_params`` separate so callers (e.g. the ML pipeline) can
    tell a per-run override from a config value.
    """
    cls = get_strategy_class(name)
    cfg = cfg or {}
    # Instance-specific config sections (e.g. ``pairs`` in universe.yaml) are read via cfg.
    explicit = dict(params or {})
    return cls(explicit or None, cfg=cfg)


__all__ = [
    "SIGNAL_COLUMNS", "Signal", "Strategy", "STRATEGIES", "available_strategies",
    "get_strategy_class", "build_strategy",
]
