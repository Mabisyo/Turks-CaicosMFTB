"""Trading strategies (each an independent, testable module).

Strategy classes are imported lazily through :func:`__getattr__`.  This keeps
``import etf_system.strategies._common`` (used by the ML feature builder) from
eagerly importing ``ml_strategy`` -> ``ml.pipeline`` while ``etf_system.ml`` is
still initialising, which would otherwise create an import cycle.
"""

from __future__ import annotations

from typing import Any

from .base import SIGNAL_COLUMNS, Signal, Strategy
from .registry import STRATEGIES, available_strategies, build_strategy, get_strategy_class

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "LegacyVoteStrategy": (".legacy", "LegacyVoteStrategy"),
    "legacy_vote_frame": (".legacy", "legacy_vote_frame"),
    "BuyAndHoldStrategy": (".sanity", "BuyAndHoldStrategy"),
    "SmaCrossStrategy": (".sanity", "SmaCrossStrategy"),
    "MeanReversionStrategy": (".mean_reversion", "MeanReversionStrategy"),
    "StatArbStrategy": (".stat_arb", "StatArbStrategy"),
    "StochasticControlStrategy": (".stochastic_control", "StochasticControlStrategy"),
    "MLStrategy": (".ml_strategy", "MLStrategy"),
    "EnsembleStrategy": (".ensemble", "EnsembleStrategy"),
}

__all__ = [
    "SIGNAL_COLUMNS", "Signal", "Strategy", "LegacyVoteStrategy", "legacy_vote_frame",
    "BuyAndHoldStrategy", "SmaCrossStrategy", "MeanReversionStrategy", "StatArbStrategy",
    "StochasticControlStrategy", "MLStrategy", "EnsembleStrategy", "STRATEGIES",
    "available_strategies", "build_strategy", "get_strategy_class",
]


def __getattr__(name: str) -> Any:
    spec = _LAZY_EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    module_name, attr_name = spec
    module = importlib.import_module(module_name, package=__package__ or "etf_system.strategies")
    value = getattr(module, attr_name)
    globals()[name] = value
    return value
