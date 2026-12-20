"""Strategy base class and signal schema shared by research and live paths.

A strategy is a pure function from causal feature rows to *target positions*:
for every ``(symbol, ts_utc)`` bar it emits the signed share quantity it wants
to hold after that bar's close (the decision moment is ``ts_utc + interval``).
The backtester (and later the paper/live execution loop) turns target changes
into orders and passes every order through the independent risk layer, so a
strategy can never bypass risk controls.

Signal frame columns
--------------------
``symbol, ts_utc, decision_ts, session_date, target_qty, action, strength,
reason, price, horizon_bars``

``action`` is the strategy's raw vote/decision for the bar (``BUY`` / ``SELL``
/ ``HOLD`` for the legacy baseline) and is logged when it changes; the target
quantity is the signed desired position.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd

SIGNAL_COLUMNS = [
    "symbol", "ts_utc", "decision_ts", "session_date", "target_qty", "action",
    "strength", "reason", "price", "horizon_bars",
]


@dataclass(frozen=True)
class Signal:
    """A single point-in-time strategy signal (used by live/paper loops and tests)."""

    symbol: str
    side: str  # BUY | SELL | HOLD
    target_qty: float
    strength: float = 0.0
    reason: str = ""
    price: float | None = None
    horizon_bars: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def empty_signals() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object") for c in SIGNAL_COLUMNS})


class Strategy(ABC):
    """Base class for every strategy module.

    Parameters are read from ``strategies.<name>`` in the layered config.
    ``generate`` must be causal: a row at bar ``t`` may only use data up to and
    including bar ``t`` (the C++ indicators are causal by construction).
    """

    name: str = "base"
    horizon_bars: int = 1

    def __init__(self, params: Mapping[str, Any] | None = None, *, cfg: Mapping[str, Any] | None = None):
        self.cfg = cfg or {}
        strat_cfg = (self.cfg.get("strategies") or {}).get(self.name) or {}
        config_params = {k: v for k, v in strat_cfg.items() if k != "enabled"}
        # explicit per-run parameters (distinguishable from config defaults)
        self.explicit_params: dict[str, Any] = dict(params or {})
        # precedence: defaults < strategies.<name> config < explicit per-run params
        self.params: dict[str, Any] = {**self.defaults(), **config_params, **dict(params or {})}

    @classmethod
    def defaults(cls) -> dict[str, Any]:
        return {}

    @abstractmethod
    def generate(self, features: pd.DataFrame, *, context: Mapping[str, Any] | None = None) -> pd.DataFrame:
        """Return one row per input feature row with ``target_qty`` and ``action``."""

    # -- helpers shared by vectorised implementations -----------------------
    def _scaffold(self, features: pd.DataFrame) -> pd.DataFrame:
        """Base per-row frame with symbol/ts columns for the signal output."""
        n = len(features)
        out = pd.DataFrame(index=features.index)
        out["symbol"] = features["symbol"].astype(str).to_numpy()
        out["ts_utc"] = pd.to_datetime(features["ts_utc"], utc=True).to_numpy()
        if "decision_ts" in features.columns:
            out["decision_ts"] = pd.to_datetime(features["decision_ts"], utc=True).to_numpy()
        else:
            out["decision_ts"] = out["ts_utc"] + pd.Timedelta(minutes=1)
        out["session_date"] = features["session_date"].to_numpy()
        out["target_qty"] = np.zeros(n, dtype=float)
        out["action"] = "HOLD"
        out["strength"] = np.zeros(n, dtype=float)
        out["reason"] = ""
        out["price"] = features["raw_close"].to_numpy(dtype=float) if "raw_close" in features.columns else np.nan
        out["horizon_bars"] = int(self.horizon_bars)
        return out

    def signal_series(self):
        """Optional hook for bar-by-bar live evaluation (overridden by stateful strategies)."""
        raise NotImplementedError(f"{self.name} does not implement signal_series()")
