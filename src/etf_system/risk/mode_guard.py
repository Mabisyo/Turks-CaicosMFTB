"""Mode guard (BACKTEST / PAPER / LIVE) and live starter-size limits.

LIVE trading requires all of:
1. the mode is explicitly ``LIVE`` in the loaded config,
2. ``live.enabled`` is true and ``live.acknowledge_risk`` is true,
3. a passing paper-trading gate report exists at ``live.paper_gate_report``
   (>= 30 complete live-data paper sessions, no breaches, etc.),
4. starter-size limits are applied (SPY/QQQ only, tiny share/notional caps)
   unless the operator deliberately changes the config.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from .. import core_bridge as cb
from ..config import PROJECT_ROOT, get_path

MODES = ("BACKTEST", "PAPER", "LIVE")


class ModeError(RuntimeError):
    """Raised when a trading mode precondition is not satisfied."""


def normalize_mode(value: Any) -> str:
    m = str(value or "").strip().upper()
    if m not in MODES:
        raise ModeError(f"unknown trading mode {value!r}; expected one of {MODES}")
    return m


def config_mode(cfg: Mapping[str, Any]) -> str:
    mode = normalize_mode(cfg.get("mode", "PAPER"))
    # A backtest config layer loaded through load_config("backtest") leaves the
    # merged mode as BACKTEST; load_config("paper") sets mode PAPER.
    return mode


def _report_path(cfg: Mapping[str, Any]) -> Path:
    raw = (cfg.get("live", {}) or {}).get("paper_gate_report") or "reports/paper_gate.json"
    p = Path(str(raw)).expanduser()
    if p.is_absolute():
        return p
    # Prefer the configured reports_dir when the report is the default relative path.
    if str(raw).replace("\\", "/") == "reports/paper_gate.json":
        return get_path(cfg, "reports_dir") / "paper_gate.json"
    return PROJECT_ROOT / p


def load_gate_report(cfg: Mapping[str, Any]) -> dict[str, Any] | None:
    path = _report_path(cfg)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def gate_report_passes(gate: Mapping[str, Any] | None, cfg: Mapping[str, Any]) -> tuple[bool, list[str]]:
    """Check a paper-gate report against the live readiness requirements."""
    reasons: list[str] = []
    if not gate:
        return False, ["paper gate report missing"]
    if gate.get("passed") is not True:
        reasons.append("paper gate report has passed=false")
    guard = (cfg.get("risk", {}) or {}).get("mode_guard", {}) or {}
    min_days = int(guard.get("min_paper_trading_days", 30))
    days = gate.get("trading_days", gate.get("n_sessions", 0)) or 0
    if int(days) < min_days:
        reasons.append(f"paper trading days {int(days)} < required {min_days}")
    if gate.get("live_data_sessions") is not None and int(gate.get("live_data_sessions") or 0) < min_days:
        reasons.append(f"live-data paper sessions {int(gate.get('live_data_sessions') or 0)} < required {min_days}")
    if gate.get("unresolved_kill_switches", 0):
        reasons.append("unresolved kill switch events in paper report")
    if gate.get("risk_breaches", 0):
        reasons.append("risk breaches in paper report")
    return (len(reasons) == 0), reasons


class ModeGuard:
    """Checks that the current mode is permitted to trade."""

    def __init__(self, cfg: Mapping[str, Any]):
        self.cfg = cfg
        self.mode = config_mode(cfg)

    def live_blockers(self) -> list[str]:
        reasons: list[str] = []
        live = self.cfg.get("live", {}) or {}
        if self.mode != "LIVE":
            reasons.append(f"mode is {self.mode}, not LIVE")
        if not bool(live.get("enabled", False)):
            reasons.append("live.enabled is false")
        if not bool(live.get("acknowledge_risk", False)):
            reasons.append("live.acknowledge_risk is false")
        guard = (self.cfg.get("risk", {}) or {}).get("mode_guard", {}) or {}
        require_gate = bool(guard.get("require_paper_report_for_live", True))
        if require_gate:
            gate = load_gate_report(self.cfg)
            ok, why = gate_report_passes(gate, self.cfg)
            if not ok:
                reasons.extend(why)
        return reasons

    def verify(self) -> None:
        """Raise ``ModeError`` unless the current mode may trade."""
        if self.mode == "LIVE":
            blockers = self.live_blockers()
            if blockers:
                raise ModeError("LIVE trading blocked: " + "; ".join(blockers))
        elif self.mode not in ("BACKTEST", "PAPER"):
            raise ModeError(f"unsupported mode {self.mode!r}")

    def allowed(self) -> bool:
        try:
            self.verify()
            return True
        except ModeError:
            return False

    def starter_size(self, limits: cb.RiskLimits | None = None) -> tuple[cb.RiskLimits, list[str]]:
        """Return risk limits constrained by ``live.starter_size`` (LIVE only)."""
        lim = limits if limits is not None else cb.RiskLimits()
        starter = (self.cfg.get("live", {}) or {}).get("starter_size", {}) or {}
        symbols: list[str] = []
        if self.mode == "LIVE" and bool(starter.get("enabled", True)):
            symbols = [str(s).upper() for s in (starter.get("symbols") or ["SPY", "QQQ"])]
            max_order_shares = float(starter.get("max_order_shares", 1))
            max_shares = float(starter.get("max_shares_per_symbol", 5))
            max_notional = float(starter.get("max_notional_per_symbol", 5000))
            max_gross = float(starter.get("max_gross_exposure", 5000))
            lim.max_order_shares = min(float(lim.max_order_shares), max_order_shares)
            lim.max_shares_per_symbol = min(float(lim.max_shares_per_symbol), max_shares)
            lim.max_notional_per_symbol = min(float(lim.max_notional_per_symbol), max_notional)
            lim.max_gross_exposure = min(float(lim.max_gross_exposure), max_gross)
            lim.max_net_exposure = min(float(lim.max_net_exposure), max_gross)
            lim.max_order_notional = min(float(lim.max_order_notional), max_notional)
        return lim, symbols


__all__ = [
    "MODES", "ModeError", "ModeGuard", "normalize_mode", "config_mode",
    "gate_report_passes", "load_gate_report",
]
