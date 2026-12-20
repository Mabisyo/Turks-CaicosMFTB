"""Live readiness report: mode guard, paper gate and starter-size preview."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Mapping

from .. import core_bridge as cb
from ..config import get_path
from ..data.store import write_json
from ..risk.mode_guard import ModeGuard, load_gate_report

UTC = timezone.utc


def live_readiness(cfg: Mapping[str, Any], *, write_report: bool = False,
                   now: datetime | None = None) -> dict[str, Any]:
    guard = ModeGuard(cfg)
    blockers = guard.live_blockers()
    gate = load_gate_report(cfg)
    from ..backtest.broker import build_risk_limits

    base = build_risk_limits(cfg)
    limited, allowed_symbols = guard.starter_size(base)
    starter = dict((cfg.get("live", {}) or {}).get("starter_size", {}) or {})
    out: dict[str, Any] = {
        "generated_at": (now or datetime.now(tz=UTC)).isoformat(),
        "mode": guard.mode,
        "ready": len(blockers) == 0,
        "blockers": blockers,
        "gate": None if gate is None else {
            k: gate.get(k) for k in (
                "passed", "trading_days", "live_data_sessions", "complete_session_fraction",
                "risk_breaches", "unresolved_kill_switches", "generated_at",
            )
        },
        "starter_size": {
            "enabled": bool(starter.get("enabled", True)),
            "symbols": allowed_symbols,
            "max_order_shares": float(limited.max_order_shares),
            "max_shares_per_symbol": float(limited.max_shares_per_symbol),
            "max_notional_per_symbol": float(limited.max_notional_per_symbol),
            "max_gross_exposure": float(limited.max_gross_exposure),
            "scale_up_requires_config_change": bool(starter.get("scale_up_requires_config_change", True)),
        },
    }
    if write_report:
        path = get_path(cfg, "reports_dir") / "live_readiness.json"
        write_json(path, out)
        out["report_path"] = str(path)
    return out


__all__ = ["live_readiness"]
