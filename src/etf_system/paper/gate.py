"""Paper-trading gate evaluation and report generation.

Paper sessions are read from the ``paper_days`` table (written by
``PaperTradingEngine``).  Only sessions that are complete regular sessions on
live vendor data with the full risk stack running and no risk breaches count
toward the LIVE gate.  The result is written to ``reports/paper_gate.json``
and consumed by ``ModeGuard`` before any LIVE order can be sent.
"""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from ..config import PROJECT_ROOT, get_path
from ..data.store import write_json

UTC = timezone.utc

REQUIRED_COMPONENTS = ("data_feed", "strategy", "risk", "execution", "monitoring", "paper_engine")


def _sql(warehouse):
    return getattr(warehouse, "sql", warehouse)


def gate_report_path(cfg: Mapping[str, Any]) -> Path:
    raw = ((cfg.get("paper", {}) or {}).get("gate", {}) or {}).get("report_path") or "reports/paper_gate.json"
    norm = str(raw).replace("\\", "/")
    if norm == "reports/paper_gate.json":
        return get_path(cfg, "reports_dir") / "paper_gate.json"
    p = Path(str(raw)).expanduser()
    return p if p.is_absolute() else PROJECT_ROOT / p


def _as_date(v: Any) -> date | None:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    try:
        return pd.Timestamp(v).date()
    except Exception:
        try:
            return date.fromisoformat(str(v)[:10])
        except Exception:
            return None


def _bool(v: Any) -> bool:
    if v is None:
        return False
    if isinstance(v, str):
        return v.strip().lower() in ("true", "1", "yes", "t")
    return bool(v)


def evaluate_paper_gate(
    warehouse,
    cfg: Mapping[str, Any],
    *,
    write: bool = True,
    now: datetime | None = None,
) -> dict[str, Any]:
    gate_cfg = dict((cfg.get("paper", {}) or {}).get("gate", {}) or {})
    paper_cfg = dict(cfg.get("paper", {}) or {})
    count_toward = bool(paper_cfg.get("count_toward_gate", True))
    min_days = int(gate_cfg.get("min_trading_days", 30))
    min_complete = float(gate_cfg.get("min_complete_session_fraction", 0.95))
    max_breaches = int(gate_cfg.get("max_risk_breaches", 0))
    max_dq_fail = int(gate_cfg.get("max_data_quality_failures", 0))
    max_unresolved = int(gate_cfg.get("max_unresolved_kill_switches", 0))
    require_live = bool(gate_cfg.get("require_live_data", True))
    require_components = bool(gate_cfg.get("require_all_components", True))
    min_fills = int(gate_cfg.get("min_fills", 0))
    max_dd = float(gate_cfg.get("max_drawdown_pct", 0.05))

    sql = _sql(warehouse)
    try:
        days_df = sql.query_df("SELECT * FROM paper_days WHERE mode = 'paper' ORDER BY session_date")
    except Exception:
        days_df = pd.DataFrame()
    if days_df is None:
        days_df = pd.DataFrame()

    sessions = []
    for r in days_df.to_dict(orient="records"):
        d = _as_date(r.get("session_date"))
        sessions.append({
            "session_date": d.isoformat() if d else None,
            "data_source": r.get("data_source"),
            "live_data": _bool(r.get("live_data")),
            "complete_session": _bool(r.get("complete_session")),
            "data_quality_ok": _bool(r.get("data_quality_ok")),
            "risk_breaches": int(r.get("risk_breaches") or 0),
            "kill_switch_events": int(r.get("kill_switch_events") or 0),
            "fills": int(r.get("fills") or 0),
            "orders": int(r.get("orders") or 0),
            "signals": int(r.get("signals") or 0),
            "net_pnl": float(r.get("net_pnl") or 0.0),
            "max_drawdown": float(r.get("max_drawdown") or 0.0),
        })

    n_total = len(sessions)
    live_sessions = [s for s in sessions if s["live_data"]]
    complete_sessions = [s for s in sessions if s["complete_session"]]
    dq_failures = sum(1 for s in sessions if not s["data_quality_ok"])
    risk_breaches = sum(int(s["risk_breaches"]) for s in sessions)
    total_fills = sum(int(s["fills"]) for s in sessions)
    session_max_dd = max([s["max_drawdown"] for s in sessions], default=0.0)

    # A session counts toward trading_days only when it satisfies every
    # eligibility condition (live data, complete, clean DQ, no breaches,
    # no kill-switch events, and count_toward_gate enabled).
    def qualifies(s: Mapping[str, Any]) -> bool:
        return bool(
            count_toward and s["live_data"] and s["complete_session"] and s["data_quality_ok"]
            and int(s["risk_breaches"]) == 0 and int(s["kill_switch_events"]) == 0
        )

    qualifying = [s for s in sessions if qualifies(s)]
    trading_days = len(qualifying)
    complete_fraction = (len(complete_sessions) / n_total) if n_total else 0.0

    # unresolved kill switches (global for paper mode)
    unresolved_ks = 0
    try:
        ks_df = sql.query_df(
            "SELECT * FROM kill_switch_events WHERE mode = 'paper' AND active = TRUE AND resolved_ts IS NULL"
        )
        unresolved_ks = int(len(ks_df)) if ks_df is not None else 0
    except Exception:
        unresolved_ks = 0

    # component heartbeats
    present_components: set[str] = set()
    try:
        hb = sql.query_df("SELECT DISTINCT component FROM heartbeats")
        if hb is not None and not hb.empty:
            present_components = {str(c) for c in hb["component"].dropna().tolist()}
    except Exception:
        pass
    required_components = list(gate_cfg.get("required_components") or REQUIRED_COMPONENTS)
    missing_components = [c for c in required_components if c not in present_components]

    data_sources = sorted({str(s["data_source"]) for s in sessions if s.get("data_source")})
    blockers: list[str] = []
    if trading_days < min_days:
        blockers.append(f"trading_days {trading_days} < required {min_days}")
    if complete_fraction < min_complete:
        blockers.append(f"complete_session_fraction {complete_fraction:.3f} < required {min_complete:.3f}")
    if risk_breaches > max_breaches:
        blockers.append(f"risk_breaches {risk_breaches} > allowed {max_breaches}")
    if dq_failures > max_dq_fail:
        blockers.append(f"data_quality_failures {dq_failures} > allowed {max_dq_fail}")
    if unresolved_ks > max_unresolved:
        blockers.append(f"unresolved_kill_switches {unresolved_ks} > allowed {max_unresolved}")
    if require_live and len(live_sessions) < min_days:
        blockers.append(f"live_data_sessions {len(live_sessions)} < required {min_days}")
    if require_components and missing_components:
        blockers.append(f"missing components: {', '.join(missing_components)}")
    if total_fills < min_fills:
        blockers.append(f"fills {total_fills} < required {min_fills}")
    if session_max_dd > max_dd:
        blockers.append(f"max_drawdown {session_max_dd:.4f} > allowed {max_dd:.4f}")
    if not count_toward:
        blockers.append("paper.count_toward_gate is false")

    passed = len(blockers) == 0
    report: dict[str, Any] = {
        "generated_at": (now or datetime.now(tz=UTC)).isoformat(),
        "mode": "paper",
        "passed": bool(passed),
        "trading_days": trading_days,
        "sessions_total": n_total,
        "live_data_sessions": len(live_sessions),
        "complete_sessions": len(complete_sessions),
        "complete_session_fraction": complete_fraction,
        "risk_breaches": risk_breaches,
        "data_quality_failures": dq_failures,
        "unresolved_kill_switches": unresolved_ks,
        "total_fills": total_fills,
        "max_drawdown": session_max_dd,
        "max_drawdown_pct": session_max_dd,
        "max_drawdown_allowed": max_dd,
        "missing_components": missing_components,
        "present_components": sorted(present_components),
        "data_sources": data_sources,
        "thresholds": {
            "min_trading_days": min_days, "min_complete_session_fraction": min_complete,
            "max_risk_breaches": max_breaches, "max_data_quality_failures": max_dq_fail,
            "max_unresolved_kill_switches": max_unresolved, "require_live_data": require_live,
            "require_all_components": require_components, "min_fills": min_fills,
            "max_drawdown_pct": max_dd,
        },
        "blockers": blockers,
        "sessions": sessions,
    }
    if write:
        path = gate_report_path(cfg)
        write_json(path, report)
        report["report_path"] = str(path)
    return report


__all__ = ["evaluate_paper_gate", "gate_report_path", "REQUIRED_COMPONENTS"]
