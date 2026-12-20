"""Risk controller: loss limits, stress throttle, kill-switch and audit trail.

``RiskController`` is the single risk authority shared by backtests, paper
sessions and live execution.  It owns:

* ``KillSwitch`` - latched manual/risk/stale-data/disconnect/latency/reject
  trip with persistent SQL state and explicit manual reset,
* ``LossGuard`` - daily/weekly loss and max-drawdown anchors with flatten &
  halt until manual re-enable,
* ``StressMonitor`` - vol spike / gap / spread widening / circuit breaker
  throttle written into C++ ``RiskLimits``,

and mirrors every action into the C++ ``RiskEngine`` (kill switch, stress
limits) so the compiled pre-trade gate is the enforcement point.
"""

from __future__ import annotations

import json
import math
from datetime import datetime
from typing import Any, Mapping

import numpy as np
import pandas as pd

from ..data.store import new_id
from ..timeutils import ET, UTC, ExchangeCalendar
from .killswitch import KillSwitch, LossGuard, LossTrigger, _json, _utc
from .stress import StressMonitor, StressState


def _sql(warehouse):
    return getattr(warehouse, "sql", warehouse)


class RiskController:
    def __init__(
        self,
        cfg: Mapping[str, Any],
        *,
        warehouse: Any | None = None,
        mode: str = "paper",
        calendar: ExchangeCalendar | None = None,
        now_fn=None,
        engine=None,
        limits=None,
        kill_switch: KillSwitch | None = None,
    ):
        self.cfg = cfg
        self.warehouse = warehouse
        self.mode = str(mode).lower()
        self.calendar = calendar or ExchangeCalendar()
        self.now_fn = now_fn
        self.engine = engine
        self.limits = limits
        self.kill_switch = kill_switch or KillSwitch(
            cfg, warehouse=warehouse, mode=self.mode, now_fn=now_fn, calendar=self.calendar,
        )
        self.stress = StressMonitor(cfg, calendar=self.calendar)
        self.loss_guard = LossGuard(cfg, now_fn=now_fn, calendar=self.calendar)
        self._loss_halted = False
        self.halt_until_manual_reset = bool(
            ((cfg.get("risk", {}) or {}).get("loss_limits", {}) or {}).get("halt_until_manual_reset", True)
        )
        self.events: list[dict[str, Any]] = []
        if self.engine is not None:
            self.bind_engine(self.engine, limits=self.limits)

    # ------------------------------------------------------------------ engine
    def bind_engine(self, engine, *, limits=None) -> None:
        """Attach the C++ ``RiskEngine`` and push current safety state into it."""
        self.engine = engine
        if limits is not None:
            self.limits = limits
        self._sync_engine()

    def _sync_engine(self) -> None:
        if self.engine is None:
            return
        active = bool(self.kill_switch.active)
        reason = self.kill_switch.reason if active else ""
        self.engine.set_kill_switch(active, reason)
        if self.limits is not None:
            st = self.stress.state
            size_factor = 1.0 if self._loss_halted else float(st.size_factor)
            self.limits.stress_size_factor = size_factor
            self.limits.new_entries_allowed = not bool(self._loss_halted or st.halted)
            self.limits.allow_short_selling = bool(self.limits.allow_short_selling)
            self.engine.set_limits(self.limits)

    def observe_market(self, symbol: str, **kwargs) -> StressState:
        """Feed one causal market observation into the stress monitor (no sync)."""
        return self.stress.update(symbol, **kwargs)

    def sync(self) -> None:
        """Push current kill-switch / stress state into the C++ engine."""
        if self.limits is not None:
            self.stress.apply_to_limits(self.limits)
        self._sync_engine()

    def apply_stress(self, symbol: str | None = None, **kwargs) -> StressState:
        """Optionally feed a market observation into ``StressMonitor`` and sync."""
        if symbol is not None:
            self.stress.update(symbol, **kwargs)
        if self.limits is not None:
            self.stress.apply_to_limits(self.limits)
        self._sync_engine()
        return self.stress.state

    # ----------------------------------------------------------------- status
    @property
    def kill_switch_active(self) -> bool:
        return bool(self.kill_switch.active)

    @property
    def trading_halted(self) -> bool:
        """New risk-increasing orders must be blocked (flatten still allowed)."""
        return bool(self.kill_switch.active or self._loss_halted)

    @property
    def new_entries_allowed(self) -> bool:
        return bool(not self.trading_halted and not self.stress.state.halted)

    @property
    def flatten_requested(self) -> bool:
        return self.trading_halted

    def status(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "trading_halted": self.trading_halted,
            "new_entries_allowed": self.new_entries_allowed,
            "loss_halted": self._loss_halted,
            "kill_switch": self.kill_switch.status(),
            "loss_guard": self.loss_guard.snapshot(),
            "stress": self.stress.state.to_dict(),
            "engine_kill_switch": bool(self.engine.kill_switch_active()) if self.engine is not None else None,
        }

    # ------------------------------------------------------------------ events
    def _record_event(self, *, ts: datetime, rule: str, message: str, action: str,
                      severity: str = "warning", symbol: str | None = None,
                      details: Mapping[str, Any] | None = None) -> dict[str, Any]:
        t = _utc(ts, self.now_fn)
        rec = {
            "event_id": new_id("RSK"),
            "ts_utc": t,
            "severity": severity,
            "rule": rule,
            "symbol": symbol,
            "message": message,
            "action": action,
            "details_json": _json(dict(details or {})),
            "mode": self.mode,
            "session_date": self.calendar.session_date(t),
        }
        self.events.append(rec)
        if self.warehouse is not None:
            try:
                _sql(self.warehouse).upsert_df("risk_events", pd.DataFrame([rec]))
            except Exception:  # pragma: no cover - audit failure must not mask safety action
                pass
        return rec

    def drain_events(self) -> list[dict[str, Any]]:
        out = self.events
        self.events = []
        return out

    # ------------------------------------------------------------- session start
    def on_session_start(self, session_date: Any, ts: datetime | pd.Timestamp | None = None) -> None:
        self.stress.start_session(session_date)
        if self._loss_halted and not self.halt_until_manual_reset and self.kill_switch.source == "risk":
            # explicit config allows auto re-enable next session; default is manual
            self.kill_switch.reset("auto_session_reset", ts)
            self._loss_halted = False
        self._sync_engine()

    # ---------------------------------------------------------------- equity
    def on_equity(self, equity: float, ts: datetime | pd.Timestamp | None = None) -> list[LossTrigger]:
        """Feed current equity; on breach flatten + halt until manual reset."""
        triggers = self.loss_guard.update(equity, ts)
        if not triggers:
            return []
        t = _utc(ts, self.now_fn)
        names = ",".join(tr.rule for tr in triggers)
        for tr in triggers:
            self._record_event(
                ts=t, rule=tr.rule, message=tr.message, action="flatten_halt",
                severity="critical", details={"loss": tr.loss, "limit": tr.limit},
            )
        self._loss_halted = True
        self.kill_switch.activate(
            "risk", f"LOSS_LIMIT_BREACH {names}: " + "; ".join(tr.message for tr in triggers),
            details={"triggers": [{"rule": tr.rule, "loss": tr.loss, "limit": tr.limit} for tr in triggers]},
            ts=t,
        )
        self._sync_engine()
        return triggers

    def manual_reset(
        self, equity: float | None = None, *, by: str = "manual",
        ts: datetime | pd.Timestamp | None = None,
    ) -> dict[str, Any]:
        """Explicit manual re-enable: clears the kill switch and re-anchors loss limits."""
        t = _utc(ts, self.now_fn)
        was_active = bool(self.kill_switch.active or self._loss_halted)
        if equity is not None and np.isfinite(equity):
            eq = float(equity)
        else:
            last = self.loss_guard.snapshot().get("last_equity")
            eq = float(last) if last is not None and np.isfinite(last) and float(last) > 0 else None
        self.kill_switch.reset(by=by, ts=t)
        if eq is not None and eq > 0:
            self.loss_guard.reset(eq, ts=t)
        self._loss_halted = False
        self._record_event(
            ts=t, rule="MANUAL_RESET", message=f"risk controls re-enabled by {by}",
            action="reset", severity="info",
            details={"previously_active": was_active, "equity_anchor": eq},
        )
        self._sync_engine()
        return self.status()

    # -------------------------------------------------------------- health hooks
    def check_health(self, now_ts=None, **kwargs) -> str | None:
        reason = self.kill_switch.check_health(now_ts, **kwargs)
        if reason is not None:
            self._record_event(
                ts=_utc(now_ts, self.now_fn), rule=f"KILL_SWITCH_{self.kill_switch.source.upper()}",
                message=reason, action="halt", severity="critical",
                details=self.kill_switch.details,
            )
            self._sync_engine()
        return reason

    def record_reject(self, ts=None) -> bool:
        tripped = self.kill_switch.record_reject(ts)
        if tripped:
            self._record_event(
                ts=_utc(ts, self.now_fn), rule="KILL_SWITCH_REPEATED_REJECTS",
                message=self.kill_switch.reason, action="halt", severity="critical",
                details=self.kill_switch.details,
            )
            self._sync_engine()
        return tripped

    def record_latency(self, latency_ms: float, ts=None) -> bool:
        tripped = self.kill_switch.record_latency(latency_ms, ts)
        if tripped:
            self._record_event(
                ts=_utc(ts, self.now_fn), rule="KILL_SWITCH_LATENCY",
                message=self.kill_switch.reason, action="halt", severity="critical",
                details=self.kill_switch.details,
            )
            self._sync_engine()
        return tripped

    def trip_manual(self, reason: str = "manual kill switch", by: str = "operator", ts=None) -> bool:
        tripped = self.kill_switch.activate("manual", f"{reason} (by {by})", {"by": by}, ts=ts)
        if tripped:
            self._record_event(
                ts=_utc(ts, self.now_fn), rule="KILL_SWITCH_MANUAL", message=reason,
                action="halt", severity="critical", details={"by": by},
            )
            self._sync_engine()
        return tripped

    def reload_external(self) -> bool:
        active = self.kill_switch.reload()
        self._sync_engine()
        return active
