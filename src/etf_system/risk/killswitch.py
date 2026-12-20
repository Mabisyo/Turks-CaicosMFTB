"""Standalone kill switch, loss-limit guard and health monitors.

The kill switch is an independent safety layer (it does not rely on strategy
code or the broker adapter) that latches a persistent ``ACTIVE`` state when a
manual request, a risk/loss breach, stale market data, a broker disconnect, a
latency spike or a streak of rejected orders is detected.  While active the
C++ risk engine rejects every new order and the trading engine flattens
existing positions.  The switch stays latched across restarts until an
explicit manual reset (CLI ``risk killswitch reset``).

State is mirrored to the SQL ``system_state`` and ``kill_switch_events``
tables so a separate process can read/trigger it.  An external process may
also trip the switch by creating the file named in ``ETF_KILL_SWITCH_FILE``
(or ``risk.kill_switch.external_file``).
"""

from __future__ import annotations

import json
import math
import os
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd

from ..data.store import new_id
from ..timeutils import ET, ExchangeCalendar

UTC = timezone.utc


def _utc(ts: datetime | pd.Timestamp | None = None, now_fn: Callable[[], datetime] | None = None) -> datetime:
    if ts is None:
        now = now_fn() if now_fn is not None else datetime.now(tz=UTC)
    else:
        now = ts.to_pydatetime() if isinstance(ts, pd.Timestamp) else ts
    if now.tzinfo is None:
        return now.replace(tzinfo=UTC)
    return now.astimezone(UTC)


def _json(obj: Any) -> str:
    def default(o: Any):
        if isinstance(o, (pd.Timestamp, datetime)):
            return o.isoformat()
        if isinstance(o, date):
            return o.isoformat()
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        return str(o)

    return json.dumps(obj, default=default, sort_keys=True)


def _sync_engine(df: pd.DataFrame) -> pd.DataFrame:
    if "ts_utc" in df.columns:
        df = df.copy()
        df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True)
    return df


# --------------------------------------------------------------------------- kill switch
class KillSwitch:
    """Latched, persistent, standalone kill switch."""

    def __init__(
        self,
        cfg: Mapping[str, Any],
        *,
        warehouse: Any | None = None,
        mode: str = "paper",
        now_fn: Callable[[], datetime] | None = None,
        state_key: str = "kill_switch",
        calendar: ExchangeCalendar | None = None,
    ):
        self.cfg = cfg
        self.warehouse = warehouse
        self.mode = str(mode).lower()
        self.now_fn = now_fn
        self.state_key = state_key
        self.calendar = calendar or ExchangeCalendar()
        self.cfg_ks = dict((cfg.get("risk", {}) or {}).get("kill_switch", {}) or {})

        self.active: bool = False
        self.source: str = ""
        self.reason: str = ""
        self.since: str | None = None
        self.event_id: str | None = None
        self.details: dict[str, Any] = {}
        self._latencies: deque[float] = deque(maxlen=max(1, int(self.cfg_ks.get("latency_window", 20))))
        self._rejects: deque[float] = deque()
        self.events_: list[dict[str, Any]] = []  # in-memory audit when no warehouse

        self._load_state()

    # ------------------------------------------------------------- state store
    def _read_state(self) -> dict[str, Any] | None:
        if self.warehouse is None:
            return None
        try:
            df = self.warehouse.sql.query_df(
                "SELECT value FROM system_state WHERE key = ?", [self.state_key]
            )
        except Exception:
            return None
        if df is None or df.empty:
            return None
        try:
            return json.loads(str(df["value"].iloc[0]))
        except Exception:
            return None

    def _load_state(self) -> None:
        st = self._read_state()
        if not st:
            return
        self.active = bool(st.get("active", False))
        self.source = str(st.get("source", "") or "")
        self.reason = str(st.get("reason", "") or "")
        self.since = st.get("since")
        self.event_id = st.get("event_id")
        self.details = dict(st.get("details") or {})

    def _write_state(self, ts: datetime) -> None:
        if self.warehouse is None:
            return
        df = pd.DataFrame([{
            "key": self.state_key,
            "value": json.dumps(self.status(), default=str, sort_keys=True),
            "updated_at": ts,
        }])
        self.warehouse.sql.upsert_df("system_state", df)

    def _insert_event(self, rec: dict[str, Any]) -> None:
        self.events_.append(rec)
        if self.warehouse is None:
            return
        df = pd.DataFrame([rec])
        if "ts_utc" in df.columns:
            df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True)
        if "resolved_ts" in df.columns:
            df["resolved_ts"] = pd.to_datetime(df["resolved_ts"], utc=True)
        self.warehouse.sql.upsert_df("kill_switch_events", df)

    def status(self) -> dict[str, Any]:
        return {
            "active": bool(self.active),
            "source": self.source,
            "reason": self.reason,
            "since": self.since,
            "event_id": self.event_id,
            "details": self.details,
            "mode": self.mode,
        }

    # --------------------------------------------------------------- lifecycle
    def activate(self, source: str, reason: str, details: Mapping[str, Any] | None = None,
                 ts: datetime | pd.Timestamp | None = None) -> bool:
        """Latch the switch.  Returns True only when this call activated it."""
        if self.active:
            return False
        t = _utc(ts, self.now_fn)
        self.active = True
        self.source = str(source)
        self.reason = str(reason)
        self.since = t.isoformat()
        self.event_id = new_id("KS")
        self.details = dict(details or {})
        sess = self.calendar.session_date(t)
        rec = {
            "event_id": self.event_id,
            "ts_utc": t,
            "source": self.source,
            "reason": self.reason,
            "active": True,
            "resolved_ts": None,
            "resolved_by": None,
            "mode": self.mode,
            "details_json": _json(self.details),
        }
        self._insert_event(rec)
        self._write_state(t)
        return True

    def reset(self, by: str = "manual", ts: datetime | pd.Timestamp | None = None) -> bool:
        """Manual re-enable.  Returns True if an active switch was cleared."""
        if not self.active:
            return False
        t = _utc(ts, self.now_fn)
        prev_id = self.event_id
        prev_source = self.source
        prev_reason = self.reason
        # Resolve the open activation row(s) in SQL.
        if self.warehouse is not None:
            try:
                self.warehouse.sql.execute(
                    "UPDATE kill_switch_events SET resolved_ts = ?, resolved_by = ? "
                    "WHERE active = TRUE AND resolved_ts IS NULL AND mode = ?",
                    [t, str(by), self.mode],
                )
            except Exception:  # pragma: no cover - defensive
                pass
        rec = {
            "event_id": new_id("KS"),
            "ts_utc": t,
            "source": "reset",
            "reason": f"manual reset by {by} (cleared {prev_source}: {prev_reason})",
            "active": False,
            "resolved_ts": t,
            "resolved_by": str(by),
            "mode": self.mode,
            "details_json": _json({"cleared_event_id": prev_id}),
        }
        self._insert_event(rec)
        self.active = False
        self.source = ""
        self.reason = ""
        self.since = None
        self.event_id = None
        self.details = {}
        self._write_state(t)
        return True

    def reload(self) -> bool:
        """Pick up external changes (SQL state or sentinel file).  Returns active."""
        st = self._read_state()
        if st is not None:
            stored_active = bool(st.get("active", False))
            if stored_active and not self.active:
                self.active = True
                self.source = str(st.get("source", "") or "")
                self.reason = str(st.get("reason", "") or "")
                self.since = st.get("since")
                self.event_id = st.get("event_id")
                self.details = dict(st.get("details") or {})
            elif not stored_active and self.active and self.source not in ("external_file",):
                # Another process cleared the switch via SQL.
                self.active = False
                self.source = ""
                self.reason = ""
                self.since = None
                self.event_id = None
                self.details = {}
        path = self.external_file_path()
        if path is not None and path.exists() and not self.active:
            try:
                txt = path.read_text(encoding="utf-8").strip()
            except Exception:
                txt = ""
            self.activate("external_file", txt or f"kill-switch sentinel file present: {path}",
                          {"file": str(path)})
        return self.active

    def external_file_path(self) -> Path | None:
        raw = self.cfg_ks.get("external_file") or os.environ.get("ETF_KILL_SWITCH_FILE")
        if not raw:
            return None
        p = Path(str(raw)).expanduser()
        return p if p.is_absolute() else Path.cwd() / p

    # ------------------------------------------------------------ health checks
    def record_latency(self, latency_ms: float, ts: datetime | pd.Timestamp | None = None) -> bool:
        """Record an order/round-trip latency sample; trip on p99 breach."""
        if latency_ms is None or not np.isfinite(latency_ms):
            return False
        self._latencies.append(float(latency_ms))
        limit = float(self.cfg_ks.get("latency_p99_ms", 2000.0))
        if len(self._latencies) >= max(1, int(self.cfg_ks.get("latency_window", 20))) and float(np.percentile(self._latencies, 99)) > limit:
            return self.activate(
                "latency",
                f"LATENCY_P99 {float(np.percentile(self._latencies, 99)):.1f}ms > {limit:.1f}ms",
                {"samples": list(self._latencies), "limit_ms": limit}, ts,
            )
        return False

    def record_reject(self, ts: datetime | pd.Timestamp | None = None) -> bool:
        """Record a rejected order; trip on ``reject_streak`` in ``reject_window_sec``."""
        t = _utc(ts, self.now_fn)
        now_sec = t.timestamp()
        self._rejects.append(now_sec)
        window = float(self.cfg_ks.get("reject_window_sec", 60.0))
        while self._rejects and now_sec - self._rejects[0] > window:
            self._rejects.popleft()
        streak = int(self.cfg_ks.get("reject_streak", 5))
        if len(self._rejects) >= max(1, streak):
            return self.activate(
                "repeated_rejects",
                f"REPEATED_REJECTS {len(self._rejects)} rejects within {window:.0f}s",
                {"rejects": len(self._rejects), "window_sec": window}, t,
            )
        return False

    def check_health(
        self,
        now_ts: datetime | pd.Timestamp | None = None,
        *,
        last_data_ts: datetime | pd.Timestamp | None = None,
        last_broker_msg_ts: datetime | pd.Timestamp | None = None,
        last_heartbeat_ts: datetime | pd.Timestamp | None = None,
        broker_connected: bool = True,
    ) -> str | None:
        """Check stale data / connectivity / heartbeat conditions.

        Returns the reason string if the switch is (or became) active because
        of a health condition, else None.
        """
        now = _utc(now_ts, self.now_fn)
        now_s = now.timestamp()

        def age(ts):
            if ts is None:
                return math.inf
            return max(0.0, now_s - _utc(ts).timestamp())

        stale_sec = float(self.cfg_ks.get("stale_data_sec", 30.0))
        if last_data_ts is None or age(last_data_ts) > stale_sec:
            a = age(last_data_ts)
            reason = f"STALE_DATA age={'inf' if not math.isfinite(a) else f'{a:.1f}s'} > {stale_sec:.1f}s"
            self.activate("stale_data", reason, {"age_sec": None if not math.isfinite(a) else a,
                                                  "limit_sec": stale_sec}, now)
            return reason
        if not broker_connected:
            reason = "BROKER_DISCONNECTED"
            self.activate("disconnect", reason, {}, now)
            return reason
        disc_sec = float(self.cfg_ks.get("broker_disconnect_sec", 15.0))
        if last_broker_msg_ts is not None and age(last_broker_msg_ts) > disc_sec:
            a = age(last_broker_msg_ts)
            reason = f"BROKER_DISCONNECT age={a:.1f}s > {disc_sec:.1f}s"
            self.activate("disconnect", reason, {"age_sec": a, "limit_sec": disc_sec}, now)
            return reason
        hb_sec = float(self.cfg_ks.get("heartbeat_timeout_sec", 15.0))
        if last_heartbeat_ts is not None and age(last_heartbeat_ts) > hb_sec:
            a = age(last_heartbeat_ts)
            reason = f"HEARTBEAT_TIMEOUT age={a:.1f}s > {hb_sec:.1f}s"
            self.activate("disconnect", reason, {"age_sec": a, "limit_sec": hb_sec}, now)
            return reason
        if self.active:
            return self.reason
        return None


# --------------------------------------------------------------------------- loss limits
@dataclass
class LossTrigger:
    rule: str
    loss: float
    limit: float
    message: str


class LossGuard:
    """Tracks daily / weekly loss and peak-to-trough drawdown against hard limits.

    Anchors roll on exchange-local session and ISO-week boundaries; overnight
    and weekend gaps count against the new day/week because the anchor is the
    prior session's closing equity, not the first mark of the new session.
    """

    STATE_KEY = "risk_controller_state"

    def __init__(
        self,
        cfg: Mapping[str, Any],
        *,
        now_fn: Callable[[], datetime] | None = None,
        calendar: ExchangeCalendar | None = None,
        state: Mapping[str, Any] | None = None,
    ):
        self.cfg = cfg
        self.now_fn = now_fn
        self.calendar = calendar or ExchangeCalendar()
        lc = dict((cfg.get("risk", {}) or {}).get("loss_limits", {}) or {})
        self.daily_limit = float(lc.get("daily_loss_limit", 0.0) or 0.0)
        self.weekly_limit = float(lc.get("weekly_loss_limit", 0.0) or 0.0)
        self.drawdown_limit = float(lc.get("max_drawdown_limit", 0.0) or 0.0)
        self.flatten_on_breach = bool(lc.get("flatten_on_breach", True))
        self.halt_until_manual_reset = bool(lc.get("halt_until_manual_reset", True))

        self.day_start_equity: float | None = None
        self.week_start_equity: float | None = None
        self.peak_equity: float | None = None
        self.last_equity: float | None = None
        self.current_date: date | None = None
        self.current_week: tuple[int, int] | None = None
        if state:
            self._restore(state)

    def _restore(self, st: Mapping[str, Any]) -> None:
        def f(v):
            return None if v is None else float(v)

        self.day_start_equity = f(st.get("day_start_equity"))
        self.week_start_equity = f(st.get("week_start_equity"))
        self.peak_equity = f(st.get("peak_equity"))
        self.last_equity = f(st.get("last_equity"))
        d = st.get("current_date")
        self.current_date = date.fromisoformat(d) if d else None
        w = st.get("current_week")
        self.current_week = (int(w[0]), int(w[1])) if w else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "day_start_equity": self.day_start_equity,
            "week_start_equity": self.week_start_equity,
            "peak_equity": self.peak_equity,
            "last_equity": self.last_equity,
            "current_date": self.current_date.isoformat() if self.current_date else None,
            "current_week": list(self.current_week) if self.current_week else None,
        }

    def update(self, equity: float, ts: datetime | pd.Timestamp | None = None) -> list[LossTrigger]:
        """Feed current equity; returns any breached limits."""
        if equity is None or not np.isfinite(equity):
            return []
        equity = float(equity)
        t = _utc(ts, self.now_fn)
        sess = t.astimezone(ET).date()
        week = (sess.isocalendar()[0], sess.isocalendar()[1])
        prev_equity = self.last_equity

        if self.current_date is None:
            self.day_start_equity = equity
        elif sess != self.current_date:
            # Anchor new day at prior closing equity so overnight gaps count.
            self.day_start_equity = prev_equity if prev_equity is not None else equity
        if self.current_week is None:
            self.week_start_equity = equity
        elif week != self.current_week:
            self.week_start_equity = prev_equity if prev_equity is not None else equity
        self.current_date = sess
        self.current_week = week
        if self.day_start_equity is None:
            self.day_start_equity = equity
        if self.week_start_equity is None:
            self.week_start_equity = equity
        self.peak_equity = max(equity, self.peak_equity if self.peak_equity is not None else equity)
        self.last_equity = equity

        triggers: list[LossTrigger] = []
        if self.daily_limit > 0 and self.day_start_equity is not None:
            loss = self.day_start_equity - equity
            if loss >= self.daily_limit:
                triggers.append(LossTrigger(
                    "DAILY_LOSS_LIMIT", loss, self.daily_limit,
                    f"daily loss ${loss:,.2f} >= limit ${self.daily_limit:,.2f}",
                ))
        if self.weekly_limit > 0 and self.week_start_equity is not None:
            loss = self.week_start_equity - equity
            if loss >= self.weekly_limit:
                triggers.append(LossTrigger(
                    "WEEKLY_LOSS_LIMIT", loss, self.weekly_limit,
                    f"weekly loss ${loss:,.2f} >= limit ${self.weekly_limit:,.2f}",
                ))
        if self.drawdown_limit > 0 and self.peak_equity is not None:
            dd = self.peak_equity - equity
            if dd >= self.drawdown_limit:
                triggers.append(LossTrigger(
                    "MAX_DRAWDOWN_LIMIT", dd, self.drawdown_limit,
                    f"drawdown ${dd:,.2f} >= limit ${self.drawdown_limit:,.2f} (peak ${self.peak_equity:,.2f})",
                ))
        return triggers

    def reset(self, equity: float, ts: datetime | pd.Timestamp | None = None) -> None:
        """Manual re-enable: re-anchor all limits at current equity."""
        t = _utc(ts, self.now_fn)
        eq = float(equity) if equity is not None and np.isfinite(equity) else (self.last_equity or 0.0)
        sess = t.astimezone(ET).date()
        self.day_start_equity = eq
        self.week_start_equity = eq
        self.peak_equity = eq
        self.last_equity = eq
        self.current_date = sess
        self.current_week = (sess.isocalendar()[0], sess.isocalendar()[1])

    def snapshot(self) -> dict[str, Any]:
        return {
            "daily_loss_limit": self.daily_limit,
            "weekly_loss_limit": self.weekly_limit,
            "max_drawdown_limit": self.drawdown_limit,
            "day_start_equity": self.day_start_equity,
            "week_start_equity": self.week_start_equity,
            "peak_equity": self.peak_equity,
            "last_equity": self.last_equity,
            "current_date": self.current_date.isoformat() if self.current_date else None,
            "day_loss": (self.day_start_equity - self.last_equity) if self.day_start_equity is not None and self.last_equity is not None else None,
            "week_loss": (self.week_start_equity - self.last_equity) if self.week_start_equity is not None and self.last_equity is not None else None,
            "drawdown": (self.peak_equity - self.last_equity) if self.peak_equity is not None and self.last_equity is not None else None,
        }
