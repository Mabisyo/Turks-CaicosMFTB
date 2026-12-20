"""Optional kill-switch status and request-only emergency control.

The dashboard can never place orders or change positions.  When (and only when)
``kill_switch.enabled`` is true, it may insert ONE new row with status
``PENDING`` into ``kill_switch_requests``.  A separate risk process (outside
this dashboard) is expected to poll that table and act on pending requests.
The button is disabled by default and requires typing a confirmation phrase.

Writes use a separate engine (``writer_url`` or ``database_url``) that is only
created on demand when a valid request is submitted.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
from sqlalchemy.engine import Engine

from . import cache
from .db import Database, make_engine
from .queries import get_kill_switch_events, get_kill_switch_requests

NY_TZ = ZoneInfo("America/New_York")


def validate_request(cfg: Any, phrase: str, reason: str) -> tuple[bool, str]:
    """Validate a kill-switch request before any database write."""
    if not cfg.kill_switch_enabled:
        return False, "Kill-switch requests are disabled in configuration."
    if (phrase or "").strip() != cfg.kill_switch_confirm_phrase:
        return False, "Confirmation phrase does not match exactly."
    if len((reason or "").strip()) < 5:
        return False, "Please provide a short reason (at least 5 characters)."
    return True, ""


def kill_switch_status(db: Database, mode: str) -> dict[str, Any]:
    """Current kill-switch state, latest event and pending request count."""
    events = get_kill_switch_events(db, mode, limit=50)
    requests = get_kill_switch_requests(db, limit=20)
    active_rows = events.loc[events["active"].astype(bool)] if not events.empty else events
    active = not active_rows.empty
    latest = events.iloc[0].to_dict() if not events.empty else None
    pending = requests.loc[requests["status"].astype(str).str.upper() == "PENDING"] if not requests.empty else requests
    return {
        "active": active,
        "latest_event": latest,
        "events": events,
        "requests": requests,
        "pending_requests": int(len(pending)),
    }


def _writer_engine(cfg: Any) -> Engine:
    url = cfg.writer_url or cfg.database_url
    return make_engine(url, read_only=False, timeout_seconds=cfg.query_timeout_seconds,
                       base_dir=cfg.dashboard_dir)


def submit_request(cfg: Any, phrase: str, reason: str, *, requested_by: str = "dashboard") -> tuple[bool, str]:
    """Insert a PENDING kill-switch request row.  Returns ``(ok, message)``.

    The new row id is included in the success message for audit purposes.
    """
    ok, error = validate_request(cfg, phrase, reason)
    if not ok:
        return False, error

    now = datetime.now(timezone.utc)
    row = {
        "request_id": f"ksr-{uuid.uuid4().hex[:16]}",
        "ts_utc": now,
        "session_date": now.astimezone(NY_TZ).date(),
        "requested_by": str(requested_by)[:64],
        "reason": reason.strip()[:2000],
        "status": "PENDING",
        "source": "dashboard",
    }
    engine: Engine | None = None
    try:
        engine = _writer_engine(cfg)
        from sqlalchemy import text

        with engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO kill_switch_requests "
                    "(request_id, ts_utc, session_date, requested_by, reason, status, source) "
                    "VALUES (:request_id, :ts_utc, :session_date, :requested_by, :reason, :status, :source)"
                ),
                row,
            )
    except Exception as exc:
        return False, f"Could not record kill-switch request: {exc}"
    finally:
        if engine is not None:
            engine.dispose()
    cache.clear()
    return True, f"Kill-switch request {row['request_id']} recorded as PENDING. The trading system's risk process must consume it."
