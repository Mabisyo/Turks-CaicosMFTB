"""Scheduled high-impact macro event calendar and entry blackout windows."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import pandas as pd
import yaml

from .config import PROJECT_ROOT
from .timeutils import ET, UTC


@dataclass(frozen=True)
class ScheduledEvent:
    ts_utc: datetime
    event_type: str
    importance: str = "high"
    name: str = ""


class EventCalendar:
    """Point-in-time event calendar. Blackout windows are [ts - pre, ts + post]."""

    def __init__(self, events: Iterable[ScheduledEvent]):
        self.events: list[ScheduledEvent] = sorted(events, key=lambda e: e.ts_utc)

    @classmethod
    def from_yaml(cls, path: Path | str) -> "EventCalendar":
        path = Path(path)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        if not path.exists():
            return cls([])
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        events: list[ScheduledEvent] = []
        for e in data.get("events", []):
            ts = e["ts"]
            if isinstance(ts, str):
                # Event times are exchange-local (America/New_York) unless tz given.
                ts_dt = datetime.fromisoformat(ts)
                ts_dt = ts_dt.replace(tzinfo=ET) if ts_dt.tzinfo is None else ts_dt
            else:
                ts_dt = pd.Timestamp(ts).to_pydatetime()
                if ts_dt.tzinfo is None:
                    ts_dt = ts_dt.replace(tzinfo=ET)
            events.append(
                ScheduledEvent(
                    ts_utc=ts_dt.astimezone(UTC),
                    event_type=str(e.get("type", "OTHER")),
                    importance=str(e.get("importance", "high")),
                    name=str(e.get("name", "")),
                )
            )
        return cls(events)

    @classmethod
    def from_frame(cls, df: pd.DataFrame) -> "EventCalendar":
        events: list[ScheduledEvent] = []
        if df is None or df.empty:
            return cls([])
        for r in df.itertuples(index=False):
            ts = pd.Timestamp(r.event_ts_utc)
            ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
            events.append(ScheduledEvent(ts.to_pydatetime(), str(r.event_type), str(r.importance), str(r.name)))
        return cls(events)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            [{"event_ts_utc": e.ts_utc, "event_type": e.event_type, "importance": e.importance, "name": e.name}
             for e in self.events],
            columns=["event_ts_utc", "event_type", "importance", "name"],
        )

    def events_on(self, d: date) -> list[ScheduledEvent]:
        return [e for e in self.events if e.ts_utc.astimezone(ET).date() == d]

    def next_event(self, ts_utc: datetime) -> ScheduledEvent | None:
        ts = _utc(ts_utc)
        for e in self.events:
            if e.ts_utc >= ts:
                return e
        return None

    def in_blackout(
        self,
        ts_utc: datetime,
        pre_minutes: float = 15.0,
        post_minutes: float = 30.0,
        *,
        high_impact_only: bool = True,
    ) -> ScheduledEvent | None:
        """Return the event whose blackout window contains ``ts_utc``, else None."""
        ts = _utc(ts_utc)
        pre = timedelta(minutes=pre_minutes)
        post = timedelta(minutes=post_minutes)
        for e in self.events:
            if high_impact_only and e.importance != "high":
                continue
            if e.ts_utc - pre <= ts <= e.ts_utc + post:
                return e
            if e.ts_utc - pre > ts:
                break
        return None

    def blackout_mask(self, timestamps: Sequence[datetime], pre_minutes: float, post_minutes: float,
                      *, high_impact_only: bool = True) -> list[bool]:
        return [self.in_blackout(t, pre_minutes, post_minutes, high_impact_only=high_impact_only) is not None
                for t in timestamps]


def _utc(ts: datetime) -> datetime:
    if ts.tzinfo is None:
        return ts.replace(tzinfo=UTC)
    return ts.astimezone(UTC)


def event_blackout_mask(timestamps: pd.Series | Sequence[datetime], events: EventCalendar, pre_min: float,
                        post_min: float) -> pd.Series:
    """Vectorised helper returning a boolean Series aligned with ``timestamps``."""
    s = pd.to_datetime(pd.Series(timestamps), utc=True)
    mask = pd.Series(False, index=s.index)
    pre = pd.Timedelta(minutes=pre_min)
    post = pd.Timedelta(minutes=post_min)
    for e in events.events:
        if e.importance != "high":
            continue
        et = pd.Timestamp(e.ts_utc)
        mask |= (s >= et - pre) & (s <= et + post)
    return mask
