"""Monitoring: batched trade alerts, summaries, stagnation/decay checks, SQL logs.

Everything the monitor sends is also written to SQL (``alerts``, ``logs``,
``heartbeats``, ``system_state``) so hourly/EOD reports can be regenerated.
Channel delivery failures are never silent: the ``alerts`` row records
``sent=False`` and the error.
"""

from __future__ import annotations

import json
import time
from collections import deque
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from ..config import PROJECT_ROOT, get_path
from ..data.store import new_id
from ..timeutils import ET, ExchangeCalendar
from .channels import Channel, ChannelResult, build_channels, dispatch

UTC = timezone.utc


def _utc(ts: datetime | pd.Timestamp | None = None, now_fn: Callable[[], datetime] | None = None) -> datetime:
    if ts is None:
        now = now_fn() if now_fn is not None else datetime.now(tz=UTC)
    else:
        now = ts.to_pydatetime() if isinstance(ts, pd.Timestamp) else ts
    return now.replace(tzinfo=UTC) if now.tzinfo is None else now.astimezone(UTC)


def _sql(warehouse):
    return getattr(warehouse, "sql", warehouse)


class MonitoringSystem:
    def __init__(
        self,
        cfg: Mapping[str, Any],
        *,
        warehouse: Any | None = None,
        channels: Sequence[Channel] | None = None,
        now_fn: Callable[[], datetime] | None = None,
        calendar: ExchangeCalendar | None = None,
        mode: str = "paper",
        post=None,
        smtp_factory=None,
        console_sink: list[str] | None = None,
    ):
        self.cfg = cfg
        self.warehouse = warehouse
        self.now_fn = now_fn
        self.calendar = calendar or ExchangeCalendar()
        self.mode = str(mode).lower()
        if channels is None:
            channels = build_channels(cfg, post=post, smtp_factory=smtp_factory, console_sink=console_sink)
        self.channels: list[Channel] = list(channels)
        self.mcfg = dict(cfg.get("monitoring", {}) or {})
        self.alerts_cfg = dict(self.mcfg.get("alerts", {}) or {})
        self.batch_cfg = dict(self.mcfg.get("batching", {}) or {})
        self.rate_cfg = dict(self.mcfg.get("rate_limit", {}) or {})
        self.reports_cfg = dict(self.mcfg.get("reports", {}) or {})
        self.stag_cfg = dict(self.mcfg.get("stagnation", {}) or {})
        self.decay_cfg = dict(self.mcfg.get("performance_decay", {}) or {})

        self._trade_batch: list[dict[str, Any]] = []
        self._batch_first_ts: datetime | None = None
        self._last_sent_by_key: dict[str, float] = {}
        self.sent_alerts: list[dict[str, Any]] = []
        self.last_signal_ts: datetime | None = None
        self.last_trade_ts: datetime | None = None
        self.last_data_ts: datetime | None = None
        self.trade_pnls: deque[float] = deque(maxlen=max(1, int(self.decay_cfg.get("window_trades", 20))))

    # ------------------------------------------------------------------- SQL
    def _sql_write(self, table: str, rec: Mapping[str, Any]) -> None:
        if self.warehouse is None:
            return
        try:
            _sql(self.warehouse).upsert_df(table, pd.DataFrame([dict(rec)]))
        except Exception:  # pragma: no cover - logging must never break trading
            pass

    def log(self, level: str, component: str, message: str, context: Mapping[str, Any] | None = None,
            ts: datetime | pd.Timestamp | None = None) -> dict[str, Any]:
        t = _utc(ts, self.now_fn)
        rec = {
            "log_id": new_id("LOG"), "ts_utc": t, "level": str(level).upper(), "component": component,
            "message": message, "context_json": json.dumps(dict(context or {}), default=str, sort_keys=True),
            "mode": self.mode,
        }
        self._sql_write("logs", rec)
        return rec

    def heartbeat(self, component: str, status: str = "ok", details: Mapping[str, Any] | None = None,
                  ts: datetime | pd.Timestamp | None = None) -> dict[str, Any]:
        t = _utc(ts, self.now_fn)
        rec = {
            "component": component, "ts_utc": t, "status": status,
            "details_json": json.dumps(dict(details or {}), default=str, sort_keys=True),
        }
        self._sql_write("heartbeats", rec)
        try:
            if self.warehouse is not None:
                df = pd.DataFrame([{
                    "key": f"heartbeat:{component}",
                    "value": json.dumps({"status": status, "ts": t.isoformat(), **dict(details or {})}, default=str),
                    "updated_at": t,
                }])
                _sql(self.warehouse).upsert_df("system_state", df)
        except Exception:  # pragma: no cover
            pass
        return rec

    # --------------------------------------------------------------- alerts
    def _category_enabled(self, category: str) -> bool:
        if category in ("hourly_summary", "eod_summary", "summary"):
            return True
        key = {
            "error": "errors", "disconnect": "disconnects", "halt": "halts",
            "risk_limit": "risk_limit_hits", "kill_switch": "kill_switch", "trade": "trades",
            "stagnation": "stagnation", "performance_decay": "performance_decay",
        }.get(category, category)
        if key in self.alerts_cfg:
            return bool(self.alerts_cfg[key])
        return True

    def send_alert(self, severity: str, category: str, message: str, *,
                   ts: datetime | pd.Timestamp | None = None, key: str | None = None,
                   force: bool = False, dedupe: bool = True) -> dict[str, Any] | None:
        """Send a single alert (first working channel) and log it to SQL."""
        if not self._category_enabled(category):
            return None
        t = _utc(ts, self.now_fn)
        dedupe_key = key or f"{category}:{message}"
        min_gap = float(self.rate_cfg.get("min_seconds_between_identical", 60.0))
        if dedupe and not force:
            last = self._last_sent_by_key.get(dedupe_key)
            if last is not None and t.timestamp() - last < min_gap:
                return None
        subject = f"[{str(severity).upper()}] {category} {self.mode}"
        sent, channel, error = dispatch(self.channels, subject, message)
        rec = {
            "alert_id": new_id("ALT"), "ts_utc": t, "channel": channel, "severity": str(severity).lower(),
            "category": category, "message": message, "sent": bool(sent), "error": error or None,
            "mode": self.mode,
        }
        self.sent_alerts.append(rec)
        self._last_sent_by_key[dedupe_key] = t.timestamp()
        self._sql_write("alerts", rec)
        return rec

    # ------------------------------------------------------------ trade batch
    def on_trade(self, trade: Mapping[str, Any], ts: datetime | pd.Timestamp | None = None) -> dict[str, Any] | None:
        """Queue a trade observation; flush per count or age thresholds."""
        t = _utc(ts, self.now_fn)
        rec = dict(trade)
        rec["ts"] = t
        if self._batch_first_ts is None:
            self._batch_first_ts = t
        self._trade_batch.append(rec)
        self.last_trade_ts = t
        self.last_signal_ts = t
        self.last_data_ts = t
        if "pnl" in rec and rec["pnl"] is not None:
            try:
                self.record_trade_pnl(float(rec["pnl"]), ts=t)
            except Exception:
                pass
        flush_count = int(self.batch_cfg.get("trade_flush_count", 5) or 5)
        flush_sec = float(self.batch_cfg.get("trade_flush_seconds", 60.0) or 60.0)
        if len(self._trade_batch) >= max(1, flush_count) or (
            self._batch_first_ts is not None and (t - self._batch_first_ts).total_seconds() >= flush_sec
        ):
            return self.flush_trades(now=t)
        return None

    def flush_trades(self, *, now: datetime | pd.Timestamp | None = None, force: bool = True) -> dict[str, Any] | None:
        """Send the queued trades as one batched alert (respecting max_batch_size)."""
        if not self._trade_batch:
            return None
        t = _utc(now, self.now_fn)
        if not force and self._batch_first_ts is not None:
            flush_sec = float(self.batch_cfg.get("trade_flush_seconds", 60.0) or 60.0)
            if (t - self._batch_first_ts).total_seconds() < flush_sec:
                return None
        max_batch = max(1, int(self.batch_cfg.get("max_batch_size", 20) or 20))
        batch = self._trade_batch
        self._trade_batch = []
        self._batch_first_ts = None
        last_rec = None
        for i in range(0, len(batch), max_batch):
            chunk = batch[i:i + max_batch]
            lines = []
            for tr in chunk:
                sym = tr.get("symbol", "")
                side = tr.get("side", "")
                qty = tr.get("qty", "")
                price = tr.get("price", "")
                pnl = tr.get("pnl")
                extra = f" pnl={float(pnl):+.2f}" if pnl is not None else ""
                lines.append(f"{sym} {side} {qty} @ {price}{extra}")
            text = f"{len(chunk)} trade(s):\n" + "\n".join(lines)
            last_rec = self.send_alert("info", "trade", text, ts=t, force=True, dedupe=False)
        return last_rec

    def flush(self, now: datetime | pd.Timestamp | None = None) -> dict[str, Any] | None:
        return self.flush_trades(now=now, force=True)

    # --------------------------------------------------------------- summaries
    def _summaries_dir(self) -> Path:
        raw = str(self.reports_cfg.get("output_dir", "reports/summaries"))
        norm = raw.replace("\\", "/").rstrip("/")
        if norm == "reports" or norm.startswith("reports/"):
            return get_path(self.cfg, "reports_dir") / norm[len("reports/"):] if len(norm) > len("reports") else get_path(self.cfg, "reports_dir")
        p = Path(raw)
        return p if p.is_absolute() else PROJECT_ROOT / p

    def _default_stats(self, start: datetime, end: datetime) -> dict[str, Any]:
        """Aggregate stats from SQL for the window ``[start, end]``."""
        stats: dict[str, Any] = {"signals": 0, "orders": 0, "fills": 0, "risk_events": 0, "net_pnl": 0.0,
                                 "equity": None, "gross_exposure": None, "positions": 0}
        if self.warehouse is None:
            return stats
        sql = _sql(self.warehouse)
        try:
            def count(table: str, col: str = "ts_utc") -> int:
                try:
                    v = sql.query_one(
                        f'SELECT COUNT(*) FROM "{table}" WHERE {col} >= ? AND {col} <= ? AND mode = ?',
                        [start, end, self.mode],
                    )
                    return int(v or 0)
                except Exception:
                    return 0
            stats["orders"] = count("orders")
            stats["fills"] = count("fills")
            stats["risk_events"] = count("risk_events")
            try:
                v = sql.query_one("SELECT COUNT(*) FROM signals WHERE ts_utc >= ? AND ts_utc <= ? AND mode = ?",
                                  [start, end, self.mode])
                stats["signals"] = int(v or 0)
            except Exception:
                pass
            try:
                df = sql.query_df(
                    "SELECT symbol, realized_pnl, unrealized_pnl, net_pnl, equity, gross_exposure FROM pnl "
                    "WHERE ts_utc >= ? AND ts_utc <= ? AND mode = ? ORDER BY ts_utc DESC LIMIT 1",
                    [start, end, self.mode],
                )
                if not df.empty:
                    r = df.iloc[0]
                    stats["net_pnl"] = float(r.get("net_pnl") or 0.0)
                    stats["equity"] = float(r.get("equity")) if r.get("equity") is not None else None
                    stats["gross_exposure"] = float(r.get("gross_exposure") or 0.0)
            except Exception:
                pass
            try:
                v = sql.query_one("SELECT COUNT(*) FROM positions WHERE as_of_ts >= ? AND as_of_ts <= ? AND mode = ?",
                                  [start, end, self.mode])
                stats["positions"] = int(v or 0)
            except Exception:
                pass
        except Exception:  # pragma: no cover - stats are best effort
            pass
        return stats

    def _write_summary_file(self, kind: str, t: datetime, text: str) -> Path:
        d = self._summaries_dir()
        d.mkdir(parents=True, exist_ok=True)
        name = f"{kind}-{t.astimezone(ET).strftime('%Y-%m-%d-%H%M')}.md"
        path = d / name
        path.write_text(f"# {kind} summary {t.isoformat()}\n\n{text}\n", encoding="utf-8")
        return path

    def hourly_summary(self, ts: datetime | pd.Timestamp | None = None,
                       stats: Mapping[str, Any] | None = None) -> dict[str, Any] | None:
        t = _utc(ts, self.now_fn)
        if stats is None:
            stats = self._default_stats(t - timedelta(hours=1), t)
        text = (
            f"Hourly summary ({self.mode}) as of {t.isoformat()}\n"
            f"signals={stats.get('signals', 0)} orders={stats.get('orders', 0)} fills={stats.get('fills', 0)} "
            f"risk_events={stats.get('risk_events', 0)} positions={stats.get('positions', 0)}\n"
            f"net_pnl={stats.get('net_pnl', 0.0):+.2f} equity={stats.get('equity')} "
            f"gross_exposure={stats.get('gross_exposure', 0.0):.2f}"
        ).replace("equity=None", "equity=n/a")
        if self.reports_cfg.get("hourly", True):
            path = self._write_summary_file("hourly", t, text)
            rec = self.send_alert("info", "hourly_summary", text, ts=t, force=True, dedupe=False)
            if rec is not None:
                rec["report_path"] = str(path)
            return rec
        return None

    def eod_summary(self, ts: datetime | pd.Timestamp | None = None,
                    stats: Mapping[str, Any] | None = None) -> dict[str, Any] | None:
        t = _utc(ts, self.now_fn)
        if stats is None:
            sess_date = self.calendar.session_date(t)
            o_utc = self.calendar.session_open(sess_date).astimezone(UTC)
            c_utc = self.calendar.session_close(sess_date).astimezone(UTC)
            stats = self._default_stats(o_utc, c_utc)
        text = (
            f"End-of-day summary {self.calendar.session_date(t)} ({self.mode})\n"
            f"signals={stats.get('signals', 0)} orders={stats.get('orders', 0)} fills={stats.get('fills', 0)} "
            f"risk_events={stats.get('risk_events', 0)}\n"
            f"net_pnl={stats.get('net_pnl', 0.0):+.2f} equity={stats.get('equity')} "
            f"gross_exposure={stats.get('gross_exposure', 0.0):.2f}"
        ).replace("equity=None", "equity=n/a")
        if self.reports_cfg.get("end_of_day", True):
            path = self._write_summary_file("eod", t, text)
            rec = self.send_alert("info", "eod_summary", text, ts=t, force=True, dedupe=False)
            if rec is not None:
                rec["report_path"] = str(path)
            return rec
        return None

    # ------------------------------------------------------ stagnation / decay
    def note_signal(self, ts: datetime | pd.Timestamp | None = None) -> None:
        self.last_signal_ts = _utc(ts, self.now_fn)

    def note_data(self, ts: datetime | pd.Timestamp | None = None) -> None:
        self.last_data_ts = _utc(ts, self.now_fn)

    def check_stagnation(self, now_ts: datetime | pd.Timestamp | None = None, *,
                         session_open: bool = True) -> dict[str, Any] | None:
        """Alert on no signals/trades for too long (session trading minutes) or stale data."""
        if not session_open:
            return None
        t = _utc(now_ts, self.now_fn)
        now_s = t.timestamp()
        stale_sec = float(self.stag_cfg.get("stale_data_sec", 30.0))
        if self.last_data_ts is not None and now_s - self.last_data_ts.timestamp() > stale_sec:
            return self.send_alert(
                "warning", "stagnation",
                f"STALE_DATA age={now_s - self.last_data_ts.timestamp():.1f}s > {stale_sec:.1f}s",
                ts=t, key="stagnation:stale_data",
            )
        no_sig = float(self.stag_cfg.get("no_signals_minutes", 60.0))
        if self.last_signal_ts is not None and (now_s - self.last_signal_ts.timestamp()) / 60.0 > no_sig:
            mins = (now_s - self.last_signal_ts.timestamp()) / 60.0
            return self.send_alert(
                "warning", "stagnation", f"NO_SIGNALS for {mins:.1f} minutes (limit {no_sig:.0f}m)",
                ts=t, key="stagnation:no_signals",
            )
        no_tr = float(self.stag_cfg.get("no_trades_minutes", 120.0))
        if self.last_trade_ts is not None and (now_s - self.last_trade_ts.timestamp()) / 60.0 > no_tr:
            mins = (now_s - self.last_trade_ts.timestamp()) / 60.0
            return self.send_alert(
                "warning", "stagnation", f"NO_TRADES for {mins:.1f} minutes (limit {no_tr:.0f}m)",
                ts=t, key="stagnation:no_trades",
            )
        return None

    def record_trade_pnl(self, pnl: float, ts: datetime | pd.Timestamp | None = None) -> None:
        if pnl is not None and np.isfinite(pnl):
            self.trade_pnls.append(float(pnl))

    def _expectation(self, expectation: Mapping[str, Any] | None) -> dict[str, Any] | None:
        if expectation is not None:
            return dict(expectation)
        raw = str(self.decay_cfg.get("backtest_expectation_file", "reports/backtest_expectation.json"))
        if raw.replace("\\", "/").startswith("reports/"):
            path = get_path(self.cfg, "reports_dir") / raw.replace("\\", "/")[len("reports/"):]
        else:
            p = Path(raw)
            path = p if p.is_absolute() else PROJECT_ROOT / p
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None

    def check_performance_decay(self, expectation: Mapping[str, Any] | None = None,
                                ts: datetime | pd.Timestamp | None = None) -> dict[str, Any] | None:
        """Compare rolling live/paper trade P&L to backtest expectation."""
        exp = self._expectation(expectation)
        if not exp:
            return None
        min_trades = int(self.decay_cfg.get("min_trades", 20))
        if len(self.trade_pnls) < min_trades:
            return None
        t = _utc(ts, self.now_fn)
        realized = float(sum(self.trade_pnls))
        exp_trade = exp.get("expected_pnl_per_trade", exp.get("mean_trade_pnl"))
        if exp_trade is None and exp.get("expected_total_pnl") is not None and exp.get("expected_trades"):
            exp_trade = float(exp["expected_total_pnl"]) / float(exp["expected_trades"])
        ratio = float(self.decay_cfg.get("min_pnl_ratio_vs_backtest", 0.25))
        if exp_trade is not None and float(exp_trade) > 0:
            expected = float(exp_trade) * len(self.trade_pnls)
            if realized < ratio * expected:
                return self.send_alert(
                    "warning", "performance_decay",
                    f"PERFORMANCE_DECAY realized ${realized:+.2f} over {len(self.trade_pnls)} trades "
                    f"< {ratio:.0%} of backtest expectation ${expected:+.2f}",
                    ts=t, key="performance_decay:pnl",
                )
        # drawdown vs backtest expectation
        if "expected_max_drawdown" in exp and exp["expected_max_drawdown"]:
            eq = 0.0
            peak = 0.0
            dd = 0.0
            for p in self.trade_pnls:
                eq += p
                peak = max(peak, eq)
                dd = max(dd, peak - eq)
            mult = float(self.decay_cfg.get("max_drawdown_vs_backtest", 2.0))
            if dd > mult * float(exp["expected_max_drawdown"]):
                return self.send_alert(
                    "warning", "performance_decay",
                    f"DRAWDOWN_DECAY rolling drawdown ${dd:,.2f} > {mult:.1f}x backtest "
                    f"expectation ${float(exp['expected_max_drawdown']):,.2f}",
                    ts=t, key="performance_decay:dd",
                )
        return None


__all__ = ["MonitoringSystem"]
