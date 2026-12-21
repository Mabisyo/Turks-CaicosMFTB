"""Intraday paper-trading session runner.

Runs a PAPER-mode session for the user's ETF list throughout the regular
trading day (``America/New_York`` 09:30-16:00, early closes honoured by the
NYSE calendar):

* waits for the session open (unless ``once=True``),
* polls the configured live market-data vendor (Alpaca by default) for the
  custom symbols, ingesting new 1-minute bars/quotes into the warehouse,
* evaluates the full paper engine (strategy -> C++/Python risk stack ->
  simulated fills -> monitoring) on a non-persistent snapshot each poll,
* performs one final persistent paper run at/after the close so
  ``orders``/``fills``/``paper_days`` and the LIVE gate report are written
  once for the complete session.

Synthetic fallback is explicit and logged. Fallback bars keep
``source='synthetic'`` and therefore never count toward the LIVE gate.
"""

from __future__ import annotations

import logging
import time
from datetime import date, datetime, timedelta, timezone
from typing import Any, Mapping, Sequence

import pandas as pd

from ..data.ingest import (
    DataSourceError,
    MissingCredentialsError,
    ensure_synthetic_universe_data,
    ingest_bars_frame,
)
from ..data.universe import (
    UniverseDataError,
    UniverseError,
    UniversePlan,
    make_fallback_plan,
    resolve_universe_plan,
    synthetic_fallback_enabled,
    validate_custom_universe,
)
from ..monitoring import MonitoringSystem
from ..timeutils import ET, UTC, ExchangeCalendar
from .engine import LIVE_VENDOR_SOURCES, PaperTradingEngine

_LOG = logging.getLogger("etf_system.paper.intraday")


def _as_date(value: Any) -> date | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        return pd.Timestamp(value).date()
    except Exception:
        try:
            return date.fromisoformat(str(value)[:10])
        except Exception:
            return None


def _filter_regular_session(df: pd.DataFrame | None, calendar: ExchangeCalendar) -> pd.DataFrame | None:
    """Keep only bars/quotes whose timestamps fall inside regular sessions."""
    if df is None or df.empty or "ts_utc" not in df.columns:
        return df
    out = df.copy()
    ts = pd.to_datetime(out["ts_utc"], utc=True)
    out["ts_utc"] = ts
    et_dates = ts.dt.tz_convert(ET).dt.date.tolist()
    bounds: dict[date, tuple[pd.Timestamp, pd.Timestamp] | None] = {}
    keep: list[bool] = []
    for d, t in zip(et_dates, ts):
        if d not in bounds:
            if calendar.is_trading_day(d):
                o, c = calendar.session_bounds_utc(d)
                bounds[d] = (pd.Timestamp(o).tz_convert(UTC), pd.Timestamp(c).tz_convert(UTC))
            else:
                bounds[d] = None
        b = bounds[d]
        keep.append(bool(b is not None and b[0] <= t < b[1]))
    return out.loc[keep].reset_index(drop=True)


class IntradayPaperRunner:
    """Poll live data during the session and run PAPER-mode evaluation."""

    def __init__(
        self,
        cfg: Mapping[str, Any],
        warehouse,
        *,
        strategy: str = "legacy",
        strategy_params: Mapping[str, Any] | None = None,
        symbols: Sequence[str] | None = None,
        session_date: date | str | None = None,
        calendar: ExchangeCalendar | None = None,
        now_fn=None,
        sleep_fn=None,
        poll_interval_sec: float | None = None,
        data_source: Any | None = None,
        source_label: str | None = None,
        fetch_data: bool = True,
        once: bool = False,
        write_results: bool = True,
        warmup_bars: int | None = None,
        allow_synthetic_fallback: bool | None = None,
        monitor: MonitoringSystem | None = None,
        send_summaries: bool = True,
    ):
        self.cfg = cfg
        self.warehouse = warehouse
        self.strategy = str(strategy).strip().lower()
        self.strategy_params = dict(strategy_params or {})
        self.requested_symbols = (
            symbols if isinstance(symbols, str)
            else (list(symbols) if symbols is not None else None)
        )
        self.session_date_override = _as_date(session_date)
        self.calendar = calendar or ExchangeCalendar()
        self.now_fn = now_fn or (lambda: datetime.now(tz=UTC))
        self.sleep_fn = sleep_fn or time.sleep
        self.once = bool(once)
        self.fetch_data = bool(fetch_data)
        self.write_results = bool(write_results)
        self.warmup_bars = warmup_bars
        self.allow_synthetic_fallback = allow_synthetic_fallback
        self.send_summaries = bool(send_summaries)
        self.data_source = data_source
        self.source_label = source_label
        self.feed: str | None = None
        self._source_name = "custom" if data_source is not None else ""
        pcfg = cfg.get("paper", {}) or {}
        icfg = pcfg.get("intraday", {}) or {}
        default_interval = icfg.get("poll_interval_sec", pcfg.get("decision_interval_sec", 30))
        self.poll_interval_sec = max(0.0, float(poll_interval_sec if poll_interval_sec is not None else default_interval))
        self.lookback_days = int(icfg.get("lookback_days", 7))
        self.monitor = monitor or MonitoringSystem(
            cfg, warehouse=warehouse, now_fn=self._now_utc, calendar=self.calendar, mode="paper",
        )

    # ------------------------------------------------------------------ helpers
    def _now_utc(self) -> datetime:
        t = self.now_fn()
        if t.tzinfo is None:
            return t.replace(tzinfo=UTC)
        return t.astimezone(UTC)

    def _resolve_plan(self) -> UniversePlan:
        cfg = self.cfg
        plan = resolve_universe_plan(
            cfg, self.requested_symbols, allow_fallback=self.allow_synthetic_fallback,
        )
        if plan.symbols is not None:
            return plan
        raw = ((cfg.get("paper", {}) or {}).get("symbols") or [])
        if not raw:
            raise UniverseError("no ETF symbols configured for paper trading")
        try:
            cu = validate_custom_universe(cfg, raw, source="paper_config")
            return UniversePlan(
                symbols=list(cu.symbols), requested=list(cu.symbols), source="paper_config",
                custom=False, warnings=list(cu.warnings), unlisted=list(cu.unlisted),
            )
        except UniverseError as exc:
            if not synthetic_fallback_enabled(cfg, self.allow_synthetic_fallback):
                raise
            return make_fallback_plan(cfg, reason=f"paper.symbols rejected: {exc}")

    def _build_data_source(self) -> tuple[Any, str, str | None]:
        pcfg = self.cfg.get("paper", {}) or {}
        source_name = str(pcfg.get("data_source", "")).lower()
        self._source_name = source_name
        feed = pcfg.get("feed") or (((self.cfg.get("data", {}) or {}).get("alpaca", {}) or {}).get("feed", "iex"))
        if self.data_source is not None:
            label = self.source_label or f"{source_name or 'vendor'}:{feed}"
            return self.data_source, label, feed
        if source_name == "alpaca":
            from ..data.ingest import AlpacaDataSource

            base_url = (((self.cfg.get("data", {}) or {}).get("alpaca", {}) or {}).get(
                "base_url", "https://data.alpaca.markets"
            ))
            ds = AlpacaDataSource(base_url=base_url)
            return ds, self.source_label or f"alpaca:{feed}", feed
        if source_name == "databento":
            from ..data.ingest import DatabentoDataSource

            dataset = (((self.cfg.get("data", {}) or {}).get("databento", {}) or {}).get(
                "dataset", "EQUS.MINI"
            ))
            ds = DatabentoDataSource(dataset=dataset)
            return ds, self.source_label or "databento", None
        raise UniverseDataError(
            f"paper.data_source={source_name!r} is not a live vendor source; use --no-fetch to replay warehouse bars"
        )

    def _fetch_and_ingest(
        self, symbols: Sequence[str], start: datetime, end: datetime,
    ) -> dict[str, Any]:
        ds = self.data_source
        feed = self.feed
        if feed is not None:
            try:
                raw = ds.fetch_bars(
                    list(symbols), start, end, timeframe="1Min", adjustment="raw", feed=feed,
                )
            except TypeError:
                raw = ds.fetch_bars(list(symbols), start, end, timeframe="1Min", adjustment="raw")
        else:
            raw = ds.fetch_bars(list(symbols), start, end, timeframe="1Min", adjustment="raw")
        raw = _filter_regular_session(raw, self.calendar)

        quotes = None
        if hasattr(ds, "fetch_quotes"):
            try:
                if feed is not None:
                    try:
                        quotes = ds.fetch_quotes(list(symbols), start, end, feed=feed)
                    except TypeError:
                        quotes = ds.fetch_quotes(list(symbols), start, end)
                else:
                    quotes = ds.fetch_quotes(list(symbols), start, end)
                quotes = _filter_regular_session(quotes, self.calendar)
            except Exception as exc:  # quote failure should not hide bar data
                self.monitor.log(
                    "WARNING", "data_feed", f"intraday quote fetch failed: {type(exc).__name__}: {exc}",
                    {"symbols": list(symbols)}, ts=self._now_utc(),
                )
                quotes = None
        if raw is None or raw.empty:
            return {"bars": 0, "quotes": 0 if quotes is None or quotes.empty else int(len(quotes))}
        summary = ingest_bars_frame(
            self.warehouse, self.cfg, raw, source=self.source_label or f"{self._source_name}:{feed or 'feed'}",
            quotes=quotes if quotes is not None and not quotes.empty else None, actions=None,
            # Incremental in-session batches are partial; session data quality is
            # evaluated once from the full warehouse session after the close.
            run_quality=False, parquet=True,
        )
        return summary

    def _run_session_quality(self, symbols: Sequence[str], sess: date) -> dict[str, Any] | None:
        """Evaluate and persist data quality once for the full session."""
        if not symbols:
            return None
        from ..data.quality import DataQualityChecker

        sql = getattr(self.warehouse, "sql", self.warehouse)
        syms = [str(s).upper() for s in symbols]
        placeholders = ",".join(["?"] * len(syms))
        day = sess.isoformat()
        cols = "symbol, ts_utc, session_date, open, high, low, close, volume"
        bars = sql.query_df(
            f"SELECT {cols} FROM bars WHERE is_adjusted = TRUE "
            f"AND session_date = DATE '{day}' AND symbol IN ({placeholders})",
            syms,
        )
        if bars is not None and not bars.empty:
            bars["session_date"] = pd.to_datetime(bars["session_date"]).dt.date
            bars["ts_utc"] = pd.to_datetime(bars["ts_utc"], utc=True)
        quotes = pd.DataFrame()
        try:
            quotes = sql.query_df(
                "SELECT symbol, ts_utc, bid, ask, bid_size, ask_size FROM quotes "
                f"WHERE session_date = DATE '{day}' AND symbol IN ({placeholders})",
                syms,
            )
        except Exception:
            quotes = pd.DataFrame()
        checker = DataQualityChecker.from_config(self.cfg)
        report = checker.check_bars(bars, self.calendar, expected_dates=[sess], symbols=syms)
        if quotes is not None and not quotes.empty:
            qrep = checker.check_quotes(quotes)
            report.issues.extend(qrep.issues)
            report.checked += qrep.checked
        # Replace prior quality rows for these symbols/session so stale failures
        # from an interrupted run cannot block the gate of a clean session.
        try:
            sql.execute(
                f"DELETE FROM data_quality WHERE session_date = DATE '{day}' "
                f"AND symbol IN ({placeholders})",
                syms,
            )
        except Exception:
            pass
        report.save(
            self.warehouse,
            source=self.source_label or f"{self._source_name}:{self.feed or 'feed'}",
            parquet=True,
        )
        return report.summary()

    def _alert(self, message: str, context: Mapping[str, Any] | None = None) -> None:
        _LOG.warning("%s", message)
        self.monitor.log("WARNING", "universe", message, dict(context or {}), ts=self._now_utc())

    # ---------------------------------------------------------------------- run
    def run(self) -> dict[str, Any]:
        cfg = self.cfg
        pcfg = cfg.get("paper", {}) or {}
        icfg = pcfg.get("intraday", {}) or {}
        auto_ingest = bool(((cfg.get("universe", {}) or {}).get("custom", {}) or {}).get(
            "auto_ingest_synthetic", True
        ))

        plan = self._resolve_plan()
        symbols = [str(s).upper() for s in (plan.symbols or [])]
        self.monitor.log(
            "INFO", "universe",
            f"intraday paper universe resolved: source={plan.source} symbols={symbols}",
            {"source": plan.source, "symbols": symbols, "requested": plan.requested},
            ts=self._now_utc(),
        )
        for warning in plan.warnings:
            self.monitor.log("WARNING", "universe", warning, {"symbols": symbols}, ts=self._now_utc())

        now0 = self._now_utc()
        sess = self.session_date_override or self.calendar.session_date(now0)
        if not self.calendar.is_trading_day(sess):
            return {
                "status": "closed", "reason": "not a trading day", "session_date": sess.isoformat(),
                "symbols": symbols, "universe": plan.to_dict(), "polls": 0, "snapshots": [],
                "paper_days": [], "gate": None, "metrics": {}, "run_id": None,
            }
        open_dt = self.calendar.session_open(sess).astimezone(UTC)
        close_dt = self.calendar.session_close(sess).astimezone(UTC)
        open_utc = pd.Timestamp(open_dt).to_pydatetime()
        close_utc = pd.Timestamp(close_dt).to_pydatetime()

        if self.once and now0 < open_utc and self.session_date_override is None:
            return {
                "status": "premarket", "reason": "regular session has not opened",
                "session_date": sess.isoformat(), "symbols": symbols, "universe": plan.to_dict(),
                "polls": 0, "snapshots": [], "paper_days": [], "gate": None, "metrics": {},
                "run_id": None,
            }

        fetch_enabled = bool(self.fetch_data)
        source_name = str(pcfg.get("data_source", "")).lower()
        if fetch_enabled and self.data_source is None and source_name not in LIVE_VENDOR_SOURCES:
            fetch_enabled = False

        def ensure_fallback_data(syms: Sequence[str]) -> None:
            if auto_ingest:
                ensure_synthetic_universe_data(
                    self.warehouse, cfg, syms, start_date=sess, end_date=sess,
                    lookback_days=self.lookback_days,
                )

        def activate_fallback(reason: str) -> None:
            nonlocal plan, symbols, fetch_enabled
            plan = make_fallback_plan(cfg, requested=plan.requested or symbols, reason=reason)
            symbols = [str(s).upper() for s in (plan.symbols or [])]
            fetch_enabled = False
            self.monitor.log(
                "WARNING", "universe", plan.fallback_reason or "synthetic fallback active",
                {"fallback": True, "symbols": symbols, "requested": plan.requested},
                ts=self._now_utc(),
            )
            ensure_fallback_data(symbols)

        if plan.fallback:
            fetch_enabled = False
            self.monitor.log(
                "WARNING", "universe", plan.fallback_reason or "synthetic fallback active",
                {"fallback": True, "symbols": symbols, "requested": plan.requested},
                ts=self._now_utc(),
            )
            ensure_fallback_data(symbols)

        if fetch_enabled:
            try:
                self.data_source, label, feed = self._build_data_source()
                self.source_label = label
                self.feed = feed
            except Exception as exc:
                if plan.custom and synthetic_fallback_enabled(cfg, self.allow_synthetic_fallback):
                    activate_fallback(
                        f"custom ETF live data source unavailable: {type(exc).__name__}: {exc}"
                    )
                else:
                    raise

        # Offline / warehouse replay: if the custom list has no session data,
        # apply the explicit synthetic fallback instead of failing silently.
        if not fetch_enabled and plan.custom:
            try:
                sql = getattr(self.warehouse, "sql", self.warehouse)
                df = sql.query_df(
                    "SELECT DISTINCT symbol FROM bars WHERE is_adjusted = TRUE "
                    f"AND session_date = DATE '{sess.isoformat()}'"
                )
                present = set(df["symbol"].astype(str).str.upper()) if df is not None and not df.empty else set()
                missing = [s for s in symbols if s not in present]
                if missing:
                    raise UniverseDataError(
                        "no session bars for requested ETF symbol(s): " + ", ".join(missing)
                    )
            except UniverseDataError as exc:
                if synthetic_fallback_enabled(cfg, self.allow_synthetic_fallback):
                    activate_fallback(f"custom ETF data loading failed: {exc}")
                else:
                    raise

        max_errors = int(icfg.get("max_consecutive_fetch_errors", 5))
        max_polls = int(icfg.get("max_polls", 20000))
        polls = 0
        snapshots: list[dict[str, Any]] = []
        final_out: dict[str, Any] | None = None
        fetched_any = False
        last_fetch_end: datetime | None = None
        fetch_errors = 0
        status = "completed"
        error_msg: str | None = None
        self.monitor.log(
            "INFO", "paper",
            f"intraday paper run starting: strategy={self.strategy} session={sess} symbols={symbols} "
            f"fetch={fetch_enabled}",
            {"session_date": sess.isoformat(), "symbols": symbols, "fetch": fetch_enabled},
            ts=self._now_utc(),
        )

        while True:
            now = self._now_utc()
            if not self.once and now < open_utc:
                wait = max(0.0, min(self.poll_interval_sec or 1.0, (open_utc - now).total_seconds()))
                if wait <= 0:
                    wait = 0.001
                self.sleep_fn(wait)
                continue
            if now >= close_utc or self.once:
                end_target = close_utc if not self.once else min(max(now, open_utc), close_utc)
            else:
                end_target = min(now, close_utc)

            if fetch_enabled and end_target > (open_utc - timedelta(days=self.lookback_days)):
                fetch_start = (
                    open_utc - timedelta(days=self.lookback_days)
                    if last_fetch_end is None
                    else last_fetch_end - timedelta(minutes=1)
                )
                if fetch_start < end_target:
                    try:
                        res = self._fetch_and_ingest(symbols, fetch_start, end_target)
                        last_fetch_end = end_target
                        fetch_errors = 0
                        if int(res.get("bars") or 0) > 0 or int(res.get("quotes") or 0) > 0:
                            fetched_any = True
                    except Exception as exc:
                        fetch_errors += 1
                        message = f"intraday data fetch failed: {type(exc).__name__}: {exc}"
                        self.monitor.log(
                            "WARNING", "data_feed", message,
                            {"symbols": symbols, "error_count": fetch_errors}, ts=self._now_utc(),
                        )
                        if (
                            plan.custom and not fetched_any and fetch_errors == 1
                            and synthetic_fallback_enabled(cfg, self.allow_synthetic_fallback)
                        ):
                            activate_fallback(f"custom ETF live data loading failed: {message}")
                            last_fetch_end = None
                        elif fetch_errors >= max_errors:
                            status = "error"
                            error_msg = message
                            break

            polls += 1
            at_close = bool((not self.once) and (self._now_utc() >= close_utc or now >= close_utc))
            persist = bool(at_close or self.once)
            if persist and fetch_enabled:
                try:
                    self._run_session_quality(symbols, sess)
                except Exception as exc:  # quality failure must be visible, not fatal
                    self.monitor.log(
                        "WARNING", "data_quality",
                        f"intraday session quality check failed: {type(exc).__name__}: {exc}",
                        {"session_date": sess.isoformat(), "symbols": symbols}, ts=self._now_utc(),
                    )

            def _paper_run() -> dict[str, Any]:
                eng = PaperTradingEngine(
                    cfg, self.warehouse, strategy=self.strategy, strategy_params=self.strategy_params,
                    symbols=symbols, start_date=sess, end_date=sess, calendar=self.calendar,
                    now_fn=self._now_utc, monitor=self.monitor, warmup_bars=self.warmup_bars,
                    write_results=bool(self.write_results and persist),
                    run_id=None,
                    send_summaries=bool(self.send_summaries and at_close),
                    allow_synthetic_fallback=False,
                    universe_plan=plan,
                    write_paper_days=persist,
                    evaluate_gate=persist,
                )
                return eng.run()

            out: dict[str, Any] | None = None
            try:
                out = _paper_run()
            except UniverseDataError as exc:
                if plan.custom and synthetic_fallback_enabled(cfg, self.allow_synthetic_fallback):
                    activate_fallback(f"custom ETF data loading failed: {exc}")
                    try:
                        out = _paper_run()
                    except Exception as exc2:
                        if persist:
                            status, error_msg = "error", f"{type(exc2).__name__}: {exc2}"
                            break
                        out = None
                elif persist:
                    status, error_msg = "error", f"{type(exc).__name__}: {exc}"
                    break
            except Exception as exc:
                if persist:
                    status, error_msg = "error", f"{type(exc).__name__}: {exc}"
                    break
                self.monitor.log(
                    "WARNING", "paper_engine", f"intraday snapshot skipped: {type(exc).__name__}: {exc}",
                    {"session_date": sess.isoformat()}, ts=self._now_utc(),
                )
                snapshots.append({"ts_utc": self._now_utc().isoformat(), "error": f"{type(exc).__name__}: {exc}"})
                out = None

            if out is not None:
                day_rows = out.get("paper_days") or []
                last_day = day_rows[-1] if day_rows else {}
                snapshots.append({
                    "ts_utc": self._now_utc().isoformat(),
                    "session_date": sess.isoformat(),
                    "bars_seen": last_day.get("bars_seen"),
                    "complete_fraction": last_day.get("complete_fraction"),
                    "equity": last_day.get("end_equity"),
                    "net_pnl": last_day.get("net_pnl"),
                    "signals": last_day.get("signals"),
                    "orders": last_day.get("orders"),
                    "fills": last_day.get("fills"),
                    "risk_breaches": last_day.get("risk_breaches"),
                })
                if persist:
                    final_out = out

            if persist:
                break
            now2 = self._now_utc()
            sleep_sec = min(self.poll_interval_sec or 0.0, max(0.0, (close_utc - now2).total_seconds()))
            if sleep_sec <= 0:
                # if the clock is not advancing, force a small sleep through the hook
                self.sleep_fn(0.001)
            else:
                self.sleep_fn(sleep_sec)
            if polls >= max_polls:
                status = "timeout"
                error_msg = f"exceeded max_polls={max_polls} before session close"
                break

        if status == "error":
            self.monitor.log("ERROR", "paper", error_msg or "intraday paper run failed", {}, ts=self._now_utc())
        self.monitor.log(
            "INFO", "paper",
            f"intraday paper run finished: status={status} session={sess} polls={polls}",
            {"status": status, "session_date": sess.isoformat(), "polls": polls}, ts=self._now_utc(),
        )
        return {
            "status": status,
            "error": error_msg,
            "mode": "paper",
            "strategy": self.strategy,
            "session_date": sess.isoformat(),
            "symbols": symbols,
            "universe": plan.to_dict(),
            "fetch_enabled": bool(fetch_enabled),
            "fetched_data": bool(fetched_any),
            "polls": polls,
            "snapshots": snapshots,
            "last_snapshot": snapshots[-1] if snapshots else None,
            "run_id": (final_out or {}).get("run_id"),
            "paper_days": (final_out or {}).get("paper_days") or [],
            "gate": (final_out or {}).get("gate"),
            "metrics": (final_out or {}).get("metrics") or {},
        }


__all__ = ["IntradayPaperRunner"]
