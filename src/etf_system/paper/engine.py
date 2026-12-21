"""Paper-trading engine: live-data bar sessions with the full risk stack.

``PaperTradingEngine`` runs the configured strategy over a range of sessions
using the *same* event-driven loop as the backtester, but in ``paper`` mode
with:

* a ``RiskController`` (loss limits -> flatten & halt until manual reset,
  stress throttle, kill-switch state synced to the C++ ``RiskEngine``),
* ``MonitoringSystem`` heartbeats/logs/alerts and batched trade summaries,
* per-session ``paper_days`` rows (completeness, provenance, fills, risk
  breaches, drawdown) used by the LIVE gate.

Only sessions whose bars come from the configured live vendor source
(``paper.data_source``, e.g. ``alpaca``) and whose regular session is complete
count toward the gate.  Synthetic or CSV bars are recorded but never count.
"""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from ..backtest.engine import BacktestEngine, load_backtest_inputs
from ..config import get_path
from ..data.ingest import ensure_synthetic_universe_data
from ..data.store import new_id, utc_now
from ..data.universe import (
    UniverseDataError,
    UniversePlan,
    make_fallback_plan,
    resolve_universe_plan,
    synthetic_fallback_enabled,
    validate_custom_universe,
)
from ..monitoring import MonitoringSystem
from ..risk import ModeError, RiskController, config_mode
from ..timeutils import ExchangeCalendar
from .gate import evaluate_paper_gate

UTC = timezone.utc
LIVE_VENDOR_SOURCES = {"alpaca", "databento"}
LIVE_COMPONENTS = ("data_feed", "strategy", "risk", "execution", "monitoring", "paper_engine")


def _as_date(v: Any) -> date | None:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    try:
        return pd.Timestamp(v).date()
    except Exception:
        try:
            return date.fromisoformat(str(v)[:10])
        except Exception:
            return None


class PaperTradingEngine:
    def __init__(
        self,
        cfg: Mapping[str, Any],
        warehouse,
        *,
        strategy: str = "legacy",
        strategy_params: Mapping[str, Any] | None = None,
        symbols: Sequence[str] | None = None,
        start_date: date | str | None = None,
        end_date: date | str | None = None,
        calendar: ExchangeCalendar | None = None,
        now_fn=None,
        monitor: MonitoringSystem | None = None,
        write_results: bool = True,
        warmup_bars: int | None = None,
        run_id: str | None = None,
        send_summaries: bool = True,
        allow_synthetic_fallback: bool | None = None,
        universe_plan: UniversePlan | Mapping[str, Any] | None = None,
        write_paper_days: bool = True,
        evaluate_gate: bool = True,
    ):
        self.cfg = cfg
        self.warehouse = warehouse
        self.strategy = str(strategy).strip().lower()
        self.strategy_params = dict(strategy_params or {})
        self.start_date = start_date
        self.end_date = end_date
        self.calendar = calendar or ExchangeCalendar()
        self.now_fn = now_fn
        self.write_results = bool(write_results)
        self.warmup_bars = warmup_bars
        self.run_id = run_id
        self.send_summaries = bool(send_summaries)
        self.allow_synthetic_fallback = allow_synthetic_fallback
        self.write_paper_days = bool(write_paper_days)
        self.evaluate_gate = bool(evaluate_gate)
        self._pre_resolved_plan = universe_plan
        pcfg = cfg.get("paper", {}) or {}
        self.requested_symbols = (
            symbols if isinstance(symbols, str)
            else (list(symbols) if symbols is not None else None)
        )
        self.default_symbols = [str(s).strip().upper() for s in (pcfg.get("symbols") or []) if str(s).strip()]
        if self.requested_symbols is None:
            req_list = list(self.default_symbols)
        elif isinstance(self.requested_symbols, str):
            req_list = [
                t.strip().upper()
                for t in self.requested_symbols.replace(",", " ").split()
                if t.strip()
            ]
        else:
            req_list = [str(s).strip().upper() for s in self.requested_symbols if str(s).strip()]
        self.symbols = req_list or None
        self.monitor = monitor or MonitoringSystem(
            cfg, warehouse=warehouse, now_fn=now_fn, calendar=self.calendar, mode="paper",
        )

    def _resolve_plan(self) -> tuple[UniversePlan, list[str]]:
        """Resolve the universe, preserving an explicitly pre-resolved plan."""
        if self._pre_resolved_plan is not None:
            if isinstance(self._pre_resolved_plan, UniversePlan):
                plan = self._pre_resolved_plan
            else:
                d = dict(self._pre_resolved_plan)
                plan = UniversePlan(
                    symbols=list(d.get("symbols") or []),
                    requested=list(d.get("requested") or []),
                    source=str(d.get("source") or "custom"),
                    custom=bool(d.get("custom", False)),
                    fallback=bool(d.get("fallback", False)),
                    fallback_reason=d.get("fallback_reason"),
                    warnings=list(d.get("warnings") or []),
                    unlisted=list(d.get("unlisted") or []),
                    requires_all_symbols=bool(d.get("requires_all_symbols", False)),
                )
            syms = list(plan.symbols) if plan.symbols else list(self.default_symbols)
            return plan, [str(s).upper() for s in syms]
        plan = resolve_universe_plan(
            self.cfg, self.requested_symbols, allow_fallback=self.allow_synthetic_fallback,
        )
        if plan.symbols is not None:
            return plan, [str(s).upper() for s in plan.symbols]
        if self.default_symbols:
            dcu = validate_custom_universe(self.cfg, self.default_symbols, source="paper_config")
            return UniversePlan(
                symbols=list(dcu.symbols), requested=list(dcu.symbols),
                source="paper_config", custom=False, warnings=list(dcu.warnings),
                unlisted=list(dcu.unlisted),
            ), list(dcu.symbols)
        return plan, []

    # ------------------------------------------------------------------ helpers
    def _session_provenance(self, sessions: Sequence[date], symbols: Sequence[str]) -> dict[date, dict[str, Any]]:
        """Query bar provenance and distinct-bar counts per session."""
        out: dict[date, dict[str, Any]] = {}
        if not sessions:
            return out
        sql = getattr(self.warehouse, "sql", self.warehouse)
        in_list = ", ".join("'" + str(s).replace("'", "''") + "'" for s in symbols)
        d0, d1 = min(sessions), max(sessions)
        try:
            df = sql.query_df(
                f"SELECT session_date, source, COUNT(DISTINCT ts_utc) AS n_bars FROM bars "
                f"WHERE is_adjusted = TRUE AND symbol IN ({in_list}) "
                f"AND session_date >= DATE '{d0.isoformat()}' AND session_date <= DATE '{d1.isoformat()}' "
                f"GROUP BY 1, 2"
            )
        except Exception:
            df = pd.DataFrame()
        for sess in sessions:
            out[sess] = {"sources": [], "bars_seen": 0}
        for r in (df.to_dict(orient="records") if df is not None and not df.empty else []):
            d = _as_date(r.get("session_date"))
            if d not in out:
                continue
            src = str(r.get("source") or "").lower()
            if src and src not in out[d]["sources"]:
                out[d]["sources"].append(src)
            out[d]["bars_seen"] = max(out[d]["bars_seen"], int(r.get("n_bars") or 0))
        return out

    def _dq_failures_by_session(self, sessions: Sequence[date]) -> dict[date, int]:
        out: dict[date, int] = {s: 0 for s in sessions}
        try:
            df = getattr(self.warehouse, "sql", self.warehouse).query_df(
                "SELECT session_date, COUNT(*) AS n FROM data_quality WHERE passed = FALSE GROUP BY 1"
            )
        except Exception:
            return out
        for r in (df.to_dict(orient="records") if df is not None and not df.empty else []):
            d = _as_date(r.get("session_date"))
            if d in out:
                out[d] = int(r.get("n") or 0)
        return out

    def _kill_switch_events_by_session(self) -> tuple[dict[date, int], list[dict[str, Any]]]:
        sql = getattr(self.warehouse, "sql", self.warehouse)
        rows: list[dict[str, Any]] = []
        try:
            df = sql.query_df("SELECT * FROM kill_switch_events WHERE mode = 'paper'")
            if df is not None and not df.empty:
                rows = df.to_dict(orient="records")
        except Exception:
            rows = []
        out: dict[date, int] = {}
        for r in rows:
            try:
                ts = pd.to_datetime(r.get("ts_utc"), utc=True).to_pydatetime()
                d = self.calendar.session_date(ts)
            except Exception:
                continue
            if bool(r.get("active")):
                out[d] = out.get(d, 0) + 1
        return out, rows

    # ---------------------------------------------------------------------- run
    def run(self) -> dict[str, Any]:
        if config_mode(self.cfg) != "PAPER":
            raise ModeError("PaperTradingEngine requires a PAPER-mode configuration (load_config('paper'))")
        wh = self.warehouse
        sql = getattr(wh, "sql", wh)
        paper = self.cfg.get("paper", {}) or {}
        configured_source = str(paper.get("data_source", "")).lower()
        allow_live_source = bool(paper.get("use_live_data", True)) and configured_source in LIVE_VENDOR_SOURCES

        mon = self.monitor
        for comp in ("data_feed", "strategy", "risk", "execution", "monitoring", "paper_engine"):
            mon.heartbeat(comp, "ok", {"mode": "paper", "strategy": self.strategy}, ts=self._now())

        # Validate LIVE-mode blockers only; PAPER always allowed.
        from ..risk import ModeGuard
        ModeGuard(self.cfg).verify()

        plan, symbols = self._resolve_plan()
        self.symbols = list(symbols) or None
        mon.log(
            "INFO", "universe",
            f"paper universe resolved: source={plan.source} symbols={symbols} requested={plan.requested}",
            {"source": plan.source, "symbols": symbols, "requested": plan.requested},
            ts=self._now(),
        )
        for warning in plan.warnings:
            mon.log("WARNING", "universe", warning, {"symbols": symbols}, ts=self._now())
        if plan.fallback:
            mon.log(
                "WARNING", "universe", plan.fallback_reason or "synthetic fallback active",
                {"fallback": True, "symbols": symbols}, ts=self._now(),
            )
        mon.log("INFO", "paper", f"paper run starting: strategy={self.strategy} symbols={self.symbols}")

        custom_cfg = (self.cfg.get("universe", {}) or {}).get("custom", {}) or {}
        auto_ingest = bool(custom_cfg.get("auto_ingest_synthetic", True))
        if plan.fallback and auto_ingest:
            ensure_synthetic_universe_data(
                wh, self.cfg, symbols, start_date=self.start_date, end_date=self.end_date,
            )

        bundle = None
        try:
            bundle = load_backtest_inputs(
                wh, self.cfg, symbols=symbols or None, start_date=self.start_date, end_date=self.end_date,
                calendar=self.calendar, strict_symbols=bool(plan.custom and plan.requires_all_symbols),
            )
        except UniverseDataError as exc:
            if not plan.custom or not synthetic_fallback_enabled(self.cfg, self.allow_synthetic_fallback):
                raise
            plan = make_fallback_plan(
                self.cfg, requested=plan.requested,
                reason=f"custom ETF data loading failed: {exc}",
            )
            symbols = list(plan.symbols or [])
            self.symbols = symbols or None
            mon.log(
                "WARNING", "universe", plan.fallback_reason or "synthetic fallback active",
                {"fallback": True, "symbols": symbols, "requested": plan.requested}, ts=self._now(),
            )
            if auto_ingest:
                ensure_synthetic_universe_data(
                    wh, self.cfg, symbols, start_date=self.start_date, end_date=self.end_date,
                )
            bundle = load_backtest_inputs(
                wh, self.cfg, symbols=symbols, start_date=self.start_date, end_date=self.end_date,
                calendar=self.calendar, strict_symbols=False,
            )

        present_syms = bundle.features["symbol"].astype(str).str.upper().unique().tolist()
        present_set = set(present_syms)
        load_symbols = [s for s in symbols if s.upper() in present_set] if symbols else sorted(present_syms)
        if not load_symbols:
            load_symbols = sorted(present_syms)
        symbols = load_symbols

        risk_ctrl = RiskController(
            self.cfg, warehouse=wh, mode="paper", calendar=self.calendar, now_fn=self.now_fn,
        )
        run_id = self.run_id or f"PAPER-{self._now().strftime('%Y%m%d-%H%M%S')}-{new_id('R').split('-')[-1][:6]}"
        engine = BacktestEngine(
            self.cfg, wh, strategy=self.strategy, strategy_params=self.strategy_params,
            symbols=load_symbols, start_date=self.start_date, end_date=self.end_date,
            starting_cash=float(paper.get("starting_cash", 100_000.0)),
            flatten_at_close=bool((self.cfg.get("session", {}) or {}).get("flat_at_close", True)),
            write_results=self.write_results,
            warmup_bars=int(self.warmup_bars if self.warmup_bars is not None else 120),
            inputs=bundle, run_id=run_id, calendar=self.calendar, mode="paper",
            risk_controller=risk_ctrl, universe_plan=plan.to_dict(),
            strict_symbols=bool(plan.custom and plan.requires_all_symbols),
        )
        result = engine.run()
        rm = result.metrics
        starting_cash = float(rm.get("starting_cash", 0.0))

        # ---- per-session accounting -----------------------------------------
        eq = result.equity.copy()
        eq["session_date"] = eq["session_date"].map(_as_date)
        sessions = sorted([d for d in eq["session_date"].dropna().unique().tolist() if isinstance(d, date)])
        prov = self._session_provenance(sessions, load_symbols)
        dq_fail = self._dq_failures_by_session(sessions)
        ks_by_sess, ks_rows = self._kill_switch_events_by_session()

        fills_df = result.fills.copy()
        if not fills_df.empty and "session_date" in fills_df.columns:
            fills_df["session_date"] = fills_df["session_date"].map(_as_date)
        orders_df = result.orders.copy()
        if not orders_df.empty and "session_date" in orders_df.columns:
            orders_df["session_date"] = orders_df["session_date"].map(_as_date)
        sig_df = result.signals.copy()
        if not sig_df.empty and "session_date" in sig_df.columns:
            sig_df["session_date"] = sig_df["session_date"].map(_as_date)
        risk_df = result.risk_events.copy()
        if not risk_df.empty and "session_date" in risk_df.columns:
            risk_df["session_date"] = risk_df["session_date"].map(_as_date)

        gate_min_complete = float(((paper.get("gate", {}) or {}).get("min_complete_session_fraction", 0.95)))
        rows: list[dict[str, Any]] = []
        prev_equity = starting_cash
        for sess in sessions:
            sub = eq[eq["session_date"] == sess].sort_values("ts_utc")
            if sub.empty:
                continue
            start_eq = float(sub["equity"].iloc[0])
            end_eq = float(sub["equity"].iloc[-1])
            running = sub["equity"].to_numpy(dtype=float)
            peaks = np.maximum.accumulate(running)
            denom = np.where(peaks > 0, peaks, 1.0)
            dd = float(np.max((peaks - running) / denom)) if len(running) else 0.0
            net_pnl = end_eq - prev_equity
            prev_equity = end_eq

            expected_bars = self.calendar.session_minutes(sess)
            info = prov.get(sess, {"sources": [], "bars_seen": 0})
            bars_seen = int(info.get("bars_seen") or 0)
            if bars_seen == 0:
                bars_seen = int(sub["ts_utc"].nunique())
            frac = (bars_seen / expected_bars) if expected_bars > 0 else 0.0
            complete = bool(frac >= gate_min_complete)
            sources = list(info.get("sources") or [])
            # live provenance: every contributing source is the configured live vendor
            # (allow vendor:feed suffixes such as "alpaca:iex" or "databento:ohlcv-1m")
            live_data = bool(
                allow_live_source and sources
                and all(s == configured_source or s.startswith(configured_source + ":") for s in sources)
            )

            n_fills = int((fills_df["session_date"] == sess).sum()) if not fills_df.empty and "session_date" in fills_df.columns else 0
            n_orders = int((orders_df["session_date"] == sess).sum()) if not orders_df.empty and "session_date" in orders_df.columns else 0
            n_signals = int((sig_df["session_date"] == sess).sum()) if not sig_df.empty and "session_date" in sig_df.columns else 0
            if not risk_df.empty and "session_date" in risk_df.columns:
                rsub = risk_df[risk_df["session_date"] == sess]
                n_breaches = int((rsub["action"].astype(str) == "flatten_halt").sum())
            else:
                n_breaches = 0
            n_ks = int(ks_by_sess.get(sess, 0))
            dq_ok = bool(complete and dq_fail.get(sess, 0) == 0 and bars_seen > 0)

            report = {
                "session_date": sess.isoformat(), "strategy": self.strategy, "run_id": run_id,
                "sources": sources, "configured_source": configured_source,
                "universe_source": plan.source, "universe_symbols": load_symbols,
                "universe_fallback": bool(plan.fallback),
                "bars_seen": bars_seen, "expected_bars": expected_bars,
                "complete_fraction": round(float(frac), 4),
                "start_equity": round(start_eq, 2), "end_equity": round(end_eq, 2),
                "net_pnl": round(float(net_pnl), 2), "max_drawdown": round(float(dd), 6),
                "fills": n_fills, "orders": n_orders, "signals": n_signals,
                "risk_breaches": n_breaches, "kill_switch_events": n_ks,
                "data_quality_failures": int(dq_fail.get(sess, 0)),
            }
            rows.append({
                "session_date": sess, "mode": "paper",
                "data_source": ",".join(sources) if sources else "unknown",
                "live_data": live_data,
                "started_ts": pd.Timestamp(sub["ts_utc"].iloc[0]).tz_convert("UTC"),
                "ended_ts": pd.Timestamp(sub["ts_utc"].iloc[-1]).tz_convert("UTC"),
                "complete_session": complete,
                "signals": n_signals, "orders": n_orders, "fills": n_fills,
                "net_pnl": float(net_pnl), "max_drawdown": float(dd),
                "risk_breaches": n_breaches, "data_quality_ok": dq_ok,
                "kill_switch_events": n_ks,
                "report_json": json.dumps(report, default=str, sort_keys=True),
            })

        days_df = pd.DataFrame(rows)
        if not days_df.empty and self.write_paper_days:
            days_df["session_date"] = pd.to_datetime(days_df["session_date"]).dt.date
            try:
                wh.write("paper_days", days_df, parquet=True, date_col="session_date", mode="upsert")
            except Exception:
                sql.upsert_df("paper_days", days_df)

        # ---- monitoring -------------------------------------------------------
        for f in (fills_df.to_dict(orient="records") if not fills_df.empty else []):
            mon.on_trade({
                "symbol": f.get("symbol"), "side": f.get("side"), "qty": f.get("qty"),
                "price": f.get("price"), "order_id": f.get("order_id"), "pnl": None,
                "strategy": f.get("strategy", self.strategy),
            }, ts=pd.Timestamp(f.get("ts_utc")).to_pydatetime() if f.get("ts_utc") is not None else None)
        mon.flush(now=self._now())
        if self.send_summaries and rows:
            last = rows[-1]
            stats = {
                "signals": last["signals"], "orders": last["orders"], "fills": last["fills"],
                "risk_events": last["risk_breaches"] + last["kill_switch_events"],
                "net_pnl": last["net_pnl"], "equity": None, "gross_exposure": 0.0,
            }
            try:
                mon.eod_summary(ts=self._now(), stats=stats)
            except Exception:
                pass
        mon.heartbeat("paper_engine", "ok", {"run_id": run_id, "sessions": len(rows)}, ts=self._now())

        gate = (
            evaluate_paper_gate(wh, self.cfg, write=True, now=self._now())
            if (rows and self.evaluate_gate) else None
        )
        return {
            "run_id": run_id,
            "mode": "paper",
            "strategy": self.strategy,
            "symbols": load_symbols,
            "universe": plan.to_dict(),
            "sessions": len(rows),
            "paper_days": rows,
            "metrics": rm,
            "gate": {k: v for k, v in (gate or {}).items() if k != "sessions"} if gate else None,
        }

    def _now(self) -> datetime:
        t = self.now_fn() if self.now_fn is not None else utc_now()
        return t.replace(tzinfo=UTC) if t.tzinfo is None else t.astimezone(UTC)


__all__ = ["PaperTradingEngine", "LIVE_VENDOR_SOURCES"]
