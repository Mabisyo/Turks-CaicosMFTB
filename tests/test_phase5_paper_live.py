"""Phase 4/5 paper engine, paper gate and LIVE readiness tests.

Covers:
* gate eligibility rules (30 trading days, completeness, live-data provenance,
  DQ, risk breaches, unresolved kill switches, components, drawdown),
* gate report persistence and its consumption by ``ModeGuard``/``live_readiness``,
* paper sessions on synthetic data (recorded, never counted) vs vendor-labelled
  data (counted toward trading days, still blocked until 30 sessions),
* an active kill switch persisted in SQL blocking paper entries and the gate,
* LIVE starter-size restrictions in ``LiveExecutionGateway``.
"""

from __future__ import annotations

import copy
import json
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import pytest

from etf_system.config import deep_merge, get_path, load_config
from etf_system.data.ingest import ingest_synthetic
from etf_system.data.store import DataWarehouse
from etf_system.events import EventCalendar
from etf_system.execution import (
    BrokerAccount, BrokerAdapter, BrokerOrder, BrokerPosition, BrokerQuote,
    LiveExecutionGateway, live_readiness,
)
from etf_system.monitoring import ConsoleChannel, MonitoringSystem
from etf_system.paper import REQUIRED_COMPONENTS, PaperTradingEngine, evaluate_paper_gate
from etf_system.risk import KillSwitch, ModeError, ModeGuard, RiskController
from etf_system.timeutils import UTC, ExchangeCalendar

ET_CAL = ExchangeCalendar()
T0 = datetime(2025, 1, 6, 15, 0, tzinfo=UTC)


# --------------------------------------------------------------------- helpers
def _seed_heartbeats(wh, cfg):
    mon = MonitoringSystem(cfg, warehouse=wh, mode="paper", channels=[ConsoleChannel([])])
    for comp in REQUIRED_COMPONENTS:
        mon.heartbeat(comp, "ok", {"test": True}, ts=T0)


def _day_rows(n: int, *, live: bool = True, source: str = "alpaca") -> list[dict]:
    days = ET_CAL.trading_days(date(2025, 1, 2), date(2025, 12, 31))[:n]
    rows = []
    for d in days:
        rows.append({
            "session_date": d, "mode": "paper", "data_source": source, "live_data": live,
            "started_ts": pd.Timestamp(datetime(d.year, d.month, d.day, 14, 30, tzinfo=UTC)),
            "ended_ts": pd.Timestamp(datetime(d.year, d.month, d.day, 20, 59, tzinfo=UTC)),
            "complete_session": True, "signals": 5, "orders": 2, "fills": 1,
            "net_pnl": 10.0, "max_drawdown": 0.001, "risk_breaches": 0,
            "data_quality_ok": True, "kill_switch_events": 0, "report_json": "{}",
        })
    return rows


def _write_days(wh, rows: list[dict]) -> None:
    wh.sql.upsert_df("paper_days", pd.DataFrame(rows))


def _live_cfg(paper_cfg) -> dict:
    c = load_config("live", apply_env=False)
    c["paths"] = dict(paper_cfg["paths"])
    return c


# -------------------------------------------------------------------- gate rules
def test_paper_gate_requires_30_live_clean_sessions_and_writes_report(paper_cfg, warehouse):
    _seed_heartbeats(warehouse, paper_cfg)
    _write_days(warehouse, _day_rows(29))

    rep = evaluate_paper_gate(warehouse, paper_cfg, write=True, now=T0)
    assert rep["passed"] is False
    assert rep["trading_days"] == 29 and rep["live_data_sessions"] == 29
    assert any("trading_days 29 < required 30" in b for b in rep["blockers"])
    assert any("live_data_sessions 29 < required 30" in b for b in rep["blockers"])
    path = get_path(paper_cfg, "reports_dir") / "paper_gate.json"
    assert path.exists()
    on_disk = json.loads(path.read_text(encoding="utf-8"))
    assert on_disk["passed"] is False and on_disk["trading_days"] == 29
    assert on_disk["generated_at"] == T0.isoformat()

    path.unlink()
    _write_days(warehouse, _day_rows(30))
    rep2 = evaluate_paper_gate(warehouse, paper_cfg, write=True, now=T0)
    assert rep2["passed"] is True, rep2["blockers"]
    assert rep2["trading_days"] == 30 and rep2["blockers"] == []
    assert json.loads(path.read_text(encoding="utf-8"))["passed"] is True


def test_paper_gate_rejects_synthetic_incomplete_breaches_dq_drawdown_components(paper_cfg, warehouse):
    _seed_heartbeats(warehouse, paper_cfg)
    base = _day_rows(30)
    _write_days(warehouse, base)
    assert evaluate_paper_gate(warehouse, paper_cfg, write=False)["passed"] is True

    # 1) one session is synthetic (does not count as live); count_toward_gate False blocks
    rows = copy.deepcopy(base)
    rows[0]["live_data"] = False
    rows[0]["data_source"] = "synthetic"
    _write_days(warehouse, [rows[0]])
    rep = evaluate_paper_gate(warehouse, paper_cfg, write=False)
    assert rep["trading_days"] == 29 and rep["live_data_sessions"] == 29
    assert any("trading_days 29" in b for b in rep["blockers"])
    assert "synthetic" in rep["data_sources"]
    c_off = copy.deepcopy(paper_cfg)
    c_off["paper"]["count_toward_gate"] = False
    rep_off = evaluate_paper_gate(warehouse, c_off, write=False)
    assert rep_off["trading_days"] == 0 and any("count_toward_gate" in b for b in rep_off["blockers"])
    _write_days(warehouse, [base[0]])

    # 2) incomplete sessions: 3/30 incomplete -> 0.90 < 0.95
    rows = copy.deepcopy(base)
    for i in range(3):
        rows[i]["complete_session"] = False
        rows[i]["data_quality_ok"] = False
    _write_days(warehouse, rows[:3])
    rep = evaluate_paper_gate(warehouse, paper_cfg, write=False)
    assert rep["complete_session_fraction"] == pytest.approx(0.9)
    assert rep["data_quality_failures"] == 3
    assert any("complete_session_fraction" in b for b in rep["blockers"])
    assert any("data_quality_failures" in b for b in rep["blockers"])
    _write_days(warehouse, [base[i] for i in range(3)])

    # 3) risk breach in one session blocks and removes it from qualifying days
    rows = copy.deepcopy(base)
    rows[4]["risk_breaches"] = 1
    _write_days(warehouse, [rows[4]])
    rep = evaluate_paper_gate(warehouse, paper_cfg, write=False)
    assert rep["risk_breaches"] == 1 and rep["trading_days"] == 29
    assert any("risk_breaches 1" in b for b in rep["blockers"])
    _write_days(warehouse, [base[4]])

    # 4) kill-switch event in a session blocks and removes it
    rows = copy.deepcopy(base)
    rows[5]["kill_switch_events"] = 1
    _write_days(warehouse, [rows[5]])
    rep = evaluate_paper_gate(warehouse, paper_cfg, write=False)
    assert rep["trading_days"] == 29
    _write_days(warehouse, [base[5]])

    # 5) drawdown above 5% blocks
    rows = copy.deepcopy(base)
    rows[6]["max_drawdown"] = 0.06
    _write_days(warehouse, [rows[6]])
    rep = evaluate_paper_gate(warehouse, paper_cfg, write=False)
    assert any("max_drawdown" in b for b in rep["blockers"])
    _write_days(warehouse, [base[6]])
    assert evaluate_paper_gate(warehouse, paper_cfg, write=False)["passed"] is True

    # 6) unresolved kill switch (SQL) blocks; resolving unblocks
    ks_df = pd.DataFrame([{
        "event_id": "KS-TEST-1", "ts_utc": T0, "source": "manual", "reason": "test",
        "active": True, "resolved_ts": None, "resolved_by": None, "mode": "paper", "details_json": "{}",
    }])
    warehouse.sql.upsert_df("kill_switch_events", ks_df)
    rep = evaluate_paper_gate(warehouse, paper_cfg, write=False)
    assert rep["unresolved_kill_switches"] == 1
    assert any("unresolved_kill_switches" in b for b in rep["blockers"])
    warehouse.sql.execute("UPDATE kill_switch_events SET resolved_ts = ?, resolved_by = 'test' "
                          "WHERE event_id = 'KS-TEST-1'", [T0])
    assert evaluate_paper_gate(warehouse, paper_cfg, write=False)["passed"] is True

    # 7) missing components block
    warehouse.sql.execute("DELETE FROM heartbeats WHERE component <> 'paper_engine'")
    rep = evaluate_paper_gate(warehouse, paper_cfg, write=False)
    assert rep["missing_components"] == [c for c in REQUIRED_COMPONENTS if c != "paper_engine"]
    assert any("missing components" in b for b in rep["blockers"])
    _seed_heartbeats(warehouse, paper_cfg)

    # 8) lint: report file not written when write=False
    assert not (get_path(paper_cfg, "reports_dir") / "paper_gate.json").exists()


# ----------------------------------------------------------- paper gate -> live
def test_passing_gate_and_flags_unlock_live_readiness_and_starter_size(paper_cfg, warehouse):
    live_cfg = _live_cfg(paper_cfg)
    assert ModeGuard(live_cfg).mode == "LIVE"

    out = live_readiness(live_cfg, write_report=False)
    assert out["ready"] is False
    assert any("live.enabled" in b for b in out["blockers"])
    assert any("live.acknowledge_risk" in b for b in out["blockers"])
    assert any("paper gate report missing" in b for b in out["blockers"])

    # seed a passing gate in the same reports dir
    _seed_heartbeats(warehouse, paper_cfg)
    _write_days(warehouse, _day_rows(30))
    rep = evaluate_paper_gate(warehouse, paper_cfg, write=True, now=T0)
    assert rep["passed"] is True

    live_cfg["live"]["enabled"] = True
    live_cfg["live"]["acknowledge_risk"] = True
    ready = live_readiness(live_cfg, write_report=True)
    assert ready["ready"] is True, ready["blockers"]
    assert ready["gate"]["passed"] is True and ready["gate"]["trading_days"] == 30
    assert ready["starter_size"]["symbols"] == ["SPY", "QQQ"]
    assert ready["starter_size"]["max_order_shares"] == 1.0
    assert ready["starter_size"]["max_shares_per_symbol"] == 5.0
    assert ready["starter_size"]["max_notional_per_symbol"] == 5000.0
    assert ready["starter_size"]["max_gross_exposure"] == 5000.0
    rp = get_path(live_cfg, "reports_dir") / "live_readiness.json"
    assert rp.exists() and json.loads(rp.read_text(encoding="utf-8"))["ready"] is True

    guard = ModeGuard(live_cfg)
    guard.verify()
    assert guard.allowed()

    # stale / failing report blocks again
    failing = copy.deepcopy(rep)
    failing["passed"] = False
    failing["trading_days"] = 29
    (get_path(live_cfg, "reports_dir") / "paper_gate.json").write_text(json.dumps(failing), encoding="utf-8")
    assert live_readiness(live_cfg)["ready"] is False
    with pytest.raises(ModeError):
        ModeGuard(live_cfg).verify()

    # missing acknowledge flag blocks even with a passing report
    (get_path(live_cfg, "reports_dir") / "paper_gate.json").write_text(json.dumps(rep), encoding="utf-8")
    c2 = copy.deepcopy(live_cfg)
    c2["live"]["acknowledge_risk"] = False
    assert live_readiness(c2)["ready"] is False
    c3 = copy.deepcopy(live_cfg)
    c3["live"]["enabled"] = False
    assert live_readiness(c3)["ready"] is False
    # A PAPER-mode config is allowed to trade in PAPER but is never LIVE-ready.
    assert ModeGuard(paper_cfg).allowed()
    assert live_readiness(paper_cfg)["ready"] is False


# ------------------------------------------------------------------ paper engine
def _paper_env(tmp_path, paper_cfg):
    c = copy.deepcopy(paper_cfg)
    c["paths"].update({
        "data_dir": str(tmp_path / "data"), "parquet_dir": str(tmp_path / "data" / "parquet"),
        "warehouse": str(tmp_path / "data" / "warehouse.duckdb"),
        "reports_dir": str(tmp_path / "reports"), "state_dir": str(tmp_path / "data" / "state"),
        "raw_dir": str(tmp_path / "data" / "raw"),
    })
    wh = DataWarehouse.from_config(c)
    ingest_synthetic(wh, c, symbols=["SPY"], n_days=3, end_date="2025-01-09", seed=7)
    # Keep risk limits non-binding for the normal paper-run tests.
    c["risk"]["loss_limits"].update({"daily_loss_limit": 1e9, "weekly_loss_limit": 1e9,
                                     "max_drawdown_limit": 1e9})
    return c, wh


def _run_paper(c, wh, **kw):
    eng = PaperTradingEngine(
        c, wh, strategy="legacy", symbols=["SPY"], warmup_bars=30, write_results=False,
        send_summaries=True, **kw,
    )
    return eng.run()


def test_paper_engine_synthetic_sessions_recorded_but_never_count_toward_gate(tmp_path, paper_cfg):
    c, wh = _paper_env(tmp_path, paper_cfg)
    try:
        out = _run_paper(c, wh)
        assert out["mode"] == "paper" and out["strategy"] == "legacy"
        assert out["sessions"] >= 3
        rows = out["paper_days"]
        assert len(rows) == out["sessions"] and len(rows) == 3
        assert all(r["live_data"] is False for r in rows)
        assert all(r["data_source"] == "synthetic" for r in rows)
        assert all(r["complete_session"] is True for r in rows)
        assert all(r["max_drawdown"] <= 0.05 for r in rows)
        assert all("risk_breaches" in json.loads(r["report_json"]) for r in rows)

        stored = wh.sql.query_df("SELECT * FROM paper_days ORDER BY session_date")
        assert len(stored) == 3 and not stored["live_data"].astype(bool).any()

        gate = out["gate"]
        assert gate is not None and gate["passed"] is False
        assert gate["trading_days"] == 0 and gate["live_data_sessions"] == 0
        assert any("trading_days 0 < required 30" in b for b in gate["blockers"])
        assert any("live_data_sessions 0 < required 30" in b for b in gate["blockers"])
        report_file = get_path(c, "reports_dir") / "paper_gate.json"
        assert report_file.exists()
        assert json.loads(report_file.read_text(encoding="utf-8"))["passed"] is False

        hb = wh.sql.query_df("SELECT component FROM heartbeats")
        assert set(REQUIRED_COMPONENTS).issubset(set(hb["component"].tolist()))
        alerts = wh.sql.query_df("SELECT * FROM alerts")
        assert not alerts.empty and "eod_summary" in set(alerts["category"].tolist())
        assert len(wh.sql.query_df("SELECT * FROM logs")) >= 1
        assert get_path(c, "reports_dir", ).joinpath("summaries").exists()
    finally:
        wh.close()


def test_paper_engine_vendor_labelled_sessions_count_but_still_need_30_days(tmp_path, paper_cfg):
    c, wh = _paper_env(tmp_path, paper_cfg)
    try:
        # Emulate bars that came from the configured live vendor (Alpaca).
        wh.sql.execute("UPDATE bars SET source = 'alpaca' WHERE is_adjusted = TRUE")
        out = _run_paper(c, wh)
        rows = out["paper_days"]
        assert len(rows) == 3
        assert all(r["live_data"] is True for r in rows)
        assert all(r["data_source"] == "alpaca" for r in rows)
        assert all(r["complete_session"] is True for r in rows)

        gate = out["gate"]
        assert gate["live_data_sessions"] == 3
        assert gate["trading_days"] == 3
        assert gate["passed"] is False
        assert any("trading_days 3 < required 30" in b for b in gate["blockers"])
        # Other gate conditions are satisfied: only the day-count blockers remain.
        assert set(gate["blockers"]) == {
            "trading_days 3 < required 30", "live_data_sessions 3 < required 30",
        }
        assert gate["risk_breaches"] == 0 and gate["unresolved_kill_switches"] == 0

        # A paper config that declares synthetic data never counts even with vendor labels.
        c2, wh2 = _paper_env(tmp_path / "second", paper_cfg)
        try:
            c2["paper"]["data_source"] = "synthetic"
            wh2.sql.execute("UPDATE bars SET source = 'alpaca' WHERE is_adjusted = TRUE")
            out2 = _run_paper(c2, wh2)
            assert all(r["live_data"] is False for r in out2["paper_days"])
            assert out2["gate"]["trading_days"] == 0
        finally:
            wh2.close()
    finally:
        wh.close()


def test_paper_engine_halted_by_persisted_kill_switch_places_no_entries_and_blocks_gate(
    tmp_path, paper_cfg,
):
    c, wh = _paper_env(tmp_path, paper_cfg)
    try:
        ks = KillSwitch(c, warehouse=wh, mode="paper", now_fn=lambda: datetime(2025, 1, 8, 15, 0, tzinfo=UTC))
        assert ks.activate("manual", "operator halt before paper session", {"by": "test"})

        out = _run_paper(c, wh, now_fn=lambda: datetime(2025, 1, 9, 21, 0, tzinfo=UTC))
        rows = out["paper_days"]
        assert out["metrics"]["fills"] == 0
        # No new entries while halted; active kill switch is recorded on its session.
        assert out["metrics"]["orders"] == 0
        by_day = {r["session_date"]: r for r in rows}
        assert by_day[date(2025, 1, 8)]["kill_switch_events"] == 1
        gate = out["gate"]
        assert gate["unresolved_kill_switches"] == 1
        assert gate["trading_days"] == 0
        assert any("unresolved_kill_switches 1" in b for b in gate["blockers"])

        # Manual reset clears the switch and re-enables the gate path.
        ctl = RiskController(c, warehouse=wh, mode="paper",
                             now_fn=lambda: datetime(2025, 1, 10, 15, 0, tzinfo=UTC))
        st = ctl.manual_reset(equity=100_000.0, by="operator")
        assert st["kill_switch"]["active"] is False
        rep = evaluate_paper_gate(wh, c, write=False)
        assert rep["unresolved_kill_switches"] == 0
    finally:
        wh.close()


def test_paper_engine_requires_paper_mode_config(tmp_path, paper_cfg):
    c, wh = _paper_env(tmp_path, paper_cfg)
    try:
        c_bt = copy.deepcopy(c)
        c_bt["mode"] = "BACKTEST"
        with pytest.raises(ModeError):
            _run_paper(c_bt, wh)
    finally:
        wh.close()


# ----------------------------------------------------------- LIVE starter sizes
class _LiveFakeBroker(BrokerAdapter):
    name = "fake-live"

    def __init__(self):
        super().__init__()
        self.acct = BrokerAccount(
            account_id="LIVE-1", account_type="LIVE", cash=100_000.0, settled_cash=60_000.0,
            buying_power=200_000.0, equity=100_000.0, shorting_enabled=False,
        )
        self.positions: list[BrokerPosition] = []
        self.submitted: list[dict] = []
        self.quotes = {
            "SPY": BrokerQuote("SPY", 599.99, 600.01, 100, 100, 600.0, T0),
            "QQQ": BrokerQuote("QQQ", 499.99, 500.01, 100, 100, 500.0, T0),
            "IWM": BrokerQuote("IWM", 199.99, 200.01, 100, 100, 200.0, T0),
        }

    def connect(self):
        self._connected = True

    def disconnect(self):
        self._connected = False

    def get_account(self):
        return self.acct

    def get_positions(self):
        return list(self.acct.positions)

    def get_quote(self, symbol):
        return self.quotes[symbol.upper()]

    def submit_order(self, *, symbol, side, qty, order_type="market", limit_price=None, client_order_id=""):
        self.submitted.append({"symbol": symbol, "side": side, "qty": float(qty)})
        q = self.quotes[symbol.upper()]
        px = q.ask if side == "BUY" else q.bid
        return BrokerOrder(
            client_order_id=client_order_id, symbol=symbol, side=side, qty=float(qty),
            order_type=order_type, limit_price=limit_price, status="filled", filled_qty=float(qty),
            avg_fill_price=px, broker_order_id=f"L-{len(self.submitted)}", ts=T0,
        )


def _passing_live_cfg(paper_cfg, warehouse):
    _seed_heartbeats(warehouse, paper_cfg)
    _write_days(warehouse, _day_rows(30))
    assert evaluate_paper_gate(warehouse, paper_cfg, write=True, now=T0)["passed"] is True
    c = _live_cfg(paper_cfg)
    c["live"]["enabled"] = True
    c["live"]["acknowledge_risk"] = True
    return c


def test_live_gateway_enforces_starter_size_symbols_and_tiny_order_caps(paper_cfg, warehouse):
    live_cfg = _passing_live_cfg(paper_cfg, warehouse)
    broker = _LiveFakeBroker()
    mon = MonitoringSystem(live_cfg, warehouse=warehouse, channels=[ConsoleChannel([])],
                           now_fn=lambda: T0, mode="live")
    gw = LiveExecutionGateway(
        live_cfg, broker, mode="LIVE", warehouse=warehouse, now_fn=lambda: T0,
        event_calendar=EventCalendar([]), monitor=mon,
    )
    assert gw.allowed_symbols == ["SPY", "QQQ"]
    assert gw.limits.max_order_shares == 1.0
    gw.connect()
    assert gw.account.account_type == "LIVE"
    gw.set_adv_default(5_000_000.0)

    # Non-starter symbol is refused before the broker sees it.
    r_iwm = gw.submit_order(symbol="IWM", side="BUY", qty=1, quote=broker.quotes["IWM"])
    assert not r_iwm.approved and "STARTER_SYMBOL_NOT_ALLOWED" in r_iwm.violations
    assert len(broker.submitted) == 0

    # Requests above the 1-share starter cap are throttled/rejected; never routed at 10.
    r_spy = gw.submit_order(symbol="SPY", side="BUY", qty=10, quote=broker.quotes["SPY"])
    assert not r_spy.approved or r_spy.approved_qty <= 1.0
    for sub in broker.submitted:
        assert sub["qty"] <= 1.0
    assert gw.oms.position_qty("SPY") <= 1.0

    # The audit trail records the LIVE mode and any starter rejections.
    orders = warehouse.sql.query_df("SELECT * FROM orders WHERE mode = 'live'")
    if not orders.empty:
        assert orders["mode"].eq("live").all()
    events = warehouse.sql.query_df("SELECT * FROM risk_events WHERE mode = 'live'")
    assert not events.empty

    # LIVE gateway cannot be constructed without a passing gate + flags.
    bad = copy.deepcopy(live_cfg)
    bad["live"]["acknowledge_risk"] = False
    with pytest.raises(ModeError):
        LiveExecutionGateway(bad, _LiveFakeBroker(), mode="LIVE", warehouse=warehouse,
                             now_fn=lambda: T0, event_calendar=EventCalendar([]), monitor=mon)
    # A PAPER account behind a LIVE gateway is rejected on connect.
    broker_p = _LiveFakeBroker()
    broker_p.acct.account_type = "PAPER"
    gw2 = LiveExecutionGateway(live_cfg, broker_p, mode="LIVE", warehouse=warehouse,
                               now_fn=lambda: T0, event_calendar=EventCalendar([]), monitor=mon)
    with pytest.raises(Exception):
        gw2.connect()


def test_cli_parser_exposes_risk_paper_and_live_commands():
    from etf_system.cli import build_parser

    p = build_parser()
    ns = p.parse_args(["paper", "gate"])
    assert ns.func is not None and ns.paper_command == "gate"
    ns = p.parse_args(["paper", "run", "--strategy", "legacy", "--symbols", "SPY,QQQ"])
    assert ns.strategy == "legacy" and ns.symbols == "SPY,QQQ"
    ns = p.parse_args(["live", "readiness"])
    assert ns.func is not None
    ns = p.parse_args(["risk", "killswitch", "reset", "--by", "ops", "--equity", "100000"])
    assert ns.by == "ops" and ns.equity == 100000.0
    ns = p.parse_args(["risk", "killswitch", "trip", "--reason", "manual stop"])
    assert ns.reason == "manual stop"
