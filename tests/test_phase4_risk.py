"""Phase 4 risk tests: kill switch, loss limits, stress monitor, mode guard."""

from __future__ import annotations

import copy
import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from etf_system import core_bridge as cb
from etf_system.backtest.broker import build_risk_limits
from etf_system.config import deep_merge, get_path, load_config
from etf_system.risk import (
    KillSwitch, LossGuard, ModeError, ModeGuard, RiskController, StressMonitor,
    gate_report_passes,
)
from etf_system.timeutils import ET

UTC = timezone.utc


class Clock:
    def __init__(self, start: datetime):
        self.now = start

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **kw) -> datetime:
        self.now = self.now + timedelta(**kw)
        return self.now


def _order_req(flatten=False, is_entry=True, qty=10.0):
    req = cb.OrderCheckRequest()
    req.order_id = f"o-{np.random.randint(1, 10**9)}"
    req.symbol = "SPY"
    req.side = 0
    req.qty = qty
    req.order_type = cb.ORDER_MARKET
    req.is_entry = is_entry
    req.flatten_mode = flatten
    req.now_sec = 1000.0 + float(np.random.randint(1, 10**6)) / 1000.0
    return req


def _av(equity=100000.0):
    av = cb.AccountView()
    av.equity = equity
    av.cash = equity
    av.settled_cash = equity
    av.buying_power = equity
    av.gross_exposure = 0.0
    av.net_exposure = 0.0
    return av


def _mv():
    mv = cb.MarketView()
    mv.last_price = 100.0
    mv.best_bid = 99.99
    mv.best_ask = 100.01
    mv.adv = 10_000_000.0
    mv.quote_age_sec = 0.05
    return mv


# ---------------------------------------------------------------- kill switch
def test_kill_switch_latches_persists_and_requires_manual_reset(cfg, warehouse):
    t0 = datetime(2025, 1, 6, 15, 0, tzinfo=UTC)
    ks = KillSwitch(cfg, warehouse=warehouse, mode="paper", now_fn=lambda: t0)
    assert not ks.active
    assert ks.activate("manual", "operator test") is True
    assert ks.activate("manual", "again") is False  # latched
    assert ks.active and ks.source == "manual"

    stored = warehouse.sql.query_df("SELECT * FROM kill_switch_events")
    assert len(stored) == 1 and bool(stored["active"].iloc[0]) is True
    assert stored["mode"].iloc[0] == "paper"

    ks2 = KillSwitch(cfg, warehouse=warehouse, mode="paper")
    assert ks2.active and ks2.source == "manual"  # loaded from SQL

    assert ks2.reset(by="operator") is True
    assert ks2.reset() is False
    stored = warehouse.sql.query_df("SELECT * FROM kill_switch_events ORDER BY ts_utc")
    actives = stored[stored["active"] == True]  # noqa: E712
    assert actives["resolved_ts"].notna().all()
    ks3 = KillSwitch(cfg, warehouse=warehouse, mode="paper")
    assert not ks3.active


def test_kill_switch_external_file_trips_but_file_removal_does_not_reset(cfg, warehouse, tmp_path):
    c = copy.deepcopy(cfg)
    flag = tmp_path / "TRIP.flag"
    c["risk"]["kill_switch"]["external_file"] = str(flag)
    ks = KillSwitch(c, warehouse=warehouse, mode="paper")
    flag.write_text("halt now", encoding="utf-8")
    assert ks.reload() is True
    assert ks.source == "external_file"
    flag.unlink()
    assert ks.reload() is True  # still latched until reset
    ks.reset(by="operator")
    assert ks.reload() is False


def test_kill_switch_health_checks_trip_on_stale_disconnect_heartbeat(cfg, warehouse):
    now = datetime(2025, 1, 6, 15, 0, tzinfo=UTC)
    ks = KillSwitch(cfg, warehouse=warehouse, mode="paper", now_fn=lambda: now)
    assert "STALE_DATA" in ks.check_health(now, last_data_ts=now - timedelta(seconds=31))
    assert ks.active and ks.source == "stale_data"
    ks.reset(by="test")

    ks = KillSwitch(cfg, warehouse=warehouse, mode="paper", now_fn=lambda: now)
    assert ks.check_health(now, last_data_ts=now, broker_connected=False) == "BROKER_DISCONNECTED"
    assert ks.source == "disconnect"
    ks.reset(by="test")

    ks = KillSwitch(cfg, warehouse=warehouse, mode="paper", now_fn=lambda: now)
    assert "BROKER_DISCONNECT" in ks.check_health(
        now, last_data_ts=now, last_broker_msg_ts=now - timedelta(seconds=20)
    )
    assert ks.source == "disconnect"
    ks.reset(by="test")

    ks = KillSwitch(cfg, warehouse=warehouse, mode="paper", now_fn=lambda: now)
    assert "HEARTBEAT_TIMEOUT" in ks.check_health(
        now, last_data_ts=now, last_heartbeat_ts=now - timedelta(seconds=20)
    )
    assert ks.source == "disconnect"


def test_kill_switch_reject_streak_and_latency_p99(cfg, warehouse):
    now = datetime(2025, 1, 6, 15, 0, tzinfo=UTC)
    ks = KillSwitch(cfg, warehouse=warehouse, mode="paper", now_fn=lambda: now)
    for i in range(4):
        assert ks.record_reject(now + timedelta(seconds=i)) is False
    assert ks.record_reject(now + timedelta(seconds=5)) is True
    assert ks.source == "repeated_rejects"
    assert "REPEATED_REJECTS" in ks.reason
    ks.reset(by="test")

    ks = KillSwitch(cfg, warehouse=warehouse, mode="paper", now_fn=lambda: now)
    for _ in range(19):
        assert ks.record_latency(1500.0, now) is False
    assert ks.record_latency(4500.0, now) is True
    assert ks.source == "latency"
    assert "LATENCY_P99" in ks.reason


def test_reject_events_outside_window_do_not_trip(cfg, warehouse):
    now = datetime(2025, 1, 6, 15, 0, tzinfo=UTC)
    ks = KillSwitch(cfg, warehouse=warehouse, mode="paper", now_fn=lambda: now)
    for i in range(10):
        ks.record_reject(now + timedelta(seconds=i * 70))
    assert not ks.active


# ------------------------------------------------------ loss guard / controller
def test_loss_guard_daily_anchor_latch_and_manual_reset(cfg, warehouse):
    clock = Clock(datetime(2025, 1, 6, 15, 0, tzinfo=UTC))
    limits = build_risk_limits(cfg)
    engine = cb.RiskEngine(limits)
    ctl = RiskController(cfg, warehouse=warehouse, mode="paper", now_fn=clock, engine=engine, limits=limits)

    assert ctl.on_equity(100_000.0, clock.now) == []  # anchors the day
    triggers = ctl.on_equity(96_900.0, clock.advance(minutes=5))
    assert [t.rule for t in triggers] == ["DAILY_LOSS_LIMIT"]
    assert ctl.trading_halted and ctl.kill_switch_active
    assert ctl.kill_switch.source == "risk"
    assert engine.kill_switch_active()

    # normal entries are rejected by the C++ engine; risk-reducing flatten is allowed
    r = engine.check(_order_req(), _av(), _mv())
    assert not r.approved and "KILL_SWITCH_ACTIVE" in list(r.violations)
    r_flat = engine.check(_order_req(flatten=True, is_entry=False), _av(), _mv())
    assert r_flat.approved

    events = warehouse.sql.query_df("SELECT * FROM risk_events")
    assert (events["rule"] == "DAILY_LOSS_LIMIT").any()
    assert (events["action"] == "flatten_halt").any()

    st = ctl.manual_reset(equity=96_900.0, by="operator")
    assert not ctl.trading_halted and not engine.kill_switch_active()
    assert st["loss_guard"]["day_start_equity"] == pytest.approx(96_900.0)
    # loss measured from the new anchor, so the same equity does not retrigger
    assert ctl.on_equity(96_900.0, clock.advance(minutes=1)) == []
    r_ok = engine.check(_order_req(), _av(), _mv())
    assert r_ok.approved


def test_loss_guard_weekly_and_drawdown_limits(cfg, warehouse):
    c = copy.deepcopy(cfg)
    c["risk"]["loss_limits"].update(daily_loss_limit=10_000.0, weekly_loss_limit=100.0, max_drawdown_limit=100_000.0)
    clock = Clock(datetime(2025, 1, 6, 15, 0, tzinfo=UTC))  # Monday
    lg = LossGuard(c, now_fn=clock)
    assert lg.update(100_000.0, clock.now) == []
    # next day: daily anchor rolls to prior close; weekly anchor stays at Monday open
    trig = lg.update(99_850.0, clock.advance(days=1))
    assert "WEEKLY_LOSS_LIMIT" in [t.rule for t in trig]

    c2 = copy.deepcopy(cfg)
    c2["risk"]["loss_limits"].update(daily_loss_limit=1e9, weekly_loss_limit=1e9, max_drawdown_limit=500.0)
    clock2 = Clock(datetime(2025, 1, 6, 15, 0, tzinfo=UTC))
    lg2 = LossGuard(c2, now_fn=clock2)
    assert lg2.update(100_000.0, clock2.now) == []
    assert lg2.update(99_700.0, clock2.advance(minutes=1)) == []
    assert lg2.update(100_200.0, clock2.advance(minutes=1)) == []
    trig2 = lg2.update(99_500.0, clock2.advance(minutes=1))
    assert "MAX_DRAWDOWN_LIMIT" in [t.rule for t in trig2]


def test_controller_health_hooks_sync_cpp_engine_and_log(cfg, warehouse):
    now = datetime(2025, 1, 6, 15, 0, tzinfo=UTC)
    limits = build_risk_limits(cfg)
    engine = cb.RiskEngine(limits)
    ctl = RiskController(cfg, warehouse=warehouse, mode="paper", now_fn=lambda: now,
                         engine=engine, limits=limits)
    assert ctl.check_health(now, last_data_ts=now - timedelta(seconds=45))
    assert engine.kill_switch_active()
    assert ctl.kill_switch.source == "stale_data"
    ev = warehouse.sql.query_df("SELECT * FROM risk_events")
    assert (ev["rule"] == "KILL_SWITCH_STALE_DATA").any()

    ctl.manual_reset(equity=100_000.0, by="operator")
    assert not engine.kill_switch_active()
    # reject streak trips through controller
    for i in range(5):
        ctl.record_reject(now + timedelta(seconds=i))
    assert ctl.kill_switch.source == "repeated_rejects"
    assert engine.kill_switch_active()


def test_flatten_on_kill_switch_via_controller_on_equity(cfg, warehouse):
    clock = Clock(datetime(2025, 1, 6, 15, 0, tzinfo=UTC))
    limits = build_risk_limits(cfg)
    engine = cb.RiskEngine(limits)
    ctl = RiskController(cfg, warehouse=warehouse, mode="paper", now_fn=clock, engine=engine, limits=limits)
    ctl.trip_manual("test", by="operator")
    check = engine.check(_order_req(is_entry=True, qty=5), _av(), _mv())
    assert not check.approved and "KILL_SWITCH_ACTIVE" in list(check.violations)
    flat = engine.check(_order_req(flatten=True, is_entry=False, qty=5), _av(), _mv())
    assert flat.approved and flat.adjusted_qty == pytest.approx(5.0)


# ---------------------------------------------------------------------- stress
def _bar_stream(monitor: StressMonitor, symbol: str, closes, opens=None):
    st = None
    for i, c in enumerate(closes):
        o = opens[i] if opens is not None else c
        st = monitor.update(symbol, close=float(c), open=float(o))
    return st


def test_stress_monitor_detects_vol_spike_and_throttles_size():
    cfg = load_config("backtest", apply_env=False)
    mon = StressMonitor(cfg)
    mon.start_session("2025-01-06")
    # calm alternating returns ~0.05%, then a burst of +/-2.5% bars
    calm = 100.0 * np.exp(np.cumsum(np.tile([0.0005, -0.0005], 70)))
    burst = calm[-1] * np.exp(np.cumsum(np.tile([0.03, -0.03], 6)))
    calm_st = _bar_stream(mon, "SPY", calm)
    assert calm_st.size_factor == 1.0 and not calm_st.vol_spike
    st = _bar_stream(mon, "SPY", burst)
    assert st.vol_spike is True
    assert st.vol_ratio >= 2.5
    assert st.size_factor == pytest.approx(0.5)
    assert any("VOL_SPIKE" in r for r in st.reasons)

    lim = cb.RiskLimits()
    lim.max_order_shares = 1000
    lim.max_participation_pct_adv = 0.1
    mon.apply_to_limits(lim)
    assert lim.stress_size_factor == pytest.approx(0.5)
    eng = cb.RiskEngine(lim)
    mv = _mv(); mv.adv = 1e6
    res = eng.check(_order_req(qty=10), _av(), mv)
    assert res.approved and res.adjusted_qty == pytest.approx(5.0)
    assert "STRESS_SIZE_REDUCED" in list(res.adjustments)


def test_stress_monitor_gap_spread_and_circuit_breaker():
    cfg = load_config("backtest", apply_env=False)
    mon = StressMonitor(cfg)
    mon.start_session("2025-01-06")
    mon.update("SPY", close=100.0, open=100.0, spread_bps=1.0)
    mon.start_session("2025-01-07")
    st = mon.update("SPY", open=103.0, close=103.0, spread_bps=1.0)
    assert st.gap_breach and st.gap_pct >= 0.02
    assert not st.circuit_breaker  # 3% is below 7%

    cfg2 = load_config("backtest", apply_env=False)
    mon2 = StressMonitor(cfg2)
    mon2.start_session("2025-01-06")
    for sp in [1.0, 1.0, 1.0, 1.0]:
        st = mon2.update("QQQ", close=100.0, open=100.0, spread_bps=sp)
    assert not st.spread_widening
    st = mon2.update("QQQ", close=100.0, open=100.0, spread_bps=4.0)
    assert st.spread_widening and st.stressed

    mon3 = StressMonitor(cfg2)
    mon3.start_session("2025-01-06")
    mon3.update("SPY", close=100.0, open=100.0)
    mon3.start_session("2025-01-07")
    st = mon3.update("SPY", open=92.0, close=92.0)
    assert st.circuit_breaker and st.halted
    lim = cb.RiskLimits()
    lim.max_order_shares = 1000
    lim.max_participation_pct_adv = 0.1
    mon3.apply_to_limits(lim)
    assert lim.new_entries_allowed is False
    eng = cb.RiskEngine(lim)
    mv = _mv(); mv.adv = 1e6
    res = eng.check(_order_req(qty=1), _av(), mv)
    assert not res.approved and "NEW_ENTRIES_BLOCKED" in list(res.violations)


# -------------------------------------------------------------------- mode guard
def _live_cfg(cfg, tmp_path):
    live = load_config("live", apply_env=False)
    c = deep_merge(live, cfg)
    c["mode"] = "LIVE"
    return c


def _passing_gate(days=30):
    return {
        "passed": True, "trading_days": days, "live_data_sessions": days,
        "risk_breaches": 0, "unresolved_kill_switches": 0, "generated_at": "2025-06-30T20:00:00+00:00",
    }


def test_mode_guard_requires_explicit_live_flags_and_passing_paper_gate(cfg, tmp_path):
    c = _live_cfg(cfg, tmp_path)
    g = ModeGuard(c)
    blockers = g.live_blockers()
    assert any("live.enabled" in b for b in blockers)
    assert any("live.acknowledge_risk" in b for b in blockers)
    assert any("paper gate report missing" in b for b in blockers)
    with pytest.raises(ModeError):
        g.verify()

    c["live"]["enabled"] = True
    assert any("acknowledge_risk" in b for b in ModeGuard(c).live_blockers())
    c["live"]["acknowledge_risk"] = True
    assert any("paper gate report missing" in b for b in ModeGuard(c).live_blockers())

    report_dir = get_path(c, "reports_dir")
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "paper_gate.json").write_text(json.dumps(_passing_gate(30)), encoding="utf-8")
    g = ModeGuard(c)
    assert g.live_blockers() == []
    g.verify()
    assert g.allowed()

    # 29 days is not enough
    (report_dir / "paper_gate.json").write_text(json.dumps(_passing_gate(29)), encoding="utf-8")
    assert any("trading days" in b for b in ModeGuard(c).live_blockers())
    ok, why = gate_report_passes({"passed": False, "trading_days": 30}, c)
    assert not ok and why


def test_mode_guard_backtest_paper_allowed_and_starter_size_caps(cfg, tmp_path):
    assert ModeGuard(cfg).allowed()  # mode BACKTEST
    p = load_config("paper", apply_env=False)
    assert ModeGuard(p).allowed()
    assert not ModeGuard(p).live_blockers() == []  # paper config is not LIVE

    c = _live_cfg(cfg, tmp_path)
    c["live"]["enabled"] = True
    c["live"]["acknowledge_risk"] = True
    g = ModeGuard(c)
    base = build_risk_limits(c)
    limited, symbols = g.starter_size(base)
    assert symbols == ["SPY", "QQQ"]
    assert limited.max_order_shares == 1.0
    assert limited.max_shares_per_symbol == 5.0
    assert limited.max_notional_per_symbol == 5000.0
    assert limited.max_gross_exposure == 5000.0
    assert limited.max_net_exposure <= 5000.0
    # Backtest mode does not alter limits
    lim_bt, syms_bt = ModeGuard(cfg).starter_size(base)
    assert syms_bt == []
    assert lim_bt.max_order_shares == pytest.approx(base.max_order_shares)
