"""Tests for the Phase 2 backtest engine, simulated broker, accounting and persistence."""

from __future__ import annotations

import json
import math
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from etf_system.backtest import BacktestEngine, load_backtest_inputs, run_backtest
from etf_system.backtest.broker import MarketSnapshot, SimBroker, build_risk_limits
from etf_system.config import load_config
from etf_system.data.ingest import ingest_synthetic
from etf_system.data.store import DataWarehouse
from etf_system.events import EventCalendar, ScheduledEvent
from etf_system.timeutils import ExchangeCalendar

TS0 = pd.Timestamp("2025-01-02 14:31", tz="UTC")


# ------------------------------------------------------------------ fixtures / helpers
@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    """One isolated warehouse shared by read-only engine tests.

    Six sessions of SPY+QQQ synthetic data (2025-01-07..2025-01-14), no
    scheduled macro events or corporate actions in this window.
    """
    root = tmp_path_factory.mktemp("bt_synth")
    cfg = load_config("backtest", apply_env=False)
    cfg["paths"].update({
        "data_dir": str(root / "data"),
        "parquet_dir": str(root / "data" / "parquet"),
        "warehouse": str(root / "data" / "warehouse.duckdb"),
        "reports_dir": str(root / "reports"),
        "state_dir": str(root / "data" / "state"),
        "raw_dir": str(root / "data" / "raw"),
    })
    wh = DataWarehouse.from_config(cfg)
    ingest_synthetic(wh, cfg, symbols=["SPY", "QQQ"], n_days=6, end_date="2025-01-14", seed=5)
    try:
        yield cfg, wh
    finally:
        wh.close()


def _run(synth, strategy: str, **kwargs):
    cfg, wh = synth
    params = dict(write_results=False, symbols=["SPY"])
    params.update(kwargs)
    return BacktestEngine(cfg, wh, strategy=strategy, **params).run()


def _raw_bars(wh, symbol: str):
    df = wh.sql.query_df(
        f"SELECT ts_utc, open, high, low, close, volume FROM bars "
        f"WHERE symbol = '{symbol}' AND is_adjusted = FALSE ORDER BY ts_utc"
    )
    df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True)
    return df


def _snap(**overrides) -> MarketSnapshot:
    base = dict(
        bar_ts=TS0, fill_ts=TS0, bar_open=100.0, bid=99.99, ask=100.01, last_price=100.0,
        adv=1_000_000.0, sigma_daily=0.01, bar_range_pct=0.002, quote_ts=TS0, quote_age_sec=0.05,
        event_blackout=False,
    )
    base.update(overrides)
    return MarketSnapshot(**base)


def _broker(cfg, *, starting_cash=100_000.0, include_costs=False, limits=None, **kwargs):
    return SimBroker(
        cfg, starting_cash=starting_cash, include_costs=include_costs,
        risk_limits=limits or build_risk_limits(cfg), **kwargs,
    )


def _limits(cfg, **overrides):
    lim = build_risk_limits(cfg)
    for k, v in overrides.items():
        setattr(lim, k, v)
    return lim


# ------------------------------------------------------------------ accounting
def test_buy_and_hold_buys_at_first_eligible_bar_no_costs_equity_matches_ledger(synth):
    cfg, wh = synth
    res = _run(
        synth, "buy_and_hold", symbols=["SPY"], warmup_bars=0, flatten_at_close=False,
        latency_ms=50, include_costs=False,
    )
    raw = _raw_bars(wh, "SPY")
    first_close = float(raw["close"].iloc[0])
    qty = math.floor(95_000.0 / first_close)

    assert len(res.orders) == 1 and len(res.fills) == 1
    order = res.orders.iloc[0]
    fill = res.fills.iloc[0]
    assert order["status"] == "FILLED" and order["side"] == "BUY" and order["is_entry"]
    assert order["qty"] == pytest.approx(qty) and fill["qty"] == pytest.approx(qty)
    assert order["symbol"] == "SPY" and fill["symbol"] == "SPY"
    assert fill["commission"] == 0.0 and fill["fees"] == 0.0 and fill["slippage"] == 0.0

    # The first session has no prior-session ADV, so orders start on the second
    # session (2025-01-08). A decision at bar close arrives 50 ms after the next bar
    # open; the opening entry window (09:35 decision time) delays the first fill to
    # the 09:35 ET bar.
    fill_ts = pd.Timestamp(fill["ts_utc"])
    order_ts = pd.Timestamp(order["ts_utc"])
    fill_bar_ts = fill_ts - pd.Timedelta(milliseconds=50)
    assert fill_bar_ts == pd.Timestamp("2025-01-08 14:35:00", tz="UTC")  # 09:35 ET
    assert order_ts == fill_bar_ts
    assert fill_ts - order_ts == pd.Timedelta(milliseconds=50)
    idx = int(raw.index[raw["ts_utc"] == fill_bar_ts][0])
    assert raw["ts_utc"].iloc[idx - 5].tz_convert("America/New_York").strftime("%H:%M") == "09:30"
    # No costs -> fill at quote mid (synthetic quote is 1 cent around the bar open reference).
    assert float(fill["price"]) > 0.0

    # Equity: flat cash before the fill, then cash + qty * raw close at every bar.
    eq = res.equity["equity"].to_numpy(dtype=float)
    assert np.allclose(eq[:idx], 100_000.0)
    expected = 100_000.0 - qty * float(fill["price"]) + qty * raw["close"].to_numpy(dtype=float)[idx:]
    assert np.allclose(eq[idx:], expected, rtol=1e-9, atol=1e-6)
    assert float(res.equity["cash"].iloc[-1]) == pytest.approx(100_000.0 - qty * float(fill["price"]))
    assert float(res.equity["gross_exposure"].iloc[-1]) == pytest.approx(qty * float(raw["close"].iloc[-1]))

    # Portfolio EOD rows: one per session plus one per held symbol; flat at every session end (not flattening).
    port = res.pnl_eod[res.pnl_eod["symbol"] == "PORTFOLIO"]
    assert len(port) == 6
    assert float(port.iloc[-1]["equity"]) == pytest.approx(float(res.equity["equity"].iloc[-1]))
    assert float(port.iloc[-1]["net_pnl"]) == pytest.approx(float(res.equity["equity"].iloc[-1]) - 100_000.0)
    # Held from the second session (2025-01-08) through the end: five EOD snapshots.
    assert len(res.positions_eod) == 5 and (res.positions_eod["symbol"] == "SPY").all()
    assert np.allclose(res.positions_eod["qty"].to_numpy(dtype=float), qty)
    rt = res.positions_eod.iloc[-1]
    assert float(rt["market_price"]) == pytest.approx(float(raw["close"].iloc[-1]))
    assert float(rt["market_value"]) == pytest.approx(qty * float(raw["close"].iloc[-1]))


def test_costs_reduce_equity_and_buy_crosses_the_spread(synth):
    common = dict(symbols=["SPY"], warmup_bars=0, flatten_at_close=False, latency_ms=50)
    free = _run(synth, "buy_and_hold", include_costs=False, **common)
    paid = _run(synth, "buy_and_hold", include_costs=True, **common)
    assert len(free.fills) == len(paid.fills) == 1
    assert float(paid.fills.iloc[0]["price"]) > float(free.fills.iloc[0]["price"])
    assert float(paid.fills.iloc[0]["commission"]) > 0.0
    assert float(paid.fills.iloc[0]["slippage"]) > 0.0
    assert float(paid.metrics["total_costs"]) > 0.0
    assert float(paid.metrics["total_implicit_costs"]) > 0.0
    assert float(paid.metrics["ending_equity"]) < float(free.metrics["ending_equity"])
    # commission reconcile with the C++ OMS-reported explicit fees
    assert float(paid.metrics["total_commission"] + paid.metrics["total_regulatory_fees"]) == pytest.approx(
        float(paid.fills["commission"].sum() + paid.fills["fees"].sum())
    )
    assert "sharpe" in paid.metrics and "benchmark_return" in paid.metrics
    assert paid.metrics["data_source"] == "synthetic"


def test_flatten_at_close_exits_before_the_close_and_leaves_eod_flat(synth):
    res = _run(
        synth, "buy_and_hold", symbols=["SPY"], warmup_bars=0, flatten_at_close=True,
        latency_ms=0, include_costs=False,
    )
    assert len(res.fills) >= 2
    assert (res.orders["status"] == "FILLED").all()
    assert res.fills.iloc[0]["side"] == "BUY" and res.fills.iloc[-1]["side"] == "SELL"
    assert float(res.fills["qty"].iloc[-1]) == pytest.approx(float(res.fills["qty"].iloc[0]))
    assert res.positions_eod.empty  # every session ends flat
    assert res.orders["reason"].str.contains("flatten_at_close").any()
    assert (res.orders.loc[res.orders["reason"].str.contains("flatten_at_close"), "is_entry"] == False).all()  # noqa: E712
    # With zero costs the round trip's net PnL is purely the price move; cash never negative.
    assert float(res.metrics["net_pnl"]) == pytest.approx(
        float(res.equity["equity"].iloc[-1]) - 100_000.0
    )
    assert (res.equity["cash"] >= -1e-6).all()
    assert float(res.equity["gross_exposure"].iloc[-1]) == pytest.approx(0.0)


def test_sma_cross_produces_round_trips_and_is_flat_at_each_session_end(synth):
    res = _run(
        synth, "sma_cross", symbols=["SPY"], warmup_bars=0, flatten_at_close=True,
        latency_ms=50, include_costs=True,
    )
    assert len(res.fills) >= 4
    assert len(res.round_trips) >= 2
    assert int(res.metrics["trades"]) == len(res.round_trips)
    assert res.metrics["win_rate"] is not None
    assert len(res.positions_eod) == 0
    # No liquidity-data warmup rejections once prior-session volume exists.
    rej = res.risk_events[res.risk_events["action"] == "rejected"]
    assert not rej["rule"].str.contains("NO_ADV_LIQUIDITY_DATA").any()
    # Every rejected order is also logged in orders (never dropped silently).
    assert int((res.orders["status"] == "REJECTED").sum()) == len(rej)
    # Trades are attributed to the strategy.
    assert set(res.round_trips["strategy"].unique()) == {"sma_cross"}


def test_engine_is_deterministic_for_a_fixed_run_id(synth):
    kw = dict(symbols=["SPY"], warmup_bars=0, flatten_at_close=True, latency_ms=50,
              include_costs=True, run_id="DET-RUN")
    a = _run(synth, "sma_cross", **kw)
    b = _run(synth, "sma_cross", **kw)
    pd.testing.assert_frame_equal(a.orders, b.orders)
    pd.testing.assert_frame_equal(a.fills, b.fills)
    pd.testing.assert_frame_equal(a.equity, b.equity)
    pd.testing.assert_frame_equal(a.risk_events, b.risk_events)
    assert json.dumps(a.metrics, sort_keys=True) == json.dumps(b.metrics, sort_keys=True)
    # Fill ids are run-scoped and sequential.
    assert list(a.fills["fill_id"]) == [f"DET-RUN-F-{i:06d}" for i in a.orders.index[a.orders["status"] == "FILLED"] + 1]
    assert set(a.orders["order_id"]) == {f"DET-RUN-O-{i:06d}" for i in range(1, len(a.orders) + 1)}


def test_engine_blocks_new_entries_in_scheduled_event_blackout(synth):
    cfg, wh = synth
    bundle = load_backtest_inputs(
        wh, cfg, symbols=["SPY"], start_date="2025-01-07", end_date="2025-01-08",
    )
    # Event at 2025-01-08 14:34 UTC (09:34 ET) with default 15m pre / 30m post
    # blackout blocks entries through 15:04 UTC. The first session's orders are
    # already skipped for lack of ADV, so the first eligible fill is the 10:04 ET
    # bar on 2025-01-08.
    bundle.events = EventCalendar([
        ScheduledEvent(datetime(2025, 1, 8, 14, 34, tzinfo=timezone.utc), "TEST", "high", "test event")
    ])
    res = BacktestEngine(
        cfg, wh, strategy="buy_and_hold", symbols=["SPY"], starting_cash=100_000.0,
        warmup_bars=0, flatten_at_close=False, latency_ms=50, include_costs=False,
        write_results=False, inputs=bundle,
    ).run()
    assert len(res.fills) == 1
    assert pd.Timestamp(res.fills.iloc[0]["ts_utc"]) == pd.Timestamp("2025-01-08 15:04:00.050", tz="UTC")
    rej = res.orders[res.orders["status"] == "REJECTED"]
    assert len(rej) >= 1 and rej["reject_reason"].str.contains("EVENT_BLACKOUT").all()
    assert res.risk_events["rule"].str.contains("EVENT_BLACKOUT").any()
    # disabling the blackout fills earlier in the same window
    bundle2 = load_backtest_inputs(
        wh, cfg, symbols=["SPY"], start_date="2025-01-07", end_date="2025-01-08",
    )
    res2 = BacktestEngine(
        cfg, wh, strategy="buy_and_hold", symbols=["SPY"], starting_cash=100_000.0,
        warmup_bars=0, flatten_at_close=False, latency_ms=50, include_costs=False,
        write_results=False, inputs=bundle2, event_blackout=False,
    ).run()
    assert pd.Timestamp(res2.fills.iloc[0]["ts_utc"]) < pd.Timestamp(res.fills.iloc[0]["ts_utc"])
    assert pd.Timestamp(res2.fills.iloc[0]["ts_utc"]) == pd.Timestamp("2025-01-08 14:35:00.050", tz="UTC")


# ------------------------------------------------------------ corporate actions in engine
def test_engine_applies_cash_dividend_to_open_position(cfg, warehouse):
    ingest_synthetic(warehouse, cfg, symbols=["SPY"], n_days=7, end_date="2025-03-24", seed=5)
    res = BacktestEngine(
        cfg, warehouse, strategy="buy_and_hold", symbols=["SPY"], starting_cash=100_000.0,
        warmup_bars=0, flatten_at_close=False, latency_ms=0, include_costs=False,
        write_results=False,
    ).run()
    assert len(res.fills) == 1
    fill = res.fills.iloc[0]
    qty = float(fill["qty"])
    assert qty == pytest.approx(math.floor(95_000.0 / float(_raw_bars(warehouse, "SPY")["close"].iloc[0])))
    ca = res.risk_events[res.risk_events["rule"] == "CORPORATE_ACTION"]
    assert len(ca) == 1
    assert str(ca.iloc[0]["symbol"]) == "SPY"
    details = json.loads(ca.iloc[0]["details_json"])
    assert details["action"] == "dividend" and details["cash_per_share"] == pytest.approx(1.70)
    assert details["amount"] == pytest.approx(qty * 1.70)
    assert str(ca.iloc[0]["session_date"]).startswith("2025-03-21")
    # Dividend cash is included in ending equity (total return research vs raw execution + cash).
    last_close = float(_raw_bars(warehouse, "SPY")["close"].iloc[-1])
    expected = 100_000.0 - qty * float(fill["price"]) + qty * last_close + qty * 1.70
    assert float(res.equity["equity"].iloc[-1]) == pytest.approx(expected, abs=0.02)
    # No spurious orders from the dividend.
    assert len(res.orders) == 1
    assert res.positions_eod["qty"].iloc[-1] == pytest.approx(qty)
    # One pnl row per session for the held symbol plus the portfolio row.
    port = res.pnl_eod[res.pnl_eod["symbol"] == "PORTFOLIO"]
    assert len(port) == 7


def test_engine_applies_split_and_continues_raw_accounting(cfg, warehouse):
    ingest_synthetic(warehouse, cfg, symbols=["XLK"], n_days=6, end_date="2025-04-17", seed=5)
    res = BacktestEngine(
        cfg, warehouse, strategy="buy_and_hold", symbols=["XLK"], starting_cash=100_000.0,
        warmup_bars=0, flatten_at_close=False, latency_ms=0, include_costs=False,
        write_results=False,
    ).run()
    raw = _raw_bars(warehouse, "XLK")
    qty = math.floor(95_000.0 / float(raw["close"].iloc[0]))
    ca = res.risk_events[res.risk_events["rule"] == "CORPORATE_ACTION"]
    assert len(ca) == 1
    assert str(ca.iloc[0]["session_date"]).startswith("2025-04-15")
    details = json.loads(ca.iloc[0]["details_json"])
    assert details["action"] == "split" and details["ratio"] == pytest.approx(2.0)
    assert details["qty_after"] == pytest.approx(2.0 * qty)
    assert details["avg_price_after"] > 0.0

    # After the split the position is 2*qty; the unchanged target causes a
    # risk-reducing sell of qty shares at the next bar. Final position is qty.
    fills = res.fills
    assert list(fills["side"]) == ["BUY", "SELL"]
    assert float(fills["qty"].iloc[0]) == pytest.approx(qty)
    assert float(fills["qty"].iloc[1]) == pytest.approx(qty)
    sell_ts = pd.Timestamp(fills["ts_utc"].iloc[1]).tz_convert("America/New_York")
    assert sell_ts.date() == date(2025, 4, 15)
    assert res.positions_eod["qty"].iloc[-1] == pytest.approx(qty)

    last_close = float(raw["close"].iloc[-1])
    buy_px = float(fills["price"].iloc[0])
    sell_px = float(fills["price"].iloc[1])
    expected_cash = 100_000.0 - qty * buy_px + qty * sell_px
    expected_equity = expected_cash + qty * last_close
    assert float(res.equity["cash"].iloc[-1]) == pytest.approx(expected_cash, abs=0.02)
    assert float(res.equity["equity"].iloc[-1]) == pytest.approx(expected_equity, abs=0.02)
    # Equity does not jump discontinuously across the split session boundary.
    eq = res.equity.copy()
    eq["ts_et"] = eq["ts_utc"].dt.tz_convert("America/New_York")
    pre = float(eq[eq["ts_et"].dt.date == date(2025, 4, 14)]["equity"].iloc[-1])
    first_ex = float(eq[eq["ts_et"].dt.date == date(2025, 4, 15)]["equity"].iloc[0])
    assert abs(first_ex / pre - 1.0) < 0.02


# ------------------------------------------------------------------ persistence
def test_backtest_persists_reports_and_sql_tables(cfg, warehouse):
    ingest_synthetic(warehouse, cfg, symbols=["SPY"], n_days=2, end_date="2025-01-08", seed=5)
    res = run_backtest(
        cfg, warehouse, strategy="buy_and_hold", symbols=["SPY"], starting_cash=100_000.0,
        warmup_bars=0, flatten_at_close=False, latency_ms=50, include_costs=True,
        run_id="BT-PERSIST-1",
    )
    rdir = Path(res.report_dir)
    assert res.report_path == str(rdir / "summary.md")
    for name in ("summary.md", "metrics.json", "run_config.json", "equity.csv", "trades.csv", "orders.csv",
                 "fills.csv", "signals.csv", "risk_events.csv"):
        assert (rdir / name).exists(), name
    summary = (rdir / "summary.md").read_text(encoding="utf-8")
    assert "Backtest report: buy_and_hold" in summary and "Synthetic data" in summary
    saved_metrics = json.loads((rdir / "metrics.json").read_text(encoding="utf-8"))
    assert saved_metrics["ending_equity"] == pytest.approx(res.metrics["ending_equity"])
    run_cfg = json.loads((rdir / "run_config.json").read_text(encoding="utf-8"))
    assert run_cfg["strategy"] == "buy_and_hold" and run_cfg["symbols"] == ["SPY"]

    q = warehouse.sql.query_one
    assert int(q("SELECT COUNT(*) FROM backtest_runs WHERE run_id = 'BT-PERSIST-1'")) == 1
    row = warehouse.sql.query_df("SELECT * FROM backtest_runs WHERE run_id = 'BT-PERSIST-1'").iloc[0]
    assert row["strategy"] == "buy_and_hold" and str(row["start_date"]).startswith("2025-01-07")
    assert row["report_path"] == res.report_path
    assert json.loads(row["metrics_json"])["net_pnl"] == pytest.approx(res.metrics["net_pnl"])
    assert int(q("SELECT COUNT(*) FROM orders WHERE order_id LIKE 'BT-PERSIST-1-%'")) == len(res.orders)
    assert int(q("SELECT COUNT(*) FROM fills WHERE fill_id LIKE 'BT-PERSIST-1-%'")) == len(res.fills) == 1
    assert int(q("SELECT COUNT(*) FROM signals WHERE signal_id LIKE 'BT-PERSIST-1-%'")) == len(res.signals) >= 1
    assert int(q("SELECT COUNT(*) FROM pnl WHERE strategy = 'buy_and_hold' AND mode = 'backtest'")) == len(res.pnl_eod)
    assert int(q("SELECT COUNT(*) FROM pnl WHERE strategy = 'buy_and_hold' AND symbol = 'PORTFOLIO'")) == 2
    assert int(q("SELECT COUNT(*) FROM positions WHERE strategy = 'buy_and_hold'")) == len(res.positions_eod) == 1

    # Signal log records only action changes and carries feature context.
    assert (res.signals["side"] == "BUY").sum() == 1
    assert res.signals["side"].iloc[0] == "BUY"
    feat = json.loads(res.signals.iloc[0]["features_json"])
    assert "spread_bps" in feat and "book_imbalance" in feat
    assert all(np.isfinite(v) for v in feat.values())
    # Parquet reports exist alongside SQL.
    assert (Path(cfg["paths"]["reports_dir"]) / "BT-PERSIST-1" / "equity.csv").exists()


# ---------------------------------------------------------- broker risk / settlement
def test_broker_rejects_naked_short_and_tracks_settlement(cfg):
    b = _broker(cfg, starting_cash=10_500.0)
    buy = b.execute(run_id="T1", symbol="SPY", side=0, qty=100, snap=_snap())
    assert buy.approved and buy.filled_qty == 100 and buy.price == pytest.approx(100.0)
    assert b.settled_cash == pytest.approx(500.0)
    assert b.oms.cash() == pytest.approx(500.0)

    # Selling 200 when only 100 long would open a short: blocked in every short-related rule.
    naked = b.execute(run_id="T1", symbol="SPY", side=1, qty=200,
                      snap=_snap(fill_ts=TS0 + pd.Timedelta(seconds=1)))
    assert not naked.approved and naked.status == "rejected" and naked.filled_qty == 0.0
    joined = ",".join(naked.violations)
    assert "SHORT_SELLING_DISABLED" in joined and "SHORT_NOT_ALLOWED_IN_CASH_ACCOUNT" in joined
    assert "NO_BORROW_AVAILABLE" in joined
    assert b.oms.position_qty("SPY") == pytest.approx(100.0)

    # Closing the long is allowed, but proceeds are unsettled (T+1) and cannot fund a new buy.
    sell = b.execute(run_id="T1", symbol="SPY", side=1, qty=100,
                     snap=_snap(fill_ts=TS0 + pd.Timedelta(seconds=2)))
    assert sell.approved and sell.filled_qty == 100
    assert b.oms.position_qty("SPY") == pytest.approx(0.0)
    assert b.oms.cash() == pytest.approx(10_500.0)       # total cash credited
    assert b.settled_cash == pytest.approx(500.0)        # but sale proceeds are unsettled
    assert len(b.unsettled_queue) == 1 and b.unsettled_queue[0][0] == date(2025, 1, 3)

    blocked = b.execute(run_id="T1", symbol="SPY", side=0, qty=50,
                        snap=_snap(fill_ts=TS0 + pd.Timedelta(seconds=3)))
    assert not blocked.approved
    assert any(v in ("INSUFFICIENT_BUYING_POWER", "INSUFFICIENT_SETTLED_CASH") for v in blocked.violations)
    assert b.oms.position_qty("SPY") == pytest.approx(0.0)

    # Settlement on the next trading day releases the proceeds.
    b.settle_proceeds(date(2025, 1, 3))
    assert b.settled_cash == pytest.approx(10_500.0) and not b.unsettled_queue
    ok = b.execute(run_id="T1", symbol="SPY", side=0, qty=50,
                   snap=_snap(fill_ts=pd.Timestamp("2025-01-03 14:31", tz="UTC")))
    assert ok.approved and b.oms.position_qty("SPY") == pytest.approx(50.0)
    assert b.settled_cash == pytest.approx(10_500.0 - 5_000.0)

    # Rejected orders and fills are all recorded in the C++ OMS.
    assert len(b.oms.all_orders()) == 5
    events = b.drain_events()
    rejected = [e for e in events if e["action"] == "rejected"]
    assert len(rejected) == 2
    assert sum("SHORT_SELLING_DISABLED" in e["rule"] for e in rejected) == 1
    # The blocked follow-on purchase is rejected for both buying power and settled cash.
    blocked_ev = [e for e in rejected if "INSUFFICIENT_BUYING_POWER" in e["rule"].split(",")]
    assert len(blocked_ev) == 1 and "INSUFFICIENT_SETTLED_CASH" in blocked_ev[0]["rule"].split(",")


def test_broker_quote_quality_blackout_and_kill_switch(cfg):
    b = _broker(cfg)
    stale = b.execute(run_id="Q", symbol="SPY", side=0, qty=10, snap=_snap(quote_age_sec=10.0))
    assert not stale.approved and "STALE_QUOTE" in stale.violations
    no_quote = b.execute(run_id="Q", symbol="SPY", side=0, qty=10,
                         snap=_snap(bid=float("nan"), ask=float("nan"), quote_age_sec=1e6))
    assert not no_quote.approved and "NO_MARKET_QUOTE" in no_quote.violations
    wide = b.execute(run_id="Q", symbol="SPY", side=0, qty=10,
                     snap=_snap(bid=99.0, ask=101.0, fill_ts=TS0 + pd.Timedelta(seconds=1)))
    assert not wide.approved and "SPREAD_TOO_WIDE" in wide.violations

    blackout = b.execute(run_id="Q", symbol="SPY", side=0, qty=10, is_entry=True,
                         snap=_snap(event_blackout=True, fill_ts=TS0 + pd.Timedelta(seconds=2)))
    assert not blackout.approved and "EVENT_BLACKOUT" in blackout.violations
    # Risk-reducing exits are allowed during an event blackout.
    b.execute(run_id="Q", symbol="SPY", side=0, qty=10, snap=_snap(fill_ts=TS0 + pd.Timedelta(seconds=3)))
    exit_ok = b.execute(run_id="Q", symbol="SPY", side=1, qty=10, is_entry=False,
                        snap=_snap(event_blackout=True, fill_ts=TS0 + pd.Timedelta(seconds=4)))
    assert exit_ok.approved and exit_ok.filled_qty == 10
    assert b.oms.position_qty("SPY") == pytest.approx(0.0)

    b.risk.set_kill_switch(True, "unit test")
    killed = b.execute(run_id="Q", symbol="SPY", side=0, qty=10,
                       snap=_snap(fill_ts=TS0 + pd.Timedelta(seconds=5)))
    assert not killed.approved and "KILL_SWITCH_ACTIVE" in killed.violations
    b.risk.set_kill_switch(False)
    after_reset = b.execute(run_id="Q", symbol="SPY", side=0, qty=10,
                            snap=_snap(fill_ts=TS0 + pd.Timedelta(seconds=10)))
    assert after_reset.approved and b.oms.position_qty("SPY") == pytest.approx(10.0)


def test_broker_duplicate_and_rate_limits(cfg):
    b = _broker(cfg, limits=_limits(cfg, max_orders_per_minute=2))
    first = b.execute(run_id="R", symbol="SPY", side=0, qty=10, snap=_snap())
    assert first.approved
    dup = b.execute(run_id="R", symbol="SPY", side=0, qty=10,
                    snap=_snap(fill_ts=TS0 + pd.Timedelta(seconds=1)))
    assert not dup.approved and "DUPLICATE_ORDER" in dup.violations
    second = b.execute(run_id="R", symbol="SPY", side=0, qty=11,
                       snap=_snap(fill_ts=TS0 + pd.Timedelta(seconds=2)))
    assert second.approved
    third = b.execute(run_id="R", symbol="SPY", side=0, qty=12,
                      snap=_snap(fill_ts=TS0 + pd.Timedelta(seconds=3)))
    assert not third.approved and "RATE_LIMIT_ORDERS_PER_MINUTE" in third.violations
    # After the rolling minute elapses, orders are accepted again.
    later = b.execute(run_id="R", symbol="SPY", side=0, qty=12,
                      snap=_snap(fill_ts=TS0 + pd.Timedelta(seconds=62)))
    assert later.approved


def test_broker_order_position_exposure_and_participation_limits(cfg):
    # Participation cap adjusts size down and records the adjustment.
    adv = 100_000.0
    b = _broker(cfg, limits=_limits(cfg, max_participation_pct_adv=0.0001, max_orders_per_minute=100))
    out = b.execute(run_id="L", symbol="SPY", side=0, qty=100, snap=_snap(adv=adv))
    assert out.approved and out.filled_qty == pytest.approx(10.0)  # floor(100000*0.0001)
    assert "PARTICIPATION_CAP" in out.adjustments and out.requested_qty == 100.0
    assert b.oms.position_qty("SPY") == pytest.approx(10.0)
    events = b.drain_events()
    assert any(e["action"] == "adjusted" and "PARTICIPATION_CAP" in e["rule"] for e in events)

    # Order-level hard limits reject rather than adjust.
    over_shares = _broker(cfg, limits=_limits(cfg, max_order_shares=50, max_orders_per_minute=100))
    r = over_shares.execute(run_id="L", symbol="SPY", side=0, qty=100, snap=_snap())
    assert not r.approved and "MAX_ORDER_SHARES" in r.violations

    over_notional = _broker(cfg, limits=_limits(cfg, max_order_notional=5_000, max_orders_per_minute=100))
    r = over_notional.execute(run_id="L", symbol="SPY", side=0, qty=100, snap=_snap())
    assert not r.approved and "MAX_ORDER_NOTIONAL" in r.violations

    per_symbol = _broker(cfg, limits=_limits(cfg, max_shares_per_symbol=50, max_orders_per_minute=100))
    r = per_symbol.execute(run_id="L", symbol="SPY", side=0, qty=100, snap=_snap())
    assert not r.approved and "MAX_SHARES_PER_SYMBOL" in r.violations

    gross = _broker(cfg, limits=_limits(cfg, max_gross_exposure=5_000, max_orders_per_minute=100))
    r = gross.execute(run_id="L", symbol="SPY", side=0, qty=100, snap=_snap())
    assert not r.approved and "MAX_GROSS_EXPOSURE" in r.violations

    # Exposure limits only block risk-increasing orders, so an oversized rejected
    # order leaves the account unchanged and a small order still fits.
    assert gross.oms.position_qty("SPY") == pytest.approx(0.0)
    ok = gross.execute(run_id="L", symbol="SPY", side=0, qty=40,
                       snap=_snap(fill_ts=TS0 + pd.Timedelta(seconds=1)))
    assert ok.approved and gross.oms.position_qty("SPY") == pytest.approx(40.0)

    # Correlated-group and sector concentration limits.
    inst = pd.DataFrame([{"symbol": "SPY", "sector": "Broad", "group_name": "sp500"},
                         {"symbol": "IVV", "sector": "Broad", "group_name": "sp500"}])
    conc = _broker(cfg, instruments=inst, limits=_limits(
        cfg, max_sector_exposure=8_000, max_correlated_group_exposure=8_000, max_orders_per_minute=100,
    ))
    conc.set_mark("SPY", 100.0)
    conc.set_mark("IVV", 100.0)
    first = conc.execute(run_id="L", symbol="SPY", side=0, qty=70, snap=_snap())
    assert first.approved
    second = conc.execute(run_id="L", symbol="IVV", side=0, qty=20,
                          snap=_snap(fill_ts=TS0 + pd.Timedelta(seconds=1)))
    assert not second.approved
    assert "MAX_SECTOR_CONCENTRATION" in second.violations
    assert "MAX_CORRELATED_GROUP_EXPOSURE" in second.violations
    # A different sector/group is not constrained by SPY's group exposure.
    conc2 = _broker(cfg, instruments=inst.assign(sector=["Broad", "Energy"], group_name=["sp500", "energy"]),
                    limits=_limits(cfg, max_sector_exposure=8_000, max_correlated_group_exposure=8_000,
                                   max_orders_per_minute=100))
    conc2.set_mark("SPY", 100.0)
    conc2.set_mark("IVV", 100.0)
    assert conc2.execute(run_id="L", symbol="SPY", side=0, qty=70, snap=_snap()).approved
    assert conc2.execute(run_id="L", symbol="IVV", side=0, qty=20,
                         snap=_snap(fill_ts=TS0 + pd.Timedelta(seconds=1))).approved


def test_broker_zero_adv_and_no_liquidity_rejected(cfg):
    b = _broker(cfg)
    r = b.execute(run_id="A", symbol="SPY", side=0, qty=10, snap=_snap(adv=0.0))
    assert not r.approved and "NO_ADV_LIQUIDITY_DATA" in r.violations
    tiny = _broker(cfg, limits=_limits(cfg, max_participation_pct_adv=0.00001))
    r = tiny.execute(run_id="A", symbol="SPY", side=0, qty=10, snap=_snap(adv=1_000.0))  # cap floor = 0
    assert not r.approved and "ADV_CAP_ZERO" in r.violations


def test_broker_corporate_actions_update_positions_cash_and_marks(cfg):
    cal = ExchangeCalendar()
    # --- split
    b = _broker(cfg, starting_cash=100_000.0, calendar=cal)
    b.set_mark("SPY", 100.0)
    r = b.execute(run_id="CA", symbol="SPY", side=0, qty=100, snap=_snap())
    assert r.approved
    assert b.oms.position_qty("SPY") == pytest.approx(100.0)
    assert b.oms.cash() == pytest.approx(90_000.0)
    ex_ts = pd.Timestamp("2025-01-03 14:30", tz="UTC")
    ev = b.apply_corporate_action("SPY", "split", 2.0, date(2025, 1, 3), ex_ts)
    assert ev is not None and ev["rule"] == "CORPORATE_ACTION"
    pos = b.oms.position("SPY")
    assert float(pos.qty) == pytest.approx(200.0)
    assert float(pos.avg_price) == pytest.approx(50.0)
    assert b.marks["SPY"] == pytest.approx(50.0)
    assert b.oms.cash() == pytest.approx(90_000.0)  # splits do not change cash
    assert b.oms.equity() == pytest.approx(100_000.0)
    # splitting a flat symbol is a no-op
    assert b.apply_corporate_action("QQQ", "split", 2.0, date(2025, 1, 3), ex_ts) is None

    # --- cash dividend: total cash credited immediately, settled cash withheld until T+1
    b2 = _broker(cfg, starting_cash=11_000.0, calendar=cal)
    b2.set_mark("SPY", 100.0)
    b2.execute(run_id="CA", symbol="SPY", side=0, qty=100, snap=_snap())
    assert b2.settled_cash == pytest.approx(1_000.0)
    ex_date = date(2025, 1, 2)  # next trading day is 2025-01-03
    ev = b2.apply_corporate_action("SPY", "dividend", 1.70, ex_date, TS0)
    assert ev is not None
    assert b2.oms.position_qty("SPY") == pytest.approx(100.0)
    assert b2.oms.cash() == pytest.approx(1_170.0)
    assert b2.settled_cash == pytest.approx(1_000.0 - 170.0)
    assert b2.unsettled_queue and b2.unsettled_queue[0][0] == date(2025, 1, 3)
    # $900 order: total cash of $1,170 could cover it, but only $830 is settled.
    blocked = b2.execute(run_id="CA", symbol="QQQ", side=0, qty=9,
                         snap=_snap(fill_ts=TS0 + pd.Timedelta(seconds=1)))
    assert not blocked.approved
    assert "INSUFFICIENT_SETTLED_CASH" in blocked.violations and "INSUFFICIENT_BUYING_POWER" in blocked.violations
    b2.settle_proceeds(date(2025, 1, 3))
    assert b2.settled_cash == pytest.approx(1_000.0)
    assert b2.oms.cash() == pytest.approx(1_170.0)
    ok = b2.execute(run_id="CA", symbol="QQQ", side=0, qty=9,
                    snap=_snap(fill_ts=TS0 + pd.Timedelta(seconds=2)))
    assert ok.approved and b2.oms.position_qty("QQQ") == pytest.approx(9.0)
    assert b2.oms.cash() == pytest.approx(1_170.0 - 9.0 * float(ok.price))
    # With no costs the fill is at mid ($100), so cash left is $270 but only $100 remains settled.
    assert b2.settled_cash == pytest.approx(100.0)
    assert b2.apply_corporate_action("IWM", "dividend", 1.0, ex_date, TS0) is None  # no position -> no cash



def test_broker_flatten_mode_allows_liquidation_and_is_configurable(cfg):
    limits = _limits(cfg, max_spread_bps=1.0)  # very tight: normal orders rejected
    b = _broker(cfg, starting_cash=100_000.0, limits=limits)
    wide_snap = _snap(bid=99.99, ask=100.01)  # ~2 bps > 1 bps limit
    r = b.execute(run_id="F", symbol="SPY", side=0, qty=10, snap=wide_snap)
    assert not r.approved and "SPREAD_TOO_WIDE" in r.violations
    # flatten_mode bypasses spread/stress checks (kill-switch liquidation path)
    flat = b.execute(run_id="F", symbol="SPY", side=0, qty=10, snap=wide_snap, flatten_mode=True)
    assert flat.approved and flat.filled_qty == 10
    # when disabled by config the flatten flag is ignored
    b2 = _broker(cfg, starting_cash=100_000.0, limits=limits, flatten_mode_allowed=False)
    r2 = b2.execute(run_id="F", symbol="SPY", side=0, qty=10, snap=wide_snap, flatten_mode=True)
    assert not r2.approved and "SPREAD_TOO_WIDE" in r2.violations


def test_risk_limits_are_read_from_config(cfg):
    lim = build_risk_limits(cfg)
    assert lim.cash_account is True and lim.allow_short_selling is False
    assert lim.max_shares_per_symbol == pytest.approx(2000.0)
    assert lim.max_orders_per_minute == 20
    assert lim.max_spread_bps == pytest.approx(15.0)
    # explicit overrides win (used for account-rule tests)
    lim2 = build_risk_limits(cfg, cash_account=False, allow_short_selling=True)
    assert lim2.cash_account is False and lim2.allow_short_selling is True
    # Account rule flags are honoured: with shorting allowed on the account the
    # missing borrow locate is what blocks the short (not the config short/cash flags).
    b = _broker(cfg, limits=lim2)
    r = b.execute(run_id="S", symbol="SPY", side=1, qty=10, snap=_snap())
    assert not r.approved and "NO_BORROW_AVAILABLE" in r.violations
    assert "SHORT_SELLING_DISABLED" not in r.violations and "SHORT_NOT_ALLOWED_IN_CASH_ACCOUNT" not in r.violations
    assert b.account_view("SPY").shorting_enabled is True
    assert _broker(cfg).account_view("SPY").shorting_enabled is False
