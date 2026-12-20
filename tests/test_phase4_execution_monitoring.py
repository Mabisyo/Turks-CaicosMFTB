"""Phase 4 execution gateway + monitoring tests (offline, mocked transports)."""

from __future__ import annotations

import copy
import json
from datetime import datetime, timedelta, timezone

import pytest

from etf_system.config import deep_merge, get_path, load_config
from etf_system.events import EventCalendar, ScheduledEvent
from etf_system.execution import (
    AlpacaBrokerAdapter, BrokerAccount, BrokerAdapter, BrokerError, BrokerNotConfigured,
    BrokerOrder, BrokerPosition, BrokerQuote, GatewayResult, IBKRBrokerAdapter, LiveExecutionGateway,
)
from etf_system.monitoring import (
    Channel, ChannelResult, ConsoleChannel, DiscordChannel, EmailChannel, MonitoringSystem,
    TelegramChannel, dispatch,
)
from etf_system.risk import ModeError

UTC = timezone.utc
T0 = datetime(2025, 1, 6, 15, 0, tzinfo=UTC)  # Monday 10:00 ET


# --------------------------------------------------------------------- fake HTTP
class FakeResp:
    def __init__(self, status: int, payload):
        self.status_code = status
        self._payload = payload
        self.text = json.dumps(payload) if not isinstance(payload, str) else payload

    def json(self):
        if isinstance(self._payload, str):
            raise ValueError("no json")
        return self._payload


class FakeSession:
    def __init__(self, handler):
        self.handler = handler
        self.headers = {}
        self.calls = []
        self.closed = False

    def request(self, method, url, params=None, json=None, timeout=None):
        self.calls.append({"method": method, "url": url, "params": params, "json": json})
        res = self.handler(method, url, params, json)
        if isinstance(res, Exception):
            raise res
        return res

    def close(self):
        self.closed = True


def test_alpaca_adapter_requires_credentials_and_uses_correct_endpoint(cfg):
    a = AlpacaBrokerAdapter(cfg, paper=True, session=FakeSession(lambda *a: FakeResp(200, {})))
    with pytest.raises(BrokerNotConfigured):
        a.connect()

    sess = FakeSession(lambda *a: FakeResp(200, {"account_number": "PA123"}))
    a = AlpacaBrokerAdapter(cfg, paper=True, session=sess, api_key="k", api_secret="s")
    assert a.base_url == "https://paper-api.alpaca.markets"
    a.connect()
    assert a.connected and a.last_message_ts is not None
    assert sess.calls[0]["url"] == "https://paper-api.alpaca.markets/v2/account"

    sess_live = FakeSession(lambda *a: FakeResp(200, {"account_number": "123"}))
    a_live = AlpacaBrokerAdapter(cfg, paper=False, session=sess_live, api_key="k", api_secret="s")
    assert a_live.base_url == "https://api.alpaca.markets"
    a_live.connect()
    assert sess_live.calls[0]["url"] == "https://api.alpaca.markets/v2/account"


def test_alpaca_adapter_maps_account_positions_quote_and_orders(cfg):
    def handler(method, url, params, body):
        if url.endswith("/v2/account"):
            return FakeResp(200, {
                "account_number": "PA0001", "status": "ACTIVE", "cash": "40000", "equity": "50000",
                "buying_power": "40000", "multiplier": "1", "shorting_enabled": False, "daytrade_count": "1",
            })
        if url.endswith("/v2/positions"):
            return FakeResp(200, [{"symbol": "QQQ", "qty": "10", "avg_entry_price": "400", "current_price": "405"}])
        if "/v2/stocks/SPY/quotes/latest" in url:
            return FakeResp(200, {"quote": {"bp": 500.0, "ap": 500.1, "bs": 100, "as": 120, "t": "2025-01-06T14:59:59Z"}})
        if url.endswith("/v2/orders") and method == "POST":
            if body["qty"] == "999.0":
                return FakeResp(403, {"message": "insufficient buying power"})
            return FakeResp(200, {
                "id": "ord-1", "client_order_id": body.get("client_order_id"), "symbol": body["symbol"],
                "side": body["side"], "qty": body["qty"], "type": body["type"], "status": "filled",
                "filled_qty": body["qty"], "filled_avg_price": "500.05", "submitted_at": "2025-01-06T15:00:00Z",
            })
        if method == "DELETE":
            return FakeResp(204, "")
        return FakeResp(404, {"message": "not found"})

    sess = FakeSession(handler)
    a = AlpacaBrokerAdapter(cfg, paper=True, session=sess, api_key="k", api_secret="s")
    a.connect()
    acct = a.get_account()
    assert acct.account_type == "PAPER" and acct.cash == 40000.0 and acct.equity == 50000.0
    assert len(acct.positions) == 1 and acct.positions[0].symbol == "QQQ" and acct.positions[0].qty == 10.0
    assert acct.day_trades_used == 1

    q = a.get_quote("SPY")
    assert (q.bid, q.ask, q.bid_size, q.ask_size) == (500.0, 500.1, 100.0, 120.0)
    assert q.ts == datetime(2025, 1, 6, 14, 59, 59, tzinfo=UTC)
    quote_call = [c for c in sess.calls if "/quotes/latest" in c["url"]][0]
    assert quote_call["params"] == {"feed": "iex"}

    bo = a.submit_order(symbol="spy", side="buy", qty=10, client_order_id="c-1")
    assert bo.status == "filled" and bo.filled_qty == 10.0 and bo.avg_fill_price == 500.05
    assert bo.broker_order_id == "ord-1" and bo.side == "BUY"
    order_call = [c for c in sess.calls if c["method"] == "POST"][0]
    assert order_call["json"]["symbol"] == "SPY" and order_call["json"]["time_in_force"] == "day"
    assert order_call["json"]["client_order_id"] == "c-1"

    rej = a.submit_order(symbol="SPY", side="buy", qty=999, client_order_id="c-2")
    assert rej.status == "rejected" and "HTTP 403" in rej.error
    assert a.cancel_order("ord-1") is True


def test_ibkr_adapter_fails_clearly_when_dependency_missing(cfg):
    a = IBKRBrokerAdapter(cfg)
    assert a.port == 7497 and a.host == "127.0.0.1"
    with pytest.raises(BrokerNotConfigured):
        a.connect()


# ------------------------------------------------------------------- fake broker
class FakeBroker(BrokerAdapter):
    name = "fake"

    def __init__(self, *, account_type="PAPER", cash=100_000.0):
        super().__init__()
        self.quotes: dict[str, BrokerQuote] = {}
        self.submitted: list[dict] = []
        self.next_status = "filled"
        self.acct = BrokerAccount(
            account_id="ACC-1", account_type=account_type, cash=cash, settled_cash=cash,
            buying_power=cash, equity=cash, shorting_enabled=False,
        )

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
        self.submitted.append({"symbol": symbol, "side": side, "qty": qty, "client_order_id": client_order_id})
        q = self.quotes[symbol.upper()]
        filled = qty if self.next_status == "filled" else 0.0
        px = (q.ask if side == "BUY" else q.bid) if filled else 0.0
        return BrokerOrder(
            client_order_id=client_order_id, symbol=symbol, side=side, qty=qty, order_type=order_type,
            limit_price=limit_price, status=self.next_status, filled_qty=filled, avg_fill_price=px,
            broker_order_id=f"BRK-{len(self.submitted)}", ts=T0,
        )


def _paper_gateway(paper_cfg, warehouse, tmp_path):
    cfgp = copy.deepcopy(paper_cfg)
    broker = FakeBroker()
    broker.quotes = {
        "SPY": BrokerQuote("SPY", 99.99, 100.01, 100, 100, 100.0, T0),
        "QQQ": BrokerQuote("QQQ", 399.99, 400.01, 100, 100, 400.0, T0),
        "IWM": BrokerQuote("IWM", 199.99, 200.01, 100, 100, 200.0, T0),
    }
    sink: list[str] = []
    mon = MonitoringSystem(cfgp, warehouse=warehouse, channels=[ConsoleChannel(sink)], now_fn=lambda: T0, mode="paper")
    gw = LiveExecutionGateway(
        cfgp, broker, warehouse=warehouse, monitor=mon, now_fn=lambda: T0, event_calendar=EventCalendar([]),
    )
    gw.connect()
    gw.set_adv_default(5_000_000.0)
    return gw, broker, mon, sink


def test_gateway_filled_order_updates_oms_account_and_sql(paper_cfg, warehouse):
    gw, broker, mon, sink = _paper_gateway(paper_cfg, warehouse, None)
    assert gw.account.account_type == "PAPER" and gw.adapter.connected

    res = gw.submit_order(symbol="SPY", side="BUY", qty=10, quote=broker.quotes["SPY"], latency_ms=5.0)
    assert res.approved and res.status == "filled" and res.filled_qty == 10.0
    assert res.price == pytest.approx(100.01) and res.latency_ms == 5.0
    assert gw.oms.position_qty("SPY") == pytest.approx(10.0)
    assert gw.account.cash == pytest.approx(100_000.0 - 10 * 100.01)
    assert any(p.symbol == "SPY" and p.qty == 10 for p in gw.account.positions)
    assert len(broker.submitted) == 1 and broker.submitted[0]["qty"] == 10.0

    orders = warehouse.sql.query_df("SELECT * FROM orders")
    fills = warehouse.sql.query_df("SELECT * FROM fills")
    assert len(orders) == 1 and orders["status"].iloc[0] == "FILLED" and orders["mode"].iloc[0] == "paper"
    assert len(fills) == 1 and fills["qty"].iloc[0] == 10.0 and fills["price"].iloc[0] == pytest.approx(100.01)

    # trade alert is batched until flush
    assert warehouse.sql.query_df("SELECT * FROM alerts").empty
    mon.flush(now=T0)
    alerts = warehouse.sql.query_df("SELECT * FROM alerts")
    assert len(alerts) == 1 and alerts["category"].iloc[0] == "trade" and bool(alerts["sent"].iloc[0])
    assert "SPY BUY 10.0 @ 100.01" in alerts["message"].iloc[0]


def test_gateway_pretrade_rejections_wide_spread_stale_quote_blackout(paper_cfg, warehouse):
    gw, broker, mon, sink = _paper_gateway(paper_cfg, warehouse, None)

    wide = BrokerQuote("SPY", 99.0, 101.0, 100, 100, 100.0, T0)
    r1 = gw.submit_order(symbol="SPY", side="BUY", qty=5, quote=wide)
    assert not r1.approved and "SPREAD_TOO_WIDE" in r1.violations
    assert len(broker.submitted) == 0

    stale = BrokerQuote("SPY", 99.99, 100.01, 100, 100, 100.0, T0 - timedelta(seconds=10))
    r2 = gw.submit_order(symbol="SPY", side="BUY", qty=5, quote=stale)
    assert not r2.approved and any(v.startswith("STALE") or v == "STALE_QUOTE" for v in r2.violations)

    r3 = gw.submit_order(symbol="SPY", side="BUY", qty=5, quote=broker.quotes["SPY"], event_blackout=True)
    assert not r3.approved and "EVENT_BLACKOUT" in r3.violations

    # non-entry sell in blackout is not blocked by EVENT_BLACKOUT (subject to other checks)
    r4 = gw.submit_order(symbol="SPY", side="SELL", qty=5, quote=broker.quotes["SPY"], is_entry=False,
                         event_blackout=True)
    assert "EVENT_BLACKOUT" not in r4.violations

    # duplicate order detection: two identical entries in the same second
    r5 = gw.submit_order(symbol="SPY", side="BUY", qty=5, quote=broker.quotes["SPY"])
    assert r5.approved
    r6 = gw.submit_order(symbol="SPY", side="BUY", qty=5, quote=broker.quotes["SPY"])
    assert not r6.approved and "DUPLICATE_ORDER" in r6.violations

    events = warehouse.sql.query_df("SELECT * FROM risk_events")
    assert (events["action"] == "rejected").any()
    assert len(broker.submitted) == 1


def test_gateway_broker_reject_and_event_blackout_calendar(paper_cfg, warehouse):
    gw, broker, mon, sink = _paper_gateway(paper_cfg, warehouse, None)
    broker.next_status = "rejected"
    r = gw.submit_order(symbol="SPY", side="BUY", qty=5, quote=broker.quotes["SPY"])
    assert not r.approved and r.status == "rejected" and "BROKER_REJECTED" in r.violations
    events = warehouse.sql.query_df("SELECT * FROM risk_events")
    assert (events["rule"] == "BROKER_REJECTED").any()

    # Configured calendar blackout triggers automatically
    ev = EventCalendar([ScheduledEvent(T0 + timedelta(minutes=5), "FOMC", "high", "FOMC")])
    gw2 = LiveExecutionGateway(
        paper_cfg, FakeBroker(), warehouse=warehouse, now_fn=lambda: T0, event_calendar=ev,
        monitor=MonitoringSystem(paper_cfg, warehouse=warehouse, channels=[ConsoleChannel([])], now_fn=lambda: T0),
    )
    gw2.adapter.quotes = {"SPY": BrokerQuote("SPY", 99.99, 100.01, 100, 100, 100.0, T0)}
    gw2.connect()
    gw2.set_adv_default(5_000_000.0)
    r2 = gw2.submit_order(symbol="SPY", side="BUY", qty=5, quote=gw2.adapter.quotes["SPY"])
    assert not r2.approved and "EVENT_BLACKOUT" in r2.violations


def test_gateway_kill_switch_blocks_entries_but_emergency_flatten_reduces(paper_cfg, warehouse):
    gw, broker, mon, sink = _paper_gateway(paper_cfg, warehouse, None)
    assert gw.submit_order(symbol="SPY", side="BUY", qty=10, quote=broker.quotes["SPY"]).approved

    gw.risk.trip_manual("test halt", by="tester", ts=T0)
    blocked = gw.submit_order(symbol="SPY", side="BUY", qty=1, quote=broker.quotes["SPY"])
    assert not blocked.approved and "KILL_SWITCH_ACTIVE" in blocked.violations

    flat = gw.emergency_flatten(["SPY"])
    assert len(flat) == 1 and flat[0].approved and flat[0].status == "filled"
    assert all(p.symbol != "SPY" for p in gw.account.positions)
    assert gw.oms.position_qty("SPY") == pytest.approx(0.0)

    # flatten_mode cannot be used to open a new position while halted
    sell_without_position = gw.submit_order(
        symbol="SPY", side="SELL", qty=5, quote=broker.quotes["SPY"], is_entry=False, flatten_mode=True,
    )
    assert not sell_without_position.approved and "KILL_SWITCH_ACTIVE" in sell_without_position.violations

    # manual reset re-enables entries
    gw.risk.manual_reset(equity=100_000.0, by="tester", ts=T0)
    gw.oms.reset_rate_limiter() if hasattr(gw.oms, "reset_rate_limiter") else None
    ok = gw.submit_order(symbol="QQQ", side="BUY", qty=1, quote=broker.quotes["QQQ"])
    assert ok.approved


def test_gateway_disconnect_trips_kill_switch_and_account_type_mismatch(paper_cfg, warehouse):
    gw, broker, mon, sink = _paper_gateway(paper_cfg, warehouse, None)
    broker._connected = False
    r = gw.submit_order(symbol="SPY", side="BUY", qty=5, quote=broker.quotes["SPY"])
    assert not r.approved and "BROKER_DISCONNECTED" in r.violations
    assert gw.risk.kill_switch.source == "disconnect"
    assert gw.engine.kill_switch_active()

    # Account type mismatch: paper gateway connected to a LIVE account
    broker2 = FakeBroker(account_type="LIVE")
    broker2.quotes = {"SPY": BrokerQuote("SPY", 99.99, 100.01, 100, 100, 100.0, T0)}
    gw2 = LiveExecutionGateway(
        paper_cfg, broker2, warehouse=warehouse, now_fn=lambda: T0, event_calendar=EventCalendar([]),
        monitor=MonitoringSystem(paper_cfg, warehouse=warehouse, channels=[ConsoleChannel([])], now_fn=lambda: T0),
    )
    with pytest.raises(BrokerError):
        gw2.connect()

    # BACKTEST mode cannot construct the live gateway
    bt_cfg = load_config("backtest", apply_env=False)
    with pytest.raises(ModeError):
        LiveExecutionGateway(bt_cfg, FakeBroker(), mode="BACKTEST")


# ------------------------------------------------------------------- monitoring
class FailingChannel(Channel):
    name = "failing"

    def __init__(self):
        self.calls = 0

    def send(self, subject, text):
        self.calls += 1
        return ChannelResult(False, self.name, "boom")


class FakeSMTP:
    def __init__(self, fail=False):
        self.fail = fail
        self.sent = []
        self.started = False
        self.logged_in = None
        self.quit_called = False

    def starttls(self):
        self.started = True

    def login(self, user, pwd):
        self.logged_in = (user, pwd)
        if self.fail:
            raise RuntimeError("auth failed")

    def send_message(self, msg):
        self.sent.append(msg)

    def quit(self):
        self.quit_called = True


def test_channels_telegram_discord_email_and_dispatch_fallback(cfg, monkeypatch):
    sent_calls = []

    def ok_post(url, payload, timeout):
        sent_calls.append((url, payload))
        return 200, "ok"

    m = cfg["monitoring"]
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "tok")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "42")
    tg = TelegramChannel(cfg, post=ok_post)
    assert tg.configured()
    res = tg.send("ALERT", "hello")
    assert res.sent and sent_calls[-1][0].endswith("/bottok/sendMessage")
    assert sent_calls[-1][1]["chat_id"] == "42" and "hello" in sent_calls[-1][1]["text"]

    fail_tg = TelegramChannel(cfg, post=lambda u, p, t: (500, "down"))
    assert fail_tg.send("A", "b").sent is False and "HTTP 500" in fail_tg.send("A", "b").error

    monkeypatch.delenv("TELEGRAM_BOT_TOKEN")
    assert not TelegramChannel(cfg).configured()

    monkeypatch.setenv("DISCORD_WEBHOOK_URL", "https://discord.example/hook")
    dc = DiscordChannel(cfg, post=ok_post)
    assert dc.send("ALERT", "hi").sent and sent_calls[-1][0] == "https://discord.example/hook"
    assert "hi" in sent_calls[-1][1]["content"]

    for k, v in {
        "SMTP_HOST": "smtp.example", "SMTP_PORT": "587", "SMTP_USERNAME": "u", "SMTP_PASSWORD": "p",
        "ALERT_EMAIL_FROM": "from@example.com", "ALERT_EMAIL_TO": "to@example.com",
    }.items():
        monkeypatch.setenv(k, v)
    smtp = FakeSMTP()
    em = EmailChannel(cfg, smtp_factory=lambda h, p: smtp)
    assert em.send("ALERT", "mail body").sent
    assert smtp.started and smtp.logged_in == ("u", "p") and len(smtp.sent) == 1
    assert smtp.sent[0]["Subject"] == "ALERT"
    bad = FakeSMTP(fail=True)
    em_bad = EmailChannel(cfg, smtp_factory=lambda h, p: bad)
    assert not em_bad.send("A", "b").sent

    sink: list[str] = []
    chans = [FailingChannel(), ConsoleChannel(sink)]
    ok, channel, err = dispatch(chans, "S", "T")
    assert ok and channel == "console" and sink == ["[S] T"]
    ok2, ch2, err2 = dispatch([FailingChannel()], "S", "T")
    assert not ok2 and ch2 == "failing" and "boom" in err2


def test_monitoring_alert_ratelimit_disable_and_sql_logging(paper_cfg, warehouse):
    sink: list[str] = []
    cfgp = copy.deepcopy(paper_cfg)
    cfgp["monitoring"]["rate_limit"]["min_seconds_between_identical"] = 60
    cfgp["monitoring"]["alerts"]["risk_limit_hits"] = False
    mon = MonitoringSystem(cfgp, warehouse=warehouse, channels=[ConsoleChannel(sink)], now_fn=lambda: T0, mode="paper")

    r1 = mon.send_alert("warning", "risk_limit", "blocked something")
    assert r1 is None  # disabled category
    r2 = mon.send_alert("warning", "halt", "HALTED", key="halt-1")
    assert r2 is not None and r2["sent"] and r2["channel"] == "console"
    r3 = mon.send_alert("warning", "halt", "HALTED", key="halt-1")
    assert r3 is None  # identical within 60s
    r4 = mon.send_alert("warning", "halt", "HALTED", key="halt-1", ts=T0 + timedelta(seconds=61))
    assert r4 is not None
    alerts = warehouse.sql.query_df("SELECT * FROM alerts ORDER BY ts_utc")
    assert len(alerts) == 2 and alerts["sent"].all() and (alerts["category"] == "halt").all()

    # all channels failing is recorded with sent=False and the error
    mon_fail = MonitoringSystem(cfgp, warehouse=warehouse, channels=[FailingChannel()], now_fn=lambda: T0)
    rf = mon_fail.send_alert("error", "error", "send failed", ts=T0 + timedelta(minutes=5))
    assert rf is not None and rf["sent"] is False and "boom" in rf["error"]
    row = warehouse.sql.query_df("SELECT * FROM alerts WHERE sent = FALSE")
    assert len(row) == 1 and row["error"].iloc[0] == "failing: boom"

    # logs + heartbeats
    mon.log("warning", "strategy", "slow signal", {"ms": 12})
    mon.heartbeat("strategy", "ok", {"bars": 390})
    logs = warehouse.sql.query_df("SELECT * FROM logs")
    hb = warehouse.sql.query_df("SELECT * FROM heartbeats")
    assert len(logs) == 1 and logs["level"].iloc[0] == "WARNING" and json.loads(logs["context_json"].iloc[0]) == {"ms": 12}
    assert len(hb) == 1 and hb["component"].iloc[0] == "strategy" and hb["status"].iloc[0] == "ok"


def test_monitoring_trade_batching_by_count_and_time(paper_cfg, warehouse):
    sink: list[str] = []
    cfgp = copy.deepcopy(paper_cfg)
    cfgp["monitoring"]["batching"].update({"trade_flush_count": 3, "trade_flush_seconds": 60, "max_batch_size": 2})
    mon = MonitoringSystem(cfgp, warehouse=warehouse, channels=[ConsoleChannel(sink)], now_fn=lambda: T0, mode="paper")

    assert mon.on_trade({"symbol": "SPY", "side": "BUY", "qty": 1, "price": 500.0}, ts=T0) is None
    assert mon.on_trade({"symbol": "QQQ", "side": "SELL", "qty": 2, "price": 400.0}, ts=T0 + timedelta(seconds=10)) is None
    assert warehouse.sql.query_df("SELECT * FROM alerts").empty
    # third trade hits trade_flush_count=3 and max_batch_size=2 -> two alerts (2 trades + 1 trade)
    mon.on_trade({"symbol": "IWM", "side": "BUY", "qty": 3, "price": 200.0}, ts=T0 + timedelta(seconds=20))
    alerts = warehouse.sql.query_df("SELECT * FROM alerts ORDER BY ts_utc")
    assert len(alerts) == 2
    assert "2 trade(s)" in alerts["message"].iloc[0] and "SPY" in alerts["message"].iloc[0]
    assert "1 trade(s)" in alerts["message"].iloc[1] and "IWM" in alerts["message"].iloc[1]

    # time-based flush: first trade at T0+30s, second at T0+95s (65s later) flushes both
    mon.on_trade({"symbol": "SPY", "side": "BUY", "qty": 1, "price": 500.0}, ts=T0 + timedelta(seconds=30))
    assert len(warehouse.sql.query_df("SELECT * FROM alerts")) == 2
    mon.on_trade({"symbol": "SPY", "side": "SELL", "qty": 1, "price": 501.0}, ts=T0 + timedelta(seconds=95))
    alerts2 = warehouse.sql.query_df("SELECT * FROM alerts")
    assert len(alerts2) == 3 and "2 trade(s)" in alerts2.sort_values("ts_utc")["message"].iloc[-1]


def test_monitoring_hourly_eod_summaries_written_and_sent(paper_cfg, warehouse):
    sink: list[str] = []
    cfgp = copy.deepcopy(paper_cfg)
    mon = MonitoringSystem(cfgp, warehouse=warehouse, channels=[ConsoleChannel(sink)], now_fn=lambda: T0, mode="paper")
    stats = {"signals": 12, "orders": 4, "fills": 3, "risk_events": 1, "net_pnl": 55.5, "equity": 100_055.5,
             "gross_exposure": 20_000.0}
    h = mon.hourly_summary(ts=T0, stats=stats)
    e = mon.eod_summary(ts=T0 + timedelta(hours=6), stats=stats)
    assert h is not None and e is not None and h["sent"] and e["sent"]
    hpath = get_path(cfgp, "reports_dir") / "summaries"
    files = sorted(p.name for p in hpath.glob("*.md"))
    assert any(f.startswith("hourly-") for f in files) and any(f.startswith("eod-") for f in files)
    text = next(hpath.glob("eod-*.md")).read_text(encoding="utf-8")
    assert "End-of-day summary" in text and "signals=12" in text and "net_pnl=+55.50" in text
    alerts = warehouse.sql.query_df("SELECT * FROM alerts")
    assert set(alerts["category"]) == {"hourly_summary", "eod_summary"}


def test_monitoring_stagnation_stale_and_nosignal_alerts(paper_cfg, warehouse):
    sink: list[str] = []
    cfgp = copy.deepcopy(paper_cfg)
    mon = MonitoringSystem(cfgp, warehouse=warehouse, channels=[ConsoleChannel(sink)], now_fn=lambda: T0, mode="paper")
    t = T0
    # outside session -> no alert
    assert mon.check_stagnation(t, session_open=False) is None

    mon.note_data(t)
    mon.note_signal(t)
    mon.last_trade_ts = t
    assert mon.check_stagnation(t + timedelta(seconds=10)) is None
    stale = mon.check_stagnation(t + timedelta(seconds=31))
    assert stale is not None and "STALE_DATA" in stale["message"]
    assert mon.check_stagnation(t + timedelta(seconds=40)) is None  # rate-limited repeat

    mon2 = MonitoringSystem(cfgp, warehouse=warehouse, channels=[ConsoleChannel(sink)], now_fn=lambda: T0, mode="paper")
    t2 = T0 + timedelta(minutes=61)
    mon2.last_data_ts = t2
    mon2.last_signal_ts = T0
    mon2.last_trade_ts = t2
    ns = mon2.check_stagnation(t2)
    assert ns is not None and "NO_SIGNALS" in ns["message"]

    mon3 = MonitoringSystem(cfgp, warehouse=warehouse, channels=[ConsoleChannel(sink)], now_fn=lambda: T0, mode="paper")
    t3 = T0 + timedelta(minutes=125)
    mon3.last_data_ts = t3
    mon3.last_signal_ts = t3
    mon3.last_trade_ts = T0
    nt = mon3.check_stagnation(t3)
    assert nt is not None and "NO_TRADES" in nt["message"]


def test_monitoring_performance_decay_thresholds(paper_cfg, warehouse):
    sink: list[str] = []
    cfgp = copy.deepcopy(paper_cfg)
    cfgp["monitoring"]["performance_decay"].update({
        "min_trades": 5, "min_pnl_ratio_vs_backtest": 0.25, "max_drawdown_vs_backtest": 2.0,
        "backtest_expectation_file": "reports/backtest_expectation.json",
    })
    exp = {"expected_pnl_per_trade": 10.0, "expected_max_drawdown": 5.0}
    mon = MonitoringSystem(cfgp, warehouse=warehouse, channels=[ConsoleChannel(sink)], now_fn=lambda: T0, mode="paper")
    for p in [-2.0] * 5:
        mon.record_trade_pnl(p, ts=T0)
    al = mon.check_performance_decay(exp, ts=T0)
    assert al is not None and "PERFORMANCE_DECAY" in al["message"] and al["category"] == "performance_decay"

    # expectation file is read when not passed explicitly
    exp_dir = get_path(cfgp, "reports_dir")
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "backtest_expectation.json").write_text(json.dumps(exp), encoding="utf-8")

    mon_ok = MonitoringSystem(cfgp, warehouse=warehouse, channels=[ConsoleChannel(sink)], now_fn=lambda: T0, mode="paper")
    for p in [10.0] * 5:
        mon_ok.record_trade_pnl(p, ts=T0)
    assert mon_ok.check_performance_decay(ts=T0) is None

    mon_dd = MonitoringSystem(cfgp, warehouse=warehouse, channels=[ConsoleChannel(sink)], now_fn=lambda: T0, mode="paper")
    for p in [10.0, -20.0, 10.0, 10.0, 10.0]:
        mon_dd.record_trade_pnl(p, ts=T0)
    al_dd = mon_dd.check_performance_decay(ts=T0)
    assert al_dd is not None and "DRAWDOWN_DECAY" in al_dd["message"]
