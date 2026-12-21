"""Event-driven bar-by-bar backtest engine.

Timeline for one 1-minute bar ``t`` (``ts_utc`` is the bar *open*):

1. **Session start** (first bar of a session): T+1 proceeds settle into
   settled cash; corporate actions with ``ex_date == session_date`` are
   applied to open positions before trading (splits adjust share quantity and
   average cost, cash dividends are credited to cash and become settled next
   session).
2. **Fills**: orders decided at the previous bar's close arrive after
   ``latency_ms`` and fill on the next bar. Each order goes through the C++
   pre-trade risk engine (``SimBroker``) using the quote at the fill bar and
   the account state at that moment; approved orders fill at touch plus
   slippage and square-root impact from the cost model. Rejected orders are
   logged (order + risk event), never silently dropped.
3. **Mark to market** at the raw bar close for every held position.
4. **Decisions** at the bar close: the strategy's target quantities (from
   causal features on adjusted bars) are converted into share deltas against
   current positions. Entries are blocked in the opening/closing windows and
   the session is flattened before the close when ``flatten_at_close`` is on.
   Delta orders are scheduled for the next bar.

Research prices are split/dividend **adjusted**; execution, cash, valuation and
corporate-action accounting use **raw** prices. Short selling is disabled in
the backtest config (``allow_short_selling: false`` + cash account), so every
sell must be covered by an existing long position.
"""

from __future__ import annotations

import json
import math
import uuid
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from ..config import get_path
from ..costs import BUY, SELL, CostModel
from ..data.ingest import ensure_synthetic_universe_data
from ..data.store import new_id, utc_now, write_json
from ..data.universe import (
    UniverseDataError,
    UniversePlan,
    make_fallback_plan,
    resolve_universe_plan,
    synthetic_fallback_enabled,
    validate_custom_universe,
)
from ..events import EventCalendar
from ..features import compute_features
from ..strategies import build_strategy
from ..timeutils import ET, UTC, ExchangeCalendar
from .broker import FillOutcome, MarketSnapshot, SimBroker, build_risk_limits
from .metrics import build_round_trips, compute_metrics, json_safe


# --------------------------------------------------------------------- helpers
@dataclass
class DataBundle:
    features: pd.DataFrame
    quotes: pd.DataFrame | None = None
    actions: pd.DataFrame | None = None
    instruments: pd.DataFrame | None = None
    events: EventCalendar | None = None
    window_start: date | None = None
    window_end: date | None = None


def resolve_symbols(cfg: Mapping[str, Any], strategy: str, requested: Sequence[str] | None = None) -> list[str]:
    if requested:
        return validate_custom_universe(cfg, list(requested), source="explicit").symbols
    uni = cfg.get("universe", {}) or {}
    per = (uni.get("strategy_universe") or {}).get(strategy)
    if per:
        return [str(s).upper() for s in per]
    return [str(s).upper() for s in (uni.get("defaults") or [])]


def make_cost_model(cfg: Mapping[str, Any], *, slippage_multiplier: float = 1.0) -> CostModel:
    """CostModel from config with optional slippage/impact multiplier (research sensitivity)."""
    costs = dict(cfg.get("costs", cfg) or {})
    mult = float(slippage_multiplier)
    if mult != 1.0:
        costs = json.loads(json.dumps(costs))
        slip = costs.setdefault("slippage", {})
        slip["base_bps"] = float(slip.get("base_bps", 0.0)) * mult
        slip["volatility_coef"] = float(slip.get("volatility_coef", 0.0)) * mult
        imp = costs.setdefault("impact", {})
        imp["coefficient"] = float(imp.get("coefficient", 0.0)) * mult
    return CostModel(costs)


def _to_session_dates(series: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series).dt.date
    return series.map(lambda v: pd.Timestamp(v).date() if isinstance(v, (pd.Timestamp, datetime)) else v)


def load_backtest_inputs(
    warehouse,
    cfg: Mapping[str, Any],
    *,
    symbols: Sequence[str] | None,
    start_date: date | str | None = None,
    end_date: date | str | None = None,
    calendar: ExchangeCalendar | None = None,
    lookback_days: int = 60,
    strict_symbols: bool = False,
) -> DataBundle:
    """Read bars, quotes, fundamentals, corporate actions and events from the warehouse.

    When ``start_date`` is given, bars from ``lookback_days`` calendar days before
    it are loaded as well so that prior-session ADV and indicator warm-up use
    only real history; the engine restricts simulation decisions to
    ``[start_date, end_date]`` (returned as ``window_start`` / ``window_end``).

    With ``strict_symbols=True`` (used for user-supplied ETF lists), every
    requested symbol must have adjusted bars in the warehouse; otherwise
    :class:`UniverseDataError` is raised so the caller can log and apply the
    configured synthetic fallback instead of silently dropping symbols.
    """
    sql = warehouse.sql
    sql_df = lambda q: sql.query_df(q)  # noqa: E731

    present = set(sql_df("SELECT DISTINCT symbol FROM bars WHERE is_adjusted = TRUE")["symbol"].astype(str).str.upper())
    requested = [str(s).strip().upper() for s in (symbols or []) if str(s).strip()]
    if strict_symbols and requested:
        missing = [s for s in requested if s not in present]
        if missing:
            raise UniverseDataError(
                "no warehouse data for requested ETF symbol(s): " + ", ".join(missing)
            )
    syms = [s for s in (requested or sorted(present)) if s in present]
    if not syms:
        raise UniverseDataError(
            f"none of the requested symbols {list(symbols or [])} have adjusted bars in the warehouse"
        )
    in_list = ", ".join("'" + s.replace("'", "''") + "'" for s in syms)

    w_start = None if start_date is None else (start_date if isinstance(start_date, date) and not isinstance(start_date, datetime) else pd.Timestamp(start_date).date())
    w_end = None if end_date is None else (end_date if isinstance(end_date, date) and not isinstance(end_date, datetime) else pd.Timestamp(end_date).date())
    load_start = (w_start - timedelta(days=int(lookback_days))) if w_start is not None else None

    where = [f"symbol IN ({in_list})"]
    if load_start is not None:
        where.append(f"session_date >= DATE '{load_start.isoformat()}'")
    if w_end is not None:
        where.append(f"session_date <= DATE '{w_end.isoformat()}'")
    clause = " AND ".join(where)

    cols = "symbol, interval, ts_utc, session_date, open, high, low, close, volume, vwap"
    adj = sql_df(f"SELECT {cols} FROM bars WHERE is_adjusted = TRUE AND {clause}")
    if adj.empty:
        raise UniverseDataError(
            "no adjusted bars in the requested range for " + ", ".join(syms)
        )
    if strict_symbols and requested:
        have = set(adj["symbol"].astype(str).str.upper())
        missing_range = [s for s in requested if s not in have]
        if missing_range:
            raise UniverseDataError(
                "no adjusted bars in the requested range for ETF symbol(s): " + ", ".join(missing_range)
            )
    raw = sql_df(f"SELECT {cols} FROM bars WHERE is_adjusted = FALSE AND {clause}")
    adj["symbol"] = adj["symbol"].astype(str).str.upper()
    raw["symbol"] = raw["symbol"].astype(str).str.upper()
    adj["session_date"] = _to_session_dates(adj["session_date"])
    raw["session_date"] = _to_session_dates(raw["session_date"])

    ts_min = pd.to_datetime(adj["ts_utc"], utc=True).min()
    ts_max = pd.to_datetime(adj["ts_utc"], utc=True).max() + pd.Timedelta(days=1)
    quotes = sql_df(
        f"SELECT symbol, ts_utc, bid, ask, bid_size, ask_size, last FROM quotes "
        f"WHERE symbol IN ({in_list}) AND ts_utc >= TIMESTAMPTZ '{ts_min.isoformat()}' "
        f"AND ts_utc < TIMESTAMPTZ '{ts_max.isoformat()}'"
    )
    if not quotes.empty:
        quotes["symbol"] = quotes["symbol"].astype(str).str.upper()

    fundamentals = sql_df(f"SELECT * FROM fundamentals WHERE symbol IN ({in_list})")
    if not fundamentals.empty:
        fundamentals["symbol"] = fundamentals["symbol"].astype(str).str.upper()

    actions = sql_df(f"SELECT * FROM corporate_actions WHERE symbol IN ({in_list}) ORDER BY ex_date")
    if not actions.empty:
        actions["symbol"] = actions["symbol"].astype(str).str.upper()
        actions["ex_date"] = _to_session_dates(actions["ex_date"])

    instruments = sql_df("SELECT * FROM instruments")
    if not instruments.empty:
        instruments["symbol"] = instruments["symbol"].astype(str).str.upper()

    events = EventCalendar([])
    try:
        ev_df = sql_df("SELECT * FROM event_calendar")
    except Exception:  # pragma: no cover - table always exists after migrations
        ev_df = pd.DataFrame()
    if ev_df is not None and not ev_df.empty:
        events = EventCalendar.from_frame(ev_df)
    else:
        ev_path = get_path(cfg, "migrations_dir").parent.parent / "configs" / "events.yaml"
        if ev_path.exists():
            events = EventCalendar.from_yaml(ev_path)

    features = compute_features(
        adj, raw_bars=raw if not raw.empty else None, quotes=quotes if not quotes.empty else None,
        fundamentals=fundamentals if not fundamentals.empty else None, cfg=cfg, calendar=calendar,
    )
    return DataBundle(
        features=features, quotes=quotes, actions=actions, instruments=instruments, events=events,
        window_start=w_start, window_end=w_end,
    )


@dataclass
class BacktestResult:
    run_id: str
    strategy: str
    metrics: dict[str, Any]
    equity: pd.DataFrame
    orders: pd.DataFrame
    fills: pd.DataFrame
    round_trips: pd.DataFrame
    risk_events: pd.DataFrame
    signals: pd.DataFrame
    positions_eod: pd.DataFrame
    pnl_eod: pd.DataFrame
    report_dir: Path | None = None
    report_path: str | None = None
    run_config: dict[str, Any] = field(default_factory=dict)
    universe: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        out = {
            "run_id": self.run_id,
            "strategy": self.strategy,
            "report_path": self.report_path,
            "universe": self.universe,
            "metrics": self.metrics,
        }
        return json_safe(out)


# ---------------------------------------------------------------------- engine
class BacktestEngine:
    def __init__(
        self,
        cfg: Mapping[str, Any],
        warehouse=None,
        *,
        strategy: str = "legacy",
        strategy_params: Mapping[str, Any] | None = None,
        symbols: Sequence[str] | None = None,
        start_date: date | str | None = None,
        end_date: date | str | None = None,
        starting_cash: float | None = None,
        flatten_at_close: bool | None = None,
        latency_ms: float | None = None,
        event_blackout: bool | None = None,
        include_costs: bool | None = None,
        write_results: bool | None = None,
        store_orders_in_sql: bool | None = None,
        warmup_bars: int | None = None,
        decision_interval_bars: int | None = None,
        inputs: DataBundle | None = None,
        run_id: str | None = None,
        calendar: ExchangeCalendar | None = None,
        mode: str = "backtest",
        risk_controller: Any | None = None,
        strict_symbols: bool = False,
        universe_plan: Mapping[str, Any] | None = None,
    ):
        self.cfg = cfg
        self.warehouse = warehouse
        self.mode = str(mode).lower()
        self.risk_controller = risk_controller
        self.strict_symbols = bool(strict_symbols)
        self.universe_plan = dict(universe_plan or {})
        self.strategy_name = str(strategy).strip().lower()
        self.strategy_params = dict(strategy_params or {})
        self.requested_symbols = list(symbols) if symbols else None
        self.start_date = start_date
        self.end_date = end_date
        self.starting_cash_override = starting_cash
        self.flatten_override = flatten_at_close
        self.latency_override = latency_ms
        self.event_blackout_override = event_blackout
        self.include_costs_override = include_costs
        self.write_results_override = write_results
        self.store_orders_override = store_orders_in_sql
        self.warmup_override = warmup_bars
        self.decision_interval_override = decision_interval_bars
        self.inputs = inputs
        self.run_id = run_id
        self.calendar = calendar or ExchangeCalendar()

    # ---------------------------------------------------------------- input prep
    def _load_inputs(self) -> DataBundle:
        if self.inputs is not None:
            return self.inputs
        if self.warehouse is None:
            raise ValueError("BacktestEngine requires a warehouse or pre-loaded inputs")
        symbols = resolve_symbols(self.cfg, self.strategy_name, self.requested_symbols)
        return load_backtest_inputs(
            self.warehouse, self.cfg, symbols=symbols, start_date=self.start_date, end_date=self.end_date,
            calendar=self.calendar, strict_symbols=self.strict_symbols,
        )

    # ---------------------------------------------------------------- run
    def run(self) -> BacktestResult:
        cfg = self.cfg
        bt = cfg.get("backtest", {}) or {}
        calendar = self.calendar
        mode = self.mode
        run_id = self.run_id or f"BT-{utc_now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"

        starting_cash = float(self.starting_cash_override if self.starting_cash_override is not None
                              else bt.get("starting_cash", 100_000.0))
        flatten_at_close = bool(self.flatten_override if self.flatten_override is not None else bt.get("flatten_at_close", True))
        latency_ms = float(self.latency_override if self.latency_override is not None
                           else bt.get("latency_ms", (cfg.get("execution", {}) or {}).get("latency_ms", 50.0)))
        latency_sec = max(0.0, latency_ms) / 1000.0
        include_costs = bool(self.include_costs_override if self.include_costs_override is not None
                             else bt.get("include_costs", True))
        write_results = bool(self.write_results_override if self.write_results_override is not None
                             else bt.get("write_results", True))
        store_orders_sql = bool(self.store_orders_override if self.store_orders_override is not None
                                else bt.get("store_orders_in_sql", True))
        store_orders_parquet = store_orders_sql
        warmup_bars = int(self.warmup_override if self.warmup_override is not None else bt.get("warmup_bars", 0))
        decision_interval = max(1, int(self.decision_interval_override if self.decision_interval_override is not None
                                       else bt.get("decision_interval_bars", 1)))
        slippage_mult = float(bt.get("slippage_multiplier", 1.0) or 1.0)
        slippage_mult = slippage_mult if include_costs else 0.0
        lot = float((cfg.get("costs", {}) or {}).get("limits", {}).get("lot_size", 1) or 1)

        session_cfg = cfg.get("session", {}) or {}
        portfolio_cfg = (cfg.get("strategies", {}) or {}).get("portfolio", {}) or {}
        tol_shares = float(portfolio_cfg.get("rebalance_tolerance_shares", 0) or 0)

        # --- data ------------------------------------------------------------
        bundle = self._load_inputs()
        feat = bundle.features.copy()
        if feat is None or feat.empty:
            raise ValueError("empty feature frame")
        feat["symbol"] = feat["symbol"].astype(str).str.upper()
        feat["ts_utc"] = pd.to_datetime(feat["ts_utc"], utc=True)
        feat["session_date"] = _to_session_dates(feat["session_date"])

        symbols = self.requested_symbols or resolve_symbols(cfg, self.strategy_name, None)
        present = set(feat["symbol"].unique())
        symbols = [s.upper() for s in symbols if s.upper() in present]
        if not symbols:  # fall back to every symbol in the features
            symbols = sorted(present)
        feat = feat[feat["symbol"].isin(symbols)].sort_values(["ts_utc", "symbol"]).reset_index(drop=True)

        # Prior-session ADV uses all loaded history (the lookback window) so a
        # backtest starting mid-history does not begin with missing liquidity data.
        sessions_all = list(pd.unique(feat["session_date"]))
        daily_vol = feat.groupby(["session_date", "symbol"], sort=True)["raw_volume"].sum().unstack("symbol")
        daily_vol = daily_vol.reindex(index=sessions_all, columns=symbols)
        adv_by_session = daily_vol.shift(1).rolling(20, min_periods=1).mean().reindex(index=sessions_all, columns=symbols)

        # Restrict to the requested simulation window (load_backtest_inputs adds lookback).
        w_start = bundle.window_start
        if w_start is None and self.start_date is not None:
            w_start = pd.Timestamp(self.start_date).date()
        w_end = bundle.window_end
        if w_end is None and self.end_date is not None:
            w_end = pd.Timestamp(self.end_date).date()
        if w_start is not None:
            feat = feat[feat["session_date"] >= w_start]
        if w_end is not None:
            feat = feat[feat["session_date"] <= w_end]
        feat = feat.reset_index(drop=True)
        if feat.empty:
            raise ValueError("no bars inside the requested backtest window")

        ts_list = pd.DatetimeIndex(sorted(feat["ts_utc"].unique()))
        T, S = len(ts_list), len(symbols)
        if T < 2:
            raise ValueError("backtest requires at least two bars")

        def pivot(df: pd.DataFrame, col: str, dt_col: str = "ts_utc") -> np.ndarray:
            m = df.pivot_table(index=dt_col, columns="symbol", values=col, aggfunc="last")
            return m.reindex(index=ts_list, columns=symbols).to_numpy(dtype=float)

        raw_open = pivot(feat, "raw_open")
        raw_close = pivot(feat, "raw_close")
        raw_high = pivot(feat, "raw_high")
        raw_low = pivot(feat, "raw_low")
        raw_volume = pivot(feat, "raw_volume")
        adj_close = pivot(feat, "close")
        rvol30 = pivot(feat, "realized_vol_30")

        with np.errstate(divide="ignore", invalid="ignore"):
            range_pct = np.where((raw_low > 0) & np.isfinite(raw_high) & np.isfinite(raw_low),
                                 (raw_high - raw_low) / raw_low, 0.0)
        range_pct = np.nan_to_num(range_pct, nan=0.0, posinf=0.0, neginf=0.0)
        sigma_daily = np.nan_to_num(rvol30 / math.sqrt(252.0), nan=0.0, posinf=0.0, neginf=0.0)

        # quotes aligned on bar-open timestamps (the snapshot at the fill moment)
        if bundle.quotes is not None and not bundle.quotes.empty:
            q = bundle.quotes.copy()
            q["symbol"] = q["symbol"].astype(str).str.upper()
            q["ts_utc"] = pd.to_datetime(q["ts_utc"], utc=True)
            q = q[q["symbol"].isin(symbols)].drop_duplicates(["ts_utc", "symbol"], keep="last")
            q = q.set_index(["ts_utc", "symbol"])
            bid = q["bid"].unstack("symbol").reindex(index=ts_list, columns=symbols).to_numpy(dtype=float)
            ask = q["ask"].unstack("symbol").reindex(index=ts_list, columns=symbols).to_numpy(dtype=float)
            q["_valid"] = (q["bid"] > 0) & (q["ask"] > 0) & (q["ask"] >= q["bid"])
            has_quote_arr = q["_valid"].unstack("symbol").reindex(index=ts_list, columns=symbols).fillna(False).to_numpy(dtype=bool)
        else:
            bid = np.full((T, S), np.nan)
            ask = np.full((T, S), np.nan)
            has_quote_arr = np.zeros((T, S), dtype=bool)

        # session dates per bar
        bar_session_s = pd.Series(pd.DatetimeIndex(ts_list).tz_convert(ET).date, index=range(T))
        bar_session = bar_session_s.to_numpy()
        sessions = list(pd.unique(bar_session_s))

        # session-local decision timing (handles DST and early closes)
        open_map = {d: pd.Timestamp(calendar.session_open(d)).tz_convert("UTC") for d in sessions}
        close_map = {d: pd.Timestamp(calendar.session_close(d)).tz_convert("UTC") for d in sessions}
        decision_ts_idx = ts_list + pd.Timedelta(minutes=1)
        dec_et = pd.Series(decision_ts_idx.tz_convert("UTC"))
        open_et = pd.to_datetime(bar_session_s.map(open_map), utc=True)
        close_et = pd.to_datetime(bar_session_s.map(close_map), utc=True)

        def _minutes(hhmm: str, default_minutes: int) -> int:
            try:
                hh, mm = str(hhmm).split(":")
                return int(hh) * 60 + int(mm)
            except Exception:
                return default_minutes

        flatten_min = _minutes(session_cfg.get("flatten_time", "15:55"), 15 * 60 + 55)
        flatten_offset = max(0, 16 * 60 - flatten_min)
        after_min = _minutes(session_cfg.get("no_new_entries_after", "15:45"), 15 * 60 + 45)
        no_entry_after_offset = max(0, 16 * 60 - after_min)
        before_min = _minutes(session_cfg.get("no_new_entries_before", "09:35"), 9 * 60 + 35)
        no_entry_before_offset = max(0, before_min - (9 * 60 + 30))
        flatten_flags = (dec_et >= close_et - pd.Timedelta(minutes=flatten_offset)).to_numpy()
        entry_blocked = ((dec_et >= close_et - pd.Timedelta(minutes=no_entry_after_offset))
                         | (dec_et < open_et + pd.Timedelta(minutes=no_entry_before_offset))).to_numpy()

        # average daily volume from prior sessions only (no look-ahead); bars in
        # the window index into the lookback-inclusive ADV table
        sess_pos = pd.Series(np.arange(len(sessions_all)), index=sessions_all)
        adv = adv_by_session.to_numpy(dtype=float)[sess_pos.reindex(bar_session_s).to_numpy()]
        adv = np.nan_to_num(adv, nan=0.0, posinf=0.0, neginf=0.0)

        # corporate actions by ex-date
        actions_by_date: dict[date, list[tuple[str, str, float]]] = {}
        if bundle.actions is not None and not bundle.actions.empty:
            act = bundle.actions.copy()
            act["ex_date"] = _to_session_dates(act["ex_date"])
            for r in act.itertuples(index=False):
                actions_by_date.setdefault(r.ex_date, []).append(
                    (str(r.symbol).upper(), str(r.action_type).lower(), float(r.value))
                )

        # events blackout settings
        risk_cfg = cfg.get("risk", {}) or {}
        eb_cfg = risk_cfg.get("event_blackout", {}) or {}
        eb_enabled = bool(eb_cfg.get("enabled", True)) if self.event_blackout_override is None else bool(self.event_blackout_override)
        eb_pre = float(eb_cfg.get("pre_minutes", 15.0))
        eb_post = float(eb_cfg.get("post_minutes", 30.0))
        events = bundle.events or EventCalendar([])

        def in_blackout(ts: pd.Timestamp) -> bool:
            if not eb_enabled or not events.events:
                return False
            return events.in_blackout(ts.to_pydatetime(), eb_pre, eb_post) is not None

        # --- strategy ----------------------------------------------------------
        strategy_obj = build_strategy(self.strategy_name, cfg, params=self.strategy_params)
        sig = strategy_obj.generate(feat, context={"warehouse": self.warehouse, "run_id": run_id})
        if "target_qty" not in sig.columns or len(sig) != len(feat):
            raise ValueError(f"strategy {self.strategy_name!r} returned an invalid signal frame")
        sig = sig.reset_index(drop=True)
        sig["symbol"] = sig["symbol"].astype(str).str.upper()
        sig["ts_utc"] = pd.to_datetime(sig["ts_utc"], utc=True)
        if "decision_ts" not in sig.columns:
            sig["decision_ts"] = sig["ts_utc"] + pd.Timedelta(minutes=1)
        sig["decision_ts"] = pd.to_datetime(sig["decision_ts"], utc=True)

        tgt_mat = sig.pivot_table(index="ts_utc", columns="symbol", values="target_qty", aggfunc="last")
        targets = tgt_mat.reindex(index=ts_list, columns=symbols).fillna(0.0).to_numpy(dtype=float)
        targets = np.nan_to_num(targets, nan=0.0, posinf=0.0, neginf=0.0)
        reason_mat = sig.assign(_r=sig["reason"].astype(str)).pivot_table(
            index="ts_utc", columns="symbol", values="_r", aggfunc="last"
        )
        reason_arr = reason_mat.reindex(index=ts_list, columns=symbols).fillna("").to_numpy(dtype=object)
        action_mat = sig.assign(_a=sig["action"].astype(str)).pivot_table(
            index="ts_utc", columns="symbol", values="_a", aggfunc="last"
        )
        action_arr = action_mat.reindex(index=ts_list, columns=symbols).fillna("HOLD").to_numpy(dtype=object)

        # --- broker -------------------------------------------------------------
        risk_limits = build_risk_limits(cfg)
        cost_model = make_cost_model(cfg, slippage_multiplier=slippage_mult)
        broker = SimBroker(
            cfg, starting_cash=starting_cash, calendar=calendar, instruments=bundle.instruments,
            cost_model=cost_model, risk_limits=risk_limits, mode=mode, include_costs=include_costs,
        )
        risk_ctrl = self.risk_controller
        if risk_ctrl is not None:
            risk_ctrl.bind_engine(broker.risk, limits=broker.limits)

        # --- output accumulators -----------------------------------------------
        orders_rows: list[dict[str, Any]] = []
        fills_rows: list[dict[str, Any]] = []
        risk_rows: list[dict[str, Any]] = []
        pending: list[dict[str, Any]] = []
        pos_qty = [0.0] * S
        held: set[int] = set()
        last_pending_by_si: dict[int, int] = {}  # not used for OMS; pending list is small

        eq_ts: list[pd.Timestamp] = []
        eq_sess: list[date] = []
        eq_equity: list[float] = []
        eq_cash: list[float] = []
        eq_gross: list[float] = []
        eq_net: list[float] = []

        positions_rows: list[dict[str, Any]] = []
        pnl_rows: list[dict[str, Any]] = []

        current_session: date | None = None
        peak_equity = starting_cash

        def record_events() -> None:
            for ev in broker.drain_events():
                risk_rows.append(ev)

        def record_controller_events() -> None:
            if risk_ctrl is not None:
                for ev in risk_ctrl.drain_events():
                    risk_rows.append(ev)

        for ti in range(T):
            ts = ts_list[ti]
            ts_py = ts.to_pydatetime()
            sess = bar_session[ti]

            # ---------------------------------------------------- 1) session start
            if sess != current_session:
                current_session = sess
                if risk_ctrl is not None:
                    risk_ctrl.on_session_start(sess, ts_py)
                    record_controller_events()
                broker.settle_proceeds(sess)
                acts = actions_by_date.get(sess)
                if acts:
                    for sym, kind, value in acts:
                        broker.apply_corporate_action(sym, kind, value, sess, ts_py)
                        if kind == "split" and sym in symbols:
                            si_ = symbols.index(sym)
                            if held and si_ in held:
                                pos_qty[si_] = float(broker.oms.position_qty(sym))
                    # Corporate-action audit events live in the broker event queue;
                    # drain them once so they are not duplicated by the fill loop.
                    record_events()

            # ---------------------------------------------------- 2) fills
            if pending:
                still_pending: list[dict[str, Any]] = []
                for po in pending:
                    if po["arrival_idx"] > ti:
                        still_pending.append(po)
                        continue
                    if po["arrival_idx"] < ti:  # pragma: no cover - defensive
                        continue
                    si = po["si"]
                    sym = symbols[si]
                    open_px = raw_open[ti, si]
                    if not (np.isfinite(open_px) and open_px > 0):
                        continue  # no bar for this symbol at this timestamp -> order lapses
                    if po["is_entry"] and entry_blocked[ti]:
                        continue  # session entry window blocks this entry at execution time
                    has_q = bool(has_quote_arr[ti, si]) and np.isfinite(bid[ti, si]) and np.isfinite(ask[ti, si])
                    fill_ts = ts + pd.Timedelta(milliseconds=max(0.0, latency_ms))
                    prev_mark = broker.marks.get(sym, float(open_px))
                    snap = MarketSnapshot(
                        bar_ts=ts, fill_ts=fill_ts, bar_open=float(open_px),
                        bid=float(bid[ti, si]) if has_q else float("nan"),
                        ask=float(ask[ti, si]) if has_q else float("nan"),
                        last_price=float(prev_mark), adv=float(adv[ti, si]),
                        sigma_daily=float(sigma_daily[ti, si]), bar_range_pct=float(range_pct[ti, si]),
                        quote_ts=ts if has_q else None,
                        quote_age_sec=latency_sec if has_q else 1e6,
                        event_blackout=in_blackout(fill_ts),
                    )
                    outcome: FillOutcome = broker.execute(
                        run_id=run_id, symbol=sym, side=po["side"], qty=po["qty"], snap=snap,
                        strategy=po["strategy"], reason=po["reason"], is_entry=po["is_entry"],
                        flatten_mode=po["flatten"],
                    )
                    sess_dec = calendar.session_date(po["decision_ts"].to_pydatetime())
                    orders_rows.append({
                        "order_id": outcome.order_id,
                        "ts_utc": po["decision_ts"],
                        "strategy": po["strategy"],
                        "symbol": sym,
                        "side": "BUY" if po["side"] == BUY else "SELL",
                        "order_type": "MARKET",
                        "qty": float(outcome.filled_qty if outcome.approved else outcome.requested_qty),
                        "limit_price": None,
                        "tif": "DAY",
                        "status": "FILLED" if outcome.approved else "REJECTED",
                        "filled_qty": float(outcome.filled_qty),
                        "avg_fill_price": float(outcome.price) if outcome.approved else None,
                        "broker_order_id": outcome.order_id,
                        "mode": mode,
                        "reason": po["reason"],
                        "reject_reason": ",".join(outcome.violations) if outcome.violations else None,
                        "is_entry": bool(po["is_entry"]),
                        "updated_at": fill_ts,
                        "session_date": sess_dec,
                    })
                    if outcome.approved:
                        fills_rows.append({
                            "fill_id": outcome.fill_id,
                            "order_id": outcome.order_id,
                            "ts_utc": fill_ts,
                            "symbol": sym,
                            "side": "BUY" if po["side"] == BUY else "SELL",
                            "qty": float(outcome.filled_qty),
                            "price": float(outcome.price),
                            "commission": float(outcome.commission),
                            "fees": float(outcome.fees),
                            "slippage": float(outcome.implicit_cost),
                            "liquidity": outcome.liquidity,
                            "strategy": po["strategy"],
                            "mode": mode,
                            "session_date": calendar.session_date(fill_ts.to_pydatetime()),
                        })
                        pos_qty[si] = float(broker.oms.position_qty(sym))
                        if abs(pos_qty[si]) > 1e-9:
                            held.add(si)
                        else:
                            held.discard(si)
                    record_events()
                pending = still_pending

            # ---------------------------------------------------- 3) mark to market
            for si in range(S):
                px = raw_close[ti, si]
                if np.isfinite(px) and px > 0:
                    broker.set_mark(symbols[si], float(px))

            # ---------------------------------------------------- 4) equity curve
            equity_now = float(broker.oms.equity())
            if equity_now > peak_equity:
                peak_equity = equity_now
            if np.isfinite(equity_now):
                eq_ts.append(ts)
                eq_sess.append(sess)
                eq_equity.append(equity_now)
                eq_cash.append(float(broker.oms.cash()))
                eq_gross.append(float(broker.oms.gross_exposure()))
                eq_net.append(float(broker.oms.net_exposure()))

            # ---------------------------------------------------- 4b) live risk layer
            if risk_ctrl is not None:
                risk_ctrl.on_equity(equity_now, ts_py)
                for si_ in range(S):
                    px_c = raw_close[ti, si_]
                    if np.isfinite(px_c) and px_c > 0:
                        sp_bps = None
                        if bool(has_quote_arr[ti, si_]):
                            mid_ = 0.5 * (bid[ti, si_] + ask[ti, si_])
                            if mid_ > 0 and np.isfinite(mid_):
                                sp_bps = float((ask[ti, si_] - bid[ti, si_]) / mid_ * 1e4)
                        optr = float(raw_open[ti, si_]) if np.isfinite(raw_open[ti, si_]) else None
                        risk_ctrl.observe_market(symbols[si_], close=float(px_c), open=optr, spread_bps=sp_bps)
                risk_ctrl.sync()
                record_controller_events()

            # ---------------------------------------------------- 5) end-of-day snapshot
            is_last_bar = (ti == T - 1) or (bar_session[ti + 1] != sess)
            if is_last_bar:
                dd = (peak_equity - equity_now) / peak_equity if peak_equity > 0 else 0.0
                eq_ts_py = ts.to_pydatetime()
                for pos in broker.oms.positions():
                    q = float(pos.qty)
                    if abs(q) <= 1e-9:
                        continue
                    sym = str(pos.symbol)
                    positions_rows.append({
                        "as_of_ts": ts, "mode": mode, "strategy": self.strategy_name, "symbol": sym,
                        "qty": q, "avg_price": float(pos.avg_price), "market_price": float(pos.last_price),
                        "market_value": q * float(pos.last_price), "realized_pnl": float(pos.realized_pnl),
                        "unrealized_pnl": float(pos.unrealized_pnl()),
                    })
                    pnl_rows.append({
                        "ts_utc": ts, "mode": mode, "strategy": self.strategy_name, "symbol": sym,
                        "realized_pnl": float(pos.realized_pnl), "unrealized_pnl": float(pos.unrealized_pnl()),
                        "fees": None, "net_pnl": float(pos.realized_pnl) + float(pos.unrealized_pnl()),
                        "gross_exposure": abs(q * float(pos.last_price)),
                        "net_exposure": q * float(pos.last_price), "equity": equity_now, "drawdown": dd,
                    })
                pnl_rows.append({
                    "ts_utc": ts, "mode": mode, "strategy": self.strategy_name, "symbol": "PORTFOLIO",
                    "realized_pnl": float(broker.oms.total_realized_pnl()),
                    "unrealized_pnl": float(broker.oms.total_unrealized_pnl()),
                    "fees": float(broker.oms.total_fees()),
                    "net_pnl": equity_now - starting_cash,
                    "gross_exposure": float(broker.oms.gross_exposure()),
                    "net_exposure": float(broker.oms.net_exposure()),
                    "equity": equity_now, "drawdown": dd,
                })

            # ---------------------------------------------------- 6) decisions at bar close
            risk_halt = bool(risk_ctrl is not None and risk_ctrl.trading_halted)
            flatten_forced = bool((flatten_at_close and flatten_flags[ti]) or risk_halt)
            do_decision = (ti >= warmup_bars) and ((ti - warmup_bars) % decision_interval == 0)
            if not (do_decision or flatten_forced):
                continue
            if ti + 1 >= T:
                continue
            decision_ts = decision_ts_idx[ti]
            arrival_ts = decision_ts + pd.Timedelta(milliseconds=max(0.0, latency_ms))
            # Fill bar: next bar; if latency pushes past that bar's end, the bar covering arrival.
            j = ti + 1
            while j < T and ts_list[j] + pd.Timedelta(minutes=1) <= arrival_ts:
                j += 1
            if j >= T:
                continue

            for si in range(S):
                cur = pos_qty[si]
                # Liquidity-data warm-up: no order decisions before prior-session
                # volume exists (otherwise the risk layer would rightly reject
                # every order with NO_ADV_LIQUIDITY_DATA on the first session).
                if not (adv[ti, si] > 0.0) and not (risk_halt and abs(cur) > 0.0):
                    continue
                if flatten_forced:
                    target = 0.0
                else:
                    target = float(targets[ti, si])
                    if lot != 1.0:
                        target = math.floor(abs(target) / lot + 1e-9) * lot * (1.0 if target >= 0 else -1.0)
                delta = target - cur
                if flatten_forced and abs(cur) > 1e-9:
                    pass  # always flatten
                elif abs(delta) < 0.5 or abs(delta) <= tol_shares:
                    continue
                qty = math.floor(abs(delta) / lot + 1e-9) * lot
                if qty <= 0:
                    continue
                side = BUY if delta > 0 else SELL
                signed_qty = qty if side == BUY else -qty
                new_qty = cur + signed_qty
                is_entry = abs(new_qty) > abs(cur) + 1e-9
                if flatten_forced:
                    is_entry = False
                elif is_entry and entry_blocked[ti]:
                    continue
                # Replace any not-yet-executed decision for the same symbol.
                if any(p["si"] == si for p in pending):
                    pending = [p for p in pending if p["si"] != si]
                if risk_halt and abs(delta) > 0:
                    reason = "risk_halt_flatten"
                elif flatten_forced:
                    reason = "flatten_at_close"
                else:
                    act = str(action_arr[ti, si])
                    rsn = str(reason_arr[ti, si])
                    reason = f"{self.strategy_name}: target {target:g} ({act}) {rsn}".strip() if rsn else f"{self.strategy_name}: target {target:g}"
                pending.append({
                    "si": si, "symbol": symbols[si], "side": side, "qty": float(qty),
                    "is_entry": bool(is_entry), "reason": reason[:400], "strategy": self.strategy_name,
                    "decision_ts": decision_ts, "arrival_idx": j,
                    "flatten": bool(risk_halt and not is_entry),
                })

        # ------------------------------------------------------------------ results
        equity_df = pd.DataFrame({
            "ts_utc": pd.DatetimeIndex(eq_ts).tz_convert("UTC"),
            "session_date": eq_sess, "equity": np.asarray(eq_equity, dtype=float),
            "cash": np.asarray(eq_cash, dtype=float), "gross_exposure": np.asarray(eq_gross, dtype=float),
            "net_exposure": np.asarray(eq_net, dtype=float),
        })

        orders_df = pd.DataFrame(orders_rows, columns=[
            "order_id", "ts_utc", "strategy", "symbol", "side", "order_type", "qty", "limit_price", "tif", "status",
            "filled_qty", "avg_fill_price", "broker_order_id", "mode", "reason", "reject_reason", "is_entry",
            "updated_at", "session_date",
        ])
        fills_df = pd.DataFrame(fills_rows, columns=[
            "fill_id", "order_id", "ts_utc", "symbol", "side", "qty", "price", "commission", "fees", "slippage",
            "liquidity", "strategy", "mode", "session_date",
        ])
        risk_events_df = pd.DataFrame(risk_rows, columns=[
            "event_id", "ts_utc", "severity", "rule", "symbol", "message", "action", "details_json", "mode",
            "session_date",
        ])
        positions_eod = pd.DataFrame(positions_rows, columns=[
            "as_of_ts", "mode", "strategy", "symbol", "qty", "avg_price", "market_price", "market_value",
            "realized_pnl", "unrealized_pnl",
        ])
        pnl_eod = pd.DataFrame(pnl_rows, columns=[
            "ts_utc", "mode", "strategy", "symbol", "realized_pnl", "unrealized_pnl", "fees", "net_pnl",
            "gross_exposure", "net_exposure", "equity", "drawdown",
        ])

        if not fills_df.empty:
            fills_for_rt = fills_df.copy()
            fills_for_rt["seq"] = np.arange(len(fills_for_rt))
            fills_for_rt["ts"] = pd.to_datetime(fills_for_rt["ts_utc"], utc=True)
            fills_for_rt["side"] = fills_for_rt["side"].map({"BUY": 0, "SELL": 1}).astype(int)
            round_trips = build_round_trips(fills_for_rt)
        else:
            round_trips = pd.DataFrame()
        # normalise timestamp columns to UTC-aware datetimes
        for col in ("ts_utc", "updated_at"):
            if col in orders_df.columns:
                orders_df[col] = pd.to_datetime(orders_df[col], utc=True, errors="coerce")
        for df_ in (fills_df, risk_events_df, positions_eod, pnl_eod):
            for col in list(df_.columns):
                if col in ("ts_utc", "as_of_ts"):
                    df_[col] = pd.to_datetime(df_[col], utc=True, errors="coerce")

        # signal log: action changes (excluding HOLD) after warmup
        signals_log = self._build_signal_log(sig, feat, ts_list, warmup_bars, run_id, mode)

        # benchmark: adjusted (total-return) buy & hold of the configured ETF
        bench_sym = str((cfg.get("backtest", {}) or {}).get("benchmark", "SPY")).upper()
        bench_ret = None
        if bench_sym in symbols:
            bi = symbols.index(bench_sym)
            series_ = adj_close[:, bi]
            ok = np.isfinite(series_) & (series_ > 0)
            if ok.sum() >= 2:
                bench_ret = float(series_[ok][-1] / series_[ok][0] - 1.0)

        metrics = compute_metrics(
            equity_df, fills_df, orders_df, risk_events_df, round_trips,
            starting_cash=starting_cash, benchmark_return=bench_ret, benchmark_symbol=bench_sym,
        )
        metrics["strategy"] = self.strategy_name
        metrics["mode"] = mode
        metrics["data_source"] = self._data_source() if self.warehouse is not None else "preloaded"
        metrics["bar_interval_minutes"] = 1
        metrics["session_span"] = {"start": str(eq_sess[0]), "end": str(eq_sess[-1])}
        metrics["run_settings"] = {
            "starting_cash": starting_cash, "flatten_at_close": flatten_at_close, "latency_ms": latency_ms,
            "include_costs": include_costs, "warmup_bars": warmup_bars, "decision_interval_bars": decision_interval,
            "event_blackout": eb_enabled, "cash_account": bool(risk_limits.cash_account),
            "allow_short_selling": bool(risk_limits.allow_short_selling),
            "slippage_multiplier": slippage_mult,
            "universe_source": self.universe_plan.get("source", "default"),
        }
        if self.universe_plan:
            metrics["universe"] = dict(self.universe_plan)
        metrics = json_safe(metrics)

        run_cfg = {
            "run_id": run_id, "strategy": self.strategy_name, "symbols": symbols,
            "start_date": str(eq_sess[0]), "end_date": str(eq_sess[-1]),
            "strategy_params": strategy_obj.params,
            "settings": metrics["run_settings"],
            "data_source": metrics["data_source"],
        }
        if self.universe_plan:
            run_cfg["universe"] = dict(self.universe_plan)

        result = BacktestResult(
            run_id=run_id, strategy=self.strategy_name, metrics=metrics, equity=equity_df,
            orders=orders_df, fills=fills_df, round_trips=round_trips, risk_events=risk_events_df,
            signals=signals_log, positions_eod=positions_eod, pnl_eod=pnl_eod, run_config=run_cfg,
            universe=dict(self.universe_plan),
        )

        if write_results:
            self._persist(result, store_orders_sql=store_orders_sql, store_orders_parquet=store_orders_parquet)
        return result

    # ------------------------------------------------------------------ helpers
    def _data_source(self) -> str:
        try:
            srcs = self.warehouse.sql.query_df(
                "SELECT DISTINCT source FROM bars WHERE is_adjusted = TRUE"
            )["source"].dropna().astype(str).unique().tolist()
        except Exception:  # pragma: no cover
            return "unknown"
        return ",".join(sorted(srcs)) if srcs else "unknown"

    def _build_signal_log(self, sig: pd.DataFrame, feat: pd.DataFrame, ts_list: pd.DatetimeIndex,
                          warmup_bars: int, run_id: str, mode: str) -> pd.DataFrame:
        cols = [
            "signal_id", "ts_utc", "strategy", "symbol", "side", "target_qty", "target_notional", "strength",
            "horizon_bars", "price", "reason", "features_json", "mode", "session_date",
        ]
        s = sig[["symbol", "ts_utc", "decision_ts", "session_date", "action", "target_qty", "strength",
                 "reason", "price", "horizon_bars"]].copy()
        s = s.sort_values(["symbol", "ts_utc"]).reset_index(drop=True)
        prev = s.groupby("symbol")["action"].shift(1).fillna("HOLD")
        mask = (s["action"].astype(str) != "HOLD") & (s["action"].astype(str) != prev.astype(str))
        if warmup_bars > 0 and warmup_bars < len(ts_list):
            mask &= s["ts_utc"] >= ts_list[warmup_bars]
        logs = s[mask].copy()
        if logs.empty:
            return pd.DataFrame(columns=cols)
        fcols = [c for c in ("rsi_14", "macd_hist", "vol_ratio", "vwap_dev_pct", "bb_pctb", "spread_bps",
                             "book_imbalance", "realized_vol_30", "sma_20", "sma_50") if c in feat.columns]
        fmap = feat[["symbol", "ts_utc", *fcols]].drop_duplicates(["symbol", "ts_utc"], keep="last")
        logs = logs.merge(fmap, on=["symbol", "ts_utc"], how="left")

        def _fjson(row) -> str:
            d = {}
            for c in fcols:
                v = row[c]
                if isinstance(v, (int, float, np.integer, np.floating)) and np.isfinite(v):
                    d[c] = round(float(v), 6)
            return json.dumps(d, sort_keys=True)

        logs["features_json"] = logs.apply(_fjson, axis=1) if fcols else "{}"
        logs["signal_id"] = [f"{run_id}-S-{i:06d}" for i in range(1, len(logs) + 1)]
        logs["strategy"] = self.strategy_name
        logs["side"] = logs["action"].astype(str)
        logs["target_qty"] = logs["target_qty"].astype(float)
        logs["price"] = pd.to_numeric(logs["price"], errors="coerce")
        logs["target_notional"] = logs["target_qty"] * logs["price"]
        logs["mode"] = mode
        logs["ts_utc"] = pd.to_datetime(logs["decision_ts"], utc=True)
        logs["horizon_bars"] = pd.to_numeric(logs["horizon_bars"], errors="coerce").fillna(1).astype(int)
        logs["strength"] = pd.to_numeric(logs["strength"], errors="coerce").fillna(0.0)
        logs["session_date"] = _to_session_dates(logs["session_date"])
        return logs[cols].reset_index(drop=True)

    def _persist(self, result: BacktestResult, *, store_orders_sql: bool = True,
                 store_orders_parquet: bool = True) -> None:
        cfg = self.cfg
        reports_root = get_path(cfg, "reports_dir")
        rdir = reports_root / result.run_id
        rdir.mkdir(parents=True, exist_ok=True)
        result.report_dir = rdir

        # ---- files -----------------------------------------------------------
        m = result.metrics
        write_json(rdir / "metrics.json", m)
        write_json(rdir / "run_config.json", result.run_config)
        result.equity.to_csv(rdir / "equity.csv", index=False)
        result.round_trips.to_csv(rdir / "trades.csv", index=False)
        result.orders.to_csv(rdir / "orders.csv", index=False)
        result.fills.to_csv(rdir / "fills.csv", index=False)
        result.signals.to_csv(rdir / "signals.csv", index=False)
        result.risk_events.to_csv(rdir / "risk_events.csv", index=False)
        summary_path = rdir / "summary.md"
        summary_path.write_text(self._render_summary(result), encoding="utf-8")
        result.report_path = str(summary_path)

        # ---- warehouse -------------------------------------------------------
        if self.warehouse is None:
            return
        wh = self.warehouse
        if store_orders_sql and not result.orders.empty:
            wh.write("orders", result.orders, parquet=store_orders_parquet, date_col="session_date")
        if not result.fills.empty:
            wh.write("fills", result.fills, parquet=True, date_col="session_date")
        if not result.signals.empty:
            wh.write("signals", result.signals, parquet=True, date_col="session_date")
        if not result.risk_events.empty:
            wh.write("risk_events", result.risk_events, parquet=True, date_col="session_date")
        if not result.positions_eod.empty:
            wh.write("positions", result.positions_eod, parquet=False, date_col=None)
        if not result.pnl_eod.empty:
            wh.write("pnl", result.pnl_eod, parquet=False, date_col=None)
        runs_df = pd.DataFrame([{
            "run_id": result.run_id,
            "created_ts": utc_now(),
            "strategy": result.strategy,
            "config_json": json.dumps(json_safe(result.run_config), default=str),
            "start_date": date.fromisoformat(result.run_config["start_date"]),
            "end_date": date.fromisoformat(result.run_config["end_date"]),
            "metrics_json": json.dumps(m, default=str),
            "report_path": result.report_path,
        }])
        wh.write("backtest_runs", runs_df, parquet=False, date_col=None)

    @staticmethod
    def _render_summary(result: BacktestResult) -> str:
        m = result.metrics
        def pct(v):
            return "n/a" if v is None else f"{100.0 * float(v):.2f}%"
        def num(v, fmt="{:.2f}"):
            return "n/a" if v is None else fmt.format(float(v))
        lines = [
            f"# Backtest report: {result.strategy}",
            "",
            f"- Run id: `{result.run_id}`",
            f"- Symbols: {', '.join(result.run_config.get('symbols', []))}",
            f"- Period: {m['session_span']['start']} to {m['session_span']['end']} ({m['trading_days']} sessions, {m['bars']} bars)",
            f"- Data source: {m.get('data_source')}",
            f"- Settings: {json.dumps(m.get('run_settings', {}), sort_keys=True)}",
            "",
            "## Performance (net of commissions, regulatory fees and execution costs)",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Starting cash | ${m['starting_cash']:,.2f} |",
            f"| Ending equity | ${m['ending_equity']:,.2f} |",
            f"| Net PnL | ${m['net_pnl']:,.2f} |",
            f"| Total return | {pct(m['total_return'])} |",
            f"| Annualized return | {pct(m['annualized_return'])} |",
            f"| Annualized volatility | {pct(m['annualized_volatility'])} |",
            f"| Sharpe (daily, ann. 252) | {num(m['sharpe'])} |",
            f"| Sortino | {num(m['sortino'])} |",
            f"| Max drawdown (intraday) | {pct(m['max_drawdown'])} |",
            f"| Max drawdown (daily close) | {pct(m['max_drawdown_daily'])} |",
            f"| Calmar | {num(m['calmar'])} |",
            f"| Benchmark ({m.get('benchmark_symbol', 'n/a')}) buy & hold | {pct(m.get('benchmark_return'))} |",
            f"| Excess return vs benchmark | {pct(m.get('excess_return_vs_benchmark'))} |",
            "",
            "## Costs",
            "",
            f"- Total costs: ${m['total_costs']:,.2f} ({pct(m['costs_pct_of_starting'])} of starting cash)",
            f"  - commissions: ${m['total_commission']:,.2f}",
            f"  - regulatory fees: ${m['total_regulatory_fees']:,.2f}",
            f"  - implicit (spread/slippage/impact): ${m['total_implicit_costs']:,.2f}",
            f"- Orders: {m['orders']}, fills: {m['fills']}, round trips: {m['trades']}",
            f"- Turnover (traded notional / avg equity): {num(m['turnover'])}x",
            "",
            "## Trades",
            "",
            f"- Win rate: {pct(m['win_rate'])}",
            f"- Profit factor: {num(m['profit_factor'])}",
            f"- Avg trade PnL: ${num(m['avg_trade_pnl'])} (win ${num(m['avg_win'])}, loss ${num(m['avg_loss'])})",
            f"- Largest win / loss: ${num(m['largest_win'])} / ${num(m['largest_loss'])}",
            f"- Avg holding time: {num(m['avg_holding_minutes'], '{:.1f}')} minutes",
            "",
            "## Exposure",
            "",
            f"- Avg gross exposure: ${m['avg_gross_exposure']:,.2f}; max: ${m['max_gross_exposure']:,.2f}",
            f"- Avg net exposure: ${m['avg_net_exposure']:,.2f}",
            f"- Avg gross exposure / equity: {pct(m['avg_exposure_pct'])}; max: {pct(m['max_exposure_pct'])}",
            f"- Time in market: {pct(m['pct_time_in_market'])}",
            "",
            "## Risk layer",
            "",
            f"- Rejected orders: {m['risk_rejections']}; adjusted orders: {m['risk_adjustments']}",
        ]
        if m.get("risk_violations"):
            for rule, cnt in sorted(m["risk_violations"].items(), key=lambda kv: (-kv[1], kv[0])):
                lines.append(f"  - {rule}: {cnt}")
        if m.get("per_strategy"):
            lines += ["", "## Per-strategy attribution", "", "| Strategy | Trades | Win rate | Net PnL | Fees |", "|---|---|---|---|---|"]
            for sname, st in m["per_strategy"].items():
                lines.append(f"| {sname} | {st['trades']} | {pct(st['win_rate'])} | ${st['net_pnl']:,.2f} | ${st['fees']:,.2f} |")
        if m.get("data_source") == "synthetic":
            lines += [
                "",
                "> **Synthetic data notice:** this run used the deterministic synthetic generator "
                "(`source='synthetic'`). Results demonstrate engine mechanics and are not evidence of real alpha.",
            ]
        return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ convenience
def _plan_to_metadata(plan: UniversePlan) -> dict[str, Any]:
    return plan.to_dict()


def run_backtest(
    cfg: Mapping[str, Any],
    warehouse=None,
    *,
    strategy: str = "legacy",
    symbols: Sequence[str] | None = None,
    allow_synthetic_fallback: bool | None = None,
    **kwargs: Any,
) -> BacktestResult:
    """Run one backtest and return its ``BacktestResult``.

    User-supplied ETF lists (``symbols`` / env / ``universe.custom.symbols``)
    are validated (1-10 unique symbols, no leveraged/inverse/ETN). If the list
    fails validation or warehouse data loading, the configured synthetic
    universe is used as an explicit, logged troubleshooting fallback unless
    ``allow_synthetic_fallback=False``.
    """
    plan = resolve_universe_plan(cfg, symbols, allow_fallback=allow_synthetic_fallback)
    resolved: list[str] | None = list(plan.symbols) if plan.symbols is not None else None
    auto_ingest = bool(
        ((cfg.get("universe", {}) or {}).get("custom", {}) or {}).get("auto_ingest_synthetic", True)
    )
    if plan.fallback and warehouse is not None and auto_ingest:
        ensure_synthetic_universe_data(
            warehouse, cfg, plan.symbols or [],
            start_date=kwargs.get("start_date"), end_date=kwargs.get("end_date"),
        )

    def _run(plan_: UniversePlan, syms: list[str] | None) -> BacktestResult:
        engine = BacktestEngine(
            cfg, warehouse, strategy=strategy, symbols=syms,
            strict_symbols=bool(plan_.custom and plan_.requires_all_symbols),
            universe_plan=_plan_to_metadata(plan_), **kwargs,
        )
        return engine.run()

    try:
        return _run(plan, resolved)
    except UniverseDataError as exc:
        if not plan.custom or not synthetic_fallback_enabled(cfg, allow_synthetic_fallback):
            raise
        fb_plan = make_fallback_plan(
            cfg, requested=plan.requested,
            reason=f"custom ETF data loading failed: {exc}",
        )
        custom_cfg = (cfg.get("universe", {}) or {}).get("custom", {}) or {}
        if warehouse is not None and bool(custom_cfg.get("auto_ingest_synthetic", True)):
            ensure_synthetic_universe_data(
                warehouse, cfg, fb_plan.symbols or [],
                start_date=kwargs.get("start_date"), end_date=kwargs.get("end_date"),
            )
        return _run(fb_plan, list(fb_plan.symbols or []))
