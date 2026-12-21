"""Command-line entry point.

Run as ``python -m etf_system.cli <group> <command> [options]`` from the
project root (with ``PYTHONPATH=src``). New command groups are added as later
phases land; every command prints a JSON summary and returns a non-zero exit
code on failure so it can be used from schedulers and CI.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Sequence


def _print(obj: Any) -> None:
    print(json.dumps(obj, indent=2, default=str))


def _resolve_cli_symbols(cfg: dict[str, Any], explicit: str | None, *, allow_fallback: bool = True):
    """Resolve an explicit/env/config user ETF list for a CLI command.

    Returns ``(symbols, plan)``. ``symbols`` is ``None`` when no custom list is
    configured or supplied. Validation/fallback warnings are emitted on the
    ``etf_system.universe`` logger.
    """
    from .data.universe import resolve_universe_plan

    plan = resolve_universe_plan(cfg, explicit, allow_fallback=allow_fallback)
    meta = plan.to_dict() if (plan.custom or plan.fallback or plan.symbols is not None) else None
    return list(plan.symbols) if plan.symbols is not None else None, meta


# --------------------------------------------------------------------------- data
def _cmd_data_ingest_synthetic(args: argparse.Namespace) -> int:
    from .config import load_config, get_path
    from .data.ingest import ingest_synthetic
    from .data.store import DataWarehouse

    cfg = load_config(args.mode)
    symbols, meta = _resolve_cli_symbols(
        cfg, args.symbols, allow_fallback=not getattr(args, "no_fallback", False)
    )
    wh = DataWarehouse.from_config(cfg)
    try:
        summary = ingest_synthetic(
            wh,
            cfg,
            symbols=symbols,
            n_days=args.days,
            end_date=args.end_date,
            seed=args.seed,
        )
    finally:
        wh.close()
    summary["warehouse"] = str(get_path(cfg, "warehouse"))
    summary["parquet_dir"] = str(get_path(cfg, "parquet_dir"))
    if meta is not None:
        summary["universe"] = meta
    _print(summary)
    return 0 if summary.get("quality_passed", False) else 1


def _cmd_data_ingest_csv(args: argparse.Namespace) -> int:
    from .config import load_config
    from .data.ingest import ingest_csv
    from .data.store import DataWarehouse

    cfg = load_config(args.mode)
    wh = DataWarehouse.from_config(cfg)
    try:
        summary = ingest_csv(
            wh,
            cfg,
            args.bars_csv,
            source=args.source,
            interval=args.interval,
            actions_csv=args.actions_csv,
            quotes_csv=args.quotes_csv,
        )
    finally:
        wh.close()
    _print(summary)
    return 0 if summary.get("quality_passed", False) else 1


def _cmd_data_ingest_alpaca(args: argparse.Namespace) -> int:
    from datetime import datetime, timezone

    from .config import load_config
    from .data.ingest import ingest_alpaca
    from .data.store import DataWarehouse

    cfg = load_config(args.mode)
    symbols, meta = _resolve_cli_symbols(
        cfg, args.symbols, allow_fallback=not getattr(args, "no_fallback", False)
    )
    if not symbols:
        symbols = [str(s).upper() for s in ((cfg.get("universe", {}) or {}).get("defaults") or [])]
    if not symbols:
        _print({"error": "no symbols supplied and no universe configured"})
        return 1
    start = datetime.fromisoformat(args.start).replace(tzinfo=timezone.utc)
    end = datetime.fromisoformat(args.end).replace(tzinfo=timezone.utc)
    wh = DataWarehouse.from_config(cfg)
    try:
        summary = ingest_alpaca(
            wh,
            cfg,
            symbols,
            start,
            end,
            feed=args.feed,
            fetch_quotes=not args.no_quotes,
            actions_csv=args.actions_csv,
        )
    finally:
        wh.close()
    if meta is not None:
        summary["universe"] = meta
    _print(summary)
    return 0 if summary.get("quality_passed", False) else 1


def _cmd_data_ingest_databento(args: argparse.Namespace) -> int:
    from .config import load_config
    from .data.ingest import ingest_databento
    from .data.store import DataWarehouse

    cfg = load_config(args.mode)
    symbols, meta = _resolve_cli_symbols(
        cfg, args.symbols, allow_fallback=not getattr(args, "no_fallback", False)
    )
    if not symbols:
        symbols = [str(s).upper() for s in ((cfg.get("universe", {}) or {}).get("defaults") or [])]
    if not symbols:
        _print({"error": "no symbols supplied and no universe configured"})
        return 1
    wh = DataWarehouse.from_config(cfg)
    try:
        summary = ingest_databento(
            wh,
            cfg,
            symbols,
            args.start,
            args.end,
            schema=args.schema,
        )
    finally:
        wh.close()
    if meta is not None:
        summary["universe"] = meta
    _print(summary)
    return 0 if summary.get("quality_passed", False) else 1


def _cmd_data_status(args: argparse.Namespace) -> int:
    from .config import load_config, get_path
    from .data.store import DuckDBWarehouse

    cfg = load_config(args.mode)
    db_path = get_path(cfg, "warehouse")
    if not db_path.exists():
        _print({"warehouse": str(db_path), "exists": False, "tables": {}})
        return 1
    sql = DuckDBWarehouse(db_path, get_path(cfg, "migrations_dir"), read_only=True)
    try:
        tables = {}
        for t in sorted(sql.table_names()):
            if t == "schema_migrations":
                continue
            tables[t] = int(sql.query_one(f'SELECT COUNT(*) FROM "{t}"') or 0)
        out = {
            "warehouse": str(db_path),
            "exists": True,
            "tables": tables,
            "bar_sources": sql.query_df(
                "SELECT source, is_adjusted, COUNT(*) AS bars FROM bars GROUP BY 1, 2 ORDER BY 1, 2"
            ).to_dict(orient="records") if tables.get("bars") else [],
            "applied_migrations": sql.query_df("SELECT version FROM schema_migrations ORDER BY version")["version"].tolist(),
        }
    finally:
        sql.close()
    _print(out)
    return 0


# ----------------------------------------------------------------------- features
def _cmd_features_build(args: argparse.Namespace) -> int:
    from .config import load_config, get_path
    from .data.store import DataWarehouse
    from .features import FEATURE_SET, compute_features, store_features
    from .timeutils import ExchangeCalendar

    cfg = load_config(args.mode)
    wh = DataWarehouse.from_config(cfg)
    try:
        sql = wh.sql
        cols = "symbol, interval, ts_utc, session_date, open, high, low, close, volume, vwap"
        adj = sql.query_df(f"SELECT {cols} FROM bars WHERE is_adjusted = TRUE")
        raw = sql.query_df(f"SELECT {cols} FROM bars WHERE is_adjusted = FALSE")
        if adj.empty:
            _print({"error": "no adjusted bars in warehouse; ingest data first"})
            return 1
        symbols = sorted(adj["symbol"].astype(str).str.upper().unique().tolist())
        symbol_plan = None
        wanted_list: list[str] | None = None
        if args.symbols:
            wanted_list = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
        else:
            from .data.universe import resolve_universe_plan

            default_plan = resolve_universe_plan(cfg, None)
            if default_plan.symbols is not None:
                symbol_plan = default_plan
                wanted_list = list(default_plan.symbols)
        if wanted_list is not None:
            wanted = set(wanted_list)
            symbols = [s for s in symbols if s in wanted]
            adj = adj[adj["symbol"].astype(str).str.upper().isin(wanted)]
            raw = raw[raw["symbol"].astype(str).str.upper().isin(wanted)]
        quotes = sql.query_df("SELECT symbol, ts_utc, bid, ask, bid_size, ask_size FROM quotes")
        fundamentals = sql.query_df("SELECT * FROM fundamentals")
        features = compute_features(
            adj, raw_bars=raw if not raw.empty else None, quotes=quotes if not quotes.empty else None,
            fundamentals=fundamentals if not fundamentals.empty else None, cfg=cfg, calendar=ExchangeCalendar(),
        )
        stored = {"long_rows": 0, "features": 0, "sql_rows": 0}
        if not args.no_store:
            stored = store_features(wh, features, cfg=cfg, feature_set=FEATURE_SET, parquet=True, write_sql=True)
        out = {
            "symbols": symbols,
            "rows": int(len(features)),
            "bars": int(features["ts_utc"].nunique()),
            "sessions": int(features["session_date"].nunique()),
            "sessions_start": str(features["session_date"].min()),
            "sessions_end": str(features["session_date"].max()),
            "feature_set": FEATURE_SET,
            "stored": stored,
            "feature_columns": [c for c in features.columns if c in (
                "ret_1", "sma_20", "sma_50", "ema_12", "rsi_14", "macd", "macd_signal", "macd_hist", "bb_pctb",
                "bb_bandwidth", "vol_ma_20", "vol_ratio", "vwap_session", "vwap_dev_pct", "realized_vol_30",
                "spread_bps", "book_imbalance", "minutes_since_open", "time_of_day",
            )],
            "nan_counts": {c: int(features[c].isna().sum()) for c in (
                "sma_50", "rsi_14", "vol_ratio", "vwap_dev_pct", "realized_vol_30", "spread_bps", "book_imbalance",
            ) if c in features.columns},
            "warehouse": str(get_path(cfg, "warehouse")),
        }
        if symbol_plan is not None:
            out["universe"] = symbol_plan.to_dict()
        _print(out)
        return 0
    finally:
        wh.close()


# ----------------------------------------------------------------------- backtest
def _cmd_backtest_run(args: argparse.Namespace) -> int:
    from .backtest import run_backtest
    from .config import load_config
    from .data.store import DataWarehouse

    cfg = load_config(args.mode)
    wh = DataWarehouse.from_config(cfg)
    try:
        kwargs = {}
        if args.symbols is not None:
            kwargs["symbols"] = args.symbols
        if getattr(args, "no_fallback", False):
            kwargs["allow_synthetic_fallback"] = False
        if args.start:
            kwargs["start_date"] = args.start
        if args.end:
            kwargs["end_date"] = args.end
        if args.cash is not None:
            kwargs["starting_cash"] = args.cash
        if args.no_flatten:
            kwargs["flatten_at_close"] = False
        if args.no_costs:
            kwargs["include_costs"] = False
        if args.no_write:
            kwargs["write_results"] = False
        if args.params:
            kwargs["strategy_params"] = json.loads(args.params)
        result = run_backtest(cfg, wh, strategy=args.strategy, **kwargs)
        out = result.summary()
        # compact top-level block for quick reading
        out["headline"] = {
            k: result.metrics.get(k) for k in (
                "total_return", "net_pnl", "sharpe", "max_drawdown", "trades", "win_rate",
                "total_costs", "risk_rejections", "benchmark_return", "excess_return_vs_benchmark",
            )
        }
        _print(out)
        return 0
    except (KeyError, ValueError) as exc:
        _print({"error": str(exc)})
        return 1
    finally:
        wh.close()


def _cmd_backtest_list(args: argparse.Namespace) -> int:
    import json as _json

    from .config import load_config, get_path
    from .data.store import DuckDBWarehouse

    cfg = load_config(args.mode)
    db_path = get_path(cfg, "warehouse")
    if not db_path.exists():
        _print({"runs": [], "warehouse": str(db_path), "exists": False})
        return 0
    sql = DuckDBWarehouse(db_path, get_path(cfg, "migrations_dir"), read_only=True)
    try:
        df = sql.query_df(
            "SELECT run_id, created_ts, strategy, start_date, end_date, metrics_json, report_path "
            "FROM backtest_runs ORDER BY created_ts DESC, run_id DESC"
            + (f" LIMIT {int(args.limit)}" if args.limit else "")
        )
    finally:
        sql.close()
    runs = []
    for r in df.to_dict(orient="records"):
        m = {}
        try:
            m = _json.loads(r.get("metrics_json") or "{}")
        except Exception:
            pass
        runs.append({
            "run_id": r["run_id"], "created_ts": r["created_ts"], "strategy": r["strategy"],
            "start_date": str(r["start_date"]), "end_date": str(r["end_date"]),
            "net_pnl": m.get("net_pnl"), "total_return": m.get("total_return"), "sharpe": m.get("sharpe"),
            "max_drawdown": m.get("max_drawdown"), "trades": m.get("trades"),
            "win_rate": m.get("win_rate"), "total_costs": m.get("total_costs"),
            "risk_rejections": m.get("risk_rejections"),
            "benchmark_return": m.get("benchmark_return"), "data_source": m.get("data_source"),
            "report_path": r.get("report_path"),
        })
    _print({"runs": runs, "count": len(runs)})
    return 0


# --------------------------------------------------------------------------- ml
def _cmd_ml_train(args: argparse.Namespace) -> int:
    from .backtest.engine import load_backtest_inputs
    from .config import load_config, get_path
    from .data.store import DataWarehouse
    from .data.universe import (
        UniverseDataError,
        make_fallback_plan,
        resolve_universe_plan,
        synthetic_fallback_enabled,
    )
    from .data.ingest import ensure_synthetic_universe_data
    from .ml import run_ml_walk_forward

    cfg = load_config(args.mode)
    overrides = json.loads(args.params) if args.params else {}
    wh = DataWarehouse.from_config(cfg)
    try:
        allow_fb = not getattr(args, "no_fallback", False)
        plan = resolve_universe_plan(cfg, args.symbols, allow_fallback=allow_fb)
        if plan.symbols is not None:
            symbols = [str(s).upper() for s in plan.symbols]
        else:
            from .backtest.engine import resolve_symbols

            symbols = resolve_symbols(cfg, "ml", None)
        auto_ingest = bool(((cfg.get("universe", {}) or {}).get("custom", {}) or {}).get(
            "auto_ingest_synthetic", True
        ))
        if plan.fallback and auto_ingest:
            ensure_synthetic_universe_data(
                wh, cfg, symbols, start_date=args.start, end_date=args.end,
            )

        def _load(plan_, syms):
            return load_backtest_inputs(
                wh, cfg, symbols=syms, start_date=args.start, end_date=args.end,
                strict_symbols=bool(plan_.custom and plan_.requires_all_symbols),
            )

        try:
            bundle = _load(plan, symbols)
        except UniverseDataError as exc:
            if not plan.custom or not synthetic_fallback_enabled(cfg, allow_fb):
                raise
            plan = make_fallback_plan(
                cfg, requested=plan.requested,
                reason=f"custom ETF data loading failed: {exc}",
            )
            symbols = [str(s).upper() for s in (plan.symbols or [])]
            if auto_ingest:
                ensure_synthetic_universe_data(
                    wh, cfg, symbols, start_date=args.start, end_date=args.end,
                )
            bundle = _load(plan, symbols)
        feat = bundle.features
        if args.start or args.end:
            sd = feat["session_date"].astype(str)
            if args.start:
                feat = feat[sd >= str(args.start)]
            if args.end:
                feat = feat[sd <= str(args.end)]
        run = run_ml_walk_forward(
            feat, cfg, overrides, warehouse=wh, persist=not args.no_persist,
        )
        folds = run.folds
        ok = [f for f in folds if not f.get("skipped")]
        out = {
            "mode": cfg.get("mode", args.mode),
            "symbols": symbols,
            "universe": plan.to_dict(),
            "rows": int(len(feat)),
            "timestamps": int(pd_unique_count(feat)),
            "horizon_bars": (run.params.get("ml") or {}).get("horizon_bars"),
            "task": (run.params.get("ml") or {}).get("task"),
            "features": run.feature_names,
            "n_features": len(run.feature_names),
            "n_folds": len(ok),
            "n_models": len(run.models),
            "final_fold_metrics": {k: v for k, v in (ok[-1].items() if ok else []) if k not in (
                "fold", "train_lo", "train_hi", "test_lo", "test_hi", "purge_bars")},
            "importance_top": dict(list(run.importance.items())[:15]),
            "permutation_importance": run.permutation_importance,
            "report_path": run.report_path,
            "metrics_db": run.metrics_db_count,
            "warehouse": str(get_path(cfg, "warehouse")),
        }
        _print(out)
        return 0 if run.models else 1
    finally:
        wh.close()


def pd_unique_count(feat) -> int:
    if feat is None or feat.empty or "ts_utc" not in feat.columns:
        return 0
    return int(feat["ts_utc"].nunique())


def _cmd_ml_list(args: argparse.Namespace) -> int:
    from .config import load_config, get_path
    from .data.store import DuckDBWarehouse

    cfg = load_config(args.mode)
    db_path = get_path(cfg, "warehouse")
    if not db_path.exists():
        _print({"models": [], "warehouse": str(db_path), "exists": False})
        return 0
    sql = DuckDBWarehouse(db_path, get_path(cfg, "migrations_dir"), read_only=True)
    try:
        df = sql.query_df(
            "SELECT model_id, trained_ts, strategy, train_start, train_end, test_start, test_end, "
            "metrics_json, artifact_path FROM ml_models ORDER BY trained_ts DESC, model_id DESC"
            + (f" LIMIT {int(args.limit)}" if args.limit else "")
        )
    finally:
        sql.close()
    models = []
    for r in df.to_dict(orient="records"):
        try:
            m = json.loads(r.get("metrics_json") or "{}")
        except Exception:
            m = {}
        models.append({
            "model_id": r["model_id"], "trained_ts": str(r["trained_ts"]),
            "strategy": r["strategy"], "train_start": str(r["train_start"]),
            "train_end": str(r["train_end"]), "test_start": str(r["test_start"]),
            "test_end": str(r["test_end"]), "metrics": m,
            "artifact_path": r.get("artifact_path"),
        })
    _print({"models": models, "count": len(models)})
    return 0


# --------------------------------------------------------------------------- risk
def _cmd_risk_status(args: argparse.Namespace) -> int:
    from .config import load_config
    from .data.store import DataWarehouse
    from .risk import RiskController

    cfg = load_config(args.mode)
    wh = DataWarehouse.from_config(cfg)
    try:
        ctl = RiskController(cfg, warehouse=wh, mode=args.mode.lower())
        ctl.reload_external()
        _print(ctl.status())
        return 0
    finally:
        wh.close()


def _cmd_risk_ks_status(args: argparse.Namespace) -> int:
    from .config import load_config
    from .data.store import DataWarehouse
    from .risk import KillSwitch

    cfg = load_config(args.mode)
    wh = DataWarehouse.from_config(cfg)
    try:
        ks = KillSwitch(cfg, warehouse=wh, mode=args.mode.lower())
        ks.reload()
        _print(ks.status())
        return 1 if ks.active else 0
    finally:
        wh.close()


def _cmd_risk_ks_trip(args: argparse.Namespace) -> int:
    from .config import load_config
    from .data.store import DataWarehouse
    from .risk import RiskController

    cfg = load_config(args.mode)
    wh = DataWarehouse.from_config(cfg)
    try:
        ctl = RiskController(cfg, warehouse=wh, mode=args.mode.lower())
        tripped = ctl.trip_manual(args.reason, by=args.by)
        _print({"tripped": tripped, **ctl.status()})
        return 0
    finally:
        wh.close()


def _cmd_risk_ks_reset(args: argparse.Namespace) -> int:
    from .config import load_config
    from .data.store import DataWarehouse
    from .risk import RiskController

    cfg = load_config(args.mode)
    wh = DataWarehouse.from_config(cfg)
    try:
        ctl = RiskController(cfg, warehouse=wh, mode=args.mode.lower())
        status = ctl.manual_reset(equity=args.equity, by=args.by)
        _print(status)
        return 0
    finally:
        wh.close()


# -------------------------------------------------------------------------- paper
def _cmd_paper_run(args: argparse.Namespace) -> int:
    from .config import load_config
    from .data.store import DataWarehouse
    from .paper import PaperTradingEngine

    cfg = load_config("paper")
    wh = DataWarehouse.from_config(cfg)
    try:
        params = json.loads(args.params) if args.params else {}
        symbols = args.symbols if args.symbols else None
        eng = PaperTradingEngine(
            cfg, wh, strategy=args.strategy, strategy_params=params, symbols=symbols,
            start_date=args.start, end_date=args.end, write_results=not args.no_write,
            warmup_bars=args.warmup,
            allow_synthetic_fallback=False if getattr(args, "no_fallback", False) else None,
        )
        out = eng.run()
        m = out.get("metrics") or {}
        _print({
            "run_id": out["run_id"], "mode": out["mode"], "strategy": out["strategy"],
            "symbols": out["symbols"], "universe": out.get("universe"), "sessions": out["sessions"],
            "headline": {k: m.get(k) for k in (
                "trades", "fills", "orders", "net_pnl", "total_return", "max_drawdown",
                "risk_rejections", "data_source",
            )},
            "paper_days": out["paper_days"],
            "gate": out.get("gate"),
        })
        return 0
    except Exception as exc:
        _print({"error": f"{type(exc).__name__}: {exc}"})
        return 1
    finally:
        wh.close()


def _cmd_paper_intraday(args: argparse.Namespace) -> int:
    from .config import load_config
    from .data.store import DataWarehouse
    from .paper import IntradayPaperRunner

    cfg = load_config("paper")
    wh = DataWarehouse.from_config(cfg)
    try:
        params = json.loads(args.params) if args.params else {}
        runner = IntradayPaperRunner(
            cfg, wh, strategy=args.strategy, strategy_params=params,
            symbols=(args.symbols if args.symbols else None),
            session_date=args.date,
            poll_interval_sec=args.interval,
            fetch_data=not args.no_fetch,
            once=bool(args.once),
            write_results=not args.no_write,
            warmup_bars=args.warmup,
            allow_synthetic_fallback=False if args.no_fallback else None,
        )
        out = runner.run()
        _print(out)
        return 0 if out.get("status") in ("completed", "closed", "premarket") else 1
    except Exception as exc:
        _print({"error": f"{type(exc).__name__}: {exc}"})
        return 1
    finally:
        wh.close()


def _cmd_paper_gate(args: argparse.Namespace) -> int:
    from .config import load_config
    from .data.store import DataWarehouse
    from .paper import evaluate_paper_gate

    cfg = load_config("paper")
    wh = DataWarehouse.from_config(cfg)
    try:
        report = evaluate_paper_gate(wh, cfg, write=not args.no_write)
        _print(report)
        return 0 if report.get("passed") else 1
    finally:
        wh.close()


# --------------------------------------------------------------------------- live
def _cmd_live_readiness(args: argparse.Namespace) -> int:
    from .config import load_config
    from .execution import live_readiness

    cfg = load_config("live")
    out = live_readiness(cfg, write_report=not args.no_write)
    _print(out)
    return 0 if out.get("ready") else 1


def _cmd_live_run(args: argparse.Namespace) -> int:
    from .config import load_config
    from .data.store import DataWarehouse
    from .execution import LiveExecutionGateway, live_readiness

    cfg = load_config("live")
    readiness = live_readiness(cfg, write_report=True)
    if not readiness.get("ready"):
        _print({"error": "LIVE trading is blocked; no broker connection or orders were made",
                "blockers": readiness.get("blockers"), "gate": readiness.get("gate")})
        return 1
    wh = DataWarehouse.from_config(cfg)
    try:
        gw = LiveExecutionGateway(cfg, mode="LIVE", warehouse=wh)
        gw.connect()
        status = gw.status()
        gw.disconnect()
        _print({
            "connected": True, "orders_placed": 0, "status": status,
            "note": "live readiness verified and broker connected; no orders were placed by this command",
        })
        return 0
    except Exception as exc:
        _print({"error": f"{type(exc).__name__}: {exc}"})
        return 1
    finally:
        wh.close()


# --------------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="etf_system", description="ETF intraday trading system CLI")
    parser.add_argument("--mode", default="backtest", choices=["backtest", "paper", "live"],
                        help="configuration mode to load (default: backtest)")
    sub = parser.add_subparsers(dest="group", required=True)

    data = sub.add_parser("data", help="data pipeline commands")
    dsub = data.add_subparsers(dest="command", required=True)

    p = dsub.add_parser("ingest-synthetic", help="generate and ingest synthetic development data (labelled source='synthetic')")
    p.add_argument("--days", type=int, default=None, help="number of trading days (default from config)")
    p.add_argument("--end-date", default=None, help="last session date YYYY-MM-DD")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--symbols", "--etfs", dest="symbols", default=None, help="comma-separated symbols or user ETF list (1-10; default: configured universe)")
    p.add_argument("--no-fallback", action="store_true", help="fail instead of falling back to the synthetic universe")
    p.set_defaults(func=_cmd_data_ingest_synthetic)

    p = dsub.add_parser("ingest-csv", help="ingest raw 1m bars from a CSV file")
    p.add_argument("bars_csv")
    p.add_argument("--quotes-csv", default=None)
    p.add_argument("--actions-csv", default=None)
    p.add_argument("--source", default="csv")
    p.add_argument("--interval", default="1m")
    p.set_defaults(func=_cmd_data_ingest_csv)

    p = dsub.add_parser("ingest-alpaca", help="ingest bars/quotes from Alpaca (requires APCA_API_KEY_ID / APCA_API_SECRET_KEY)")
    p.add_argument("--symbols", "--etfs", dest="symbols", default=None, help="comma-separated symbols or user ETF list (default: custom universe or configured defaults)")
    p.add_argument("--start", required=True, help="ISO UTC start, e.g. 2025-06-01T13:30:00")
    p.add_argument("--end", required=True, help="ISO UTC end (exclusive)")
    p.add_argument("--feed", default=None, choices=[None, "iex", "sip", "delayed_sip", "otc", "boats", "overnight"])
    p.add_argument("--no-quotes", action="store_true")
    p.add_argument("--actions-csv", default=None)
    p.add_argument("--no-fallback", action="store_true", help="fail instead of falling back to the synthetic universe")
    p.set_defaults(func=_cmd_data_ingest_alpaca)

    p = dsub.add_parser("ingest-databento", help="ingest bars from Databento (requires DATABENTO_API_KEY and databento package)")
    p.add_argument("--symbols", "--etfs", dest="symbols", default=None, help="comma-separated symbols or user ETF list (default: custom universe or configured defaults)")
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    p.add_argument("--schema", default="ohlcv-1m")
    p.add_argument("--no-fallback", action="store_true", help="fail instead of falling back to the synthetic universe")
    p.set_defaults(func=_cmd_data_ingest_databento)

    p = dsub.add_parser("status", help="show warehouse row counts and data provenance")
    p.set_defaults(func=_cmd_data_status)

    # ---- features -----------------------------------------------------------
    feats = sub.add_parser("features", help="feature engineering commands")
    fsub = feats.add_subparsers(dest="command", required=True)
    p = fsub.add_parser("build", help="compute core features from the warehouse and persist them (long format)")
    p.add_argument("--symbols", "--etfs", dest="symbols", default=None, help="comma-separated symbols (default: custom universe if set, else all in bars)")
    p.add_argument("--no-store", action="store_true", help="compute and print stats without persisting")
    p.set_defaults(func=_cmd_features_build)

    # ---- backtest -----------------------------------------------------------
    bt = sub.add_parser("backtest", help="backtest commands")
    bsub = bt.add_subparsers(dest="command", required=True)
    p = bsub.add_parser("run", help="run a backtest for one strategy")
    p.add_argument("--strategy", default="legacy", help="strategy name (legacy, buy_and_hold, sma_cross, ...)")
    p.add_argument("--symbols", "--etfs", dest="symbols", default=None, help="comma-separated symbols or user ETF list (1-10; default: strategy universe)")
    p.add_argument("--no-fallback", action="store_true", help="fail if the ETF list is invalid or lacks data instead of using the synthetic fallback")
    p.add_argument("--start", default=None, help="first session date YYYY-MM-DD")
    p.add_argument("--end", default=None, help="last session date YYYY-MM-DD")
    p.add_argument("--cash", type=float, default=None, help="override starting cash")
    p.add_argument("--no-flatten", action="store_true", help="do not flatten before the close (research override)")
    p.add_argument("--no-costs", action="store_true", help="zero commissions and slippage (sanity checks only)")
    p.add_argument("--no-write", action="store_true", help="do not persist results or reports")
    p.add_argument("--params", default=None, help="JSON object of strategy parameter overrides")
    p.set_defaults(func=_cmd_backtest_run)

    p = bsub.add_parser("list", help="list stored backtest runs")
    p.add_argument("--limit", type=int, default=20)
    p.set_defaults(func=_cmd_backtest_list)

    # ---- ml ------------------------------------------------------------------
    ml = sub.add_parser("ml", help="machine-learning walk-forward commands")
    msub = ml.add_subparsers(dest="command", required=True)
    p = msub.add_parser("train", help="run purged/embargoed walk-forward training and print OOS metrics")
    p.add_argument("--symbols", "--etfs", dest="symbols", default=None, help="comma-separated symbols or user ETF list (1-10; default: strategy universe)")
    p.add_argument("--no-fallback", action="store_true", help="fail instead of falling back to the synthetic universe")
    p.add_argument("--start", default=None, help="first session date YYYY-MM-DD (after warm-up lookback)")
    p.add_argument("--end", default=None, help="last session date YYYY-MM-DD")
    p.add_argument("--params", default=None, help="JSON object of ML overrides (e.g. {\"min_train_bars\": 2000})")
    p.add_argument("--no-persist", action="store_true", help="do not write model artifacts or ml_models rows")
    p.set_defaults(func=_cmd_ml_train)

    p = msub.add_parser("list", help="list stored walk-forward model records")
    p.add_argument("--limit", type=int, default=30)
    p.set_defaults(func=_cmd_ml_list)

    # ---- risk ----------------------------------------------------------------
    rk = sub.add_parser("risk", help="risk controls: status and kill switch")
    rsub = rk.add_subparsers(dest="risk_command", required=True)
    p = rsub.add_parser("status", help="print risk controller / kill switch status")
    p.set_defaults(func=_cmd_risk_status)

    ks = rsub.add_parser("killswitch", help="manual kill switch operations")
    kssub = ks.add_subparsers(dest="ks_command", required=True)
    p = kssub.add_parser("status", help="show kill switch state (exit 1 when active)")
    p.set_defaults(func=_cmd_risk_ks_status)
    p = kssub.add_parser("trip", help="manually trip the latched kill switch")
    p.add_argument("--reason", default="manual kill switch")
    p.add_argument("--by", default="operator")
    p.set_defaults(func=_cmd_risk_ks_trip)
    p = kssub.add_parser("reset", help="manually re-enable after a kill switch / loss halt")
    p.add_argument("--by", default="operator")
    p.add_argument("--equity", type=float, default=None, help="current equity to re-anchor loss limits")
    p.set_defaults(func=_cmd_risk_ks_reset)

    # ---- paper ---------------------------------------------------------------
    pp = sub.add_parser("paper", help="paper trading sessions and LIVE gate report")
    psub = pp.add_subparsers(dest="paper_command", required=True)
    p = psub.add_parser("run", help="run paper session(s) on the configured data range")
    p.add_argument("--strategy", default="legacy")
    p.add_argument("--symbols", "--etfs", dest="symbols", default=None, help="comma-separated symbols or user ETF list (1-10; default: paper.symbols)")
    p.add_argument("--no-fallback", action="store_true", help="fail if the ETF list is invalid or lacks data instead of using the synthetic fallback")
    p.add_argument("--start", default=None)
    p.add_argument("--end", default=None)
    p.add_argument("--params", default=None)
    p.add_argument("--warmup", type=int, default=None)
    p.add_argument("--no-write", action="store_true", help="do not persist orders/fills/reports")
    p.set_defaults(func=_cmd_paper_run)
    p = psub.add_parser("intraday", help="run one PAPER session throughout the regular trading day, polling live data for the ETF list")
    p.add_argument("--strategy", default="legacy")
    p.add_argument("--symbols", "--etfs", dest="symbols", default=None, help="comma-separated symbols or user ETF list (1-10; default: paper.symbols)")
    p.add_argument("--date", default=None, help="session date YYYY-MM-DD (default: current NYSE session)")
    p.add_argument("--interval", type=float, default=None, help="poll interval seconds (default: paper.intraday.poll_interval_sec)")
    p.add_argument("--once", action="store_true", help="evaluate once immediately instead of polling until the close")
    p.add_argument("--no-fetch", action="store_true", help="do not poll a live vendor; evaluate stored warehouse bars")
    p.add_argument("--no-fallback", action="store_true", help="fail if the ETF list is invalid or lacks data instead of using the synthetic fallback")
    p.add_argument("--params", default=None)
    p.add_argument("--warmup", type=int, default=None)
    p.add_argument("--no-write", action="store_true", help="do not persist orders/fills/reports")
    p.set_defaults(func=_cmd_paper_intraday)
    p = psub.add_parser("gate", help="evaluate the paper-trading gate and write reports/paper_gate.json")
    p.add_argument("--no-write", action="store_true")
    p.set_defaults(func=_cmd_paper_gate)

    # ---- live ----------------------------------------------------------------
    lv = sub.add_parser("live", help="LIVE readiness and guarded connection")
    lsub = lv.add_subparsers(dest="live_command", required=True)
    p = lsub.add_parser("readiness", help="show LIVE blockers (exit 1 while blocked)")
    p.add_argument("--no-write", action="store_true")
    p.set_defaults(func=_cmd_live_readiness)
    p = lsub.add_parser("run", help="verify LIVE readiness, connect and print status (places no orders)")
    p.set_defaults(func=_cmd_live_run)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
