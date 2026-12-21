"""Data ingestion: canonical bar/quote/action pipeline plus vendor adapters.

Sources
-------
* ``synthetic`` -- deterministic development data (NOT market data).
* ``csv``       -- local CSV files of 1-minute bars.
* ``alpaca``    -- Alpaca Markets REST data API (bars, quotes, trades, actions).
* ``databento`` -- Databento Historical client (ohlcv-1m/1s, mbp-1, trades).

Every path produces the same canonical schema, writes raw bars
(``is_adjusted=False``) plus split/dividend-adjusted bars
(``is_adjusted=True``), stores corporate actions, runs data-quality checks and
persists results to both SQL and Parquet.
"""

from __future__ import annotations

import io
import json
import logging
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from ..config import PROJECT_ROOT, get_secret
from ..events import EventCalendar
from ..timeutils import ET, UTC, ExchangeCalendar
from .corporate_actions import (
    DIVIDEND,
    SPLIT,
    CorporateAction,
    actions_to_frame,
    adjust_bars,
    frame_to_actions,
)
from .quality import DataQualityChecker, QualityReport
from .store import DataWarehouse, new_id
from .universe import build_universe_from_data, instruments_frame

BAR_COLUMNS = [
    "symbol", "interval", "ts_utc", "ts_et", "session_date", "open", "high", "low", "close",
    "volume", "vwap", "trades", "is_adjusted", "adj_factor", "source", "ingested_at",
]
QUOTE_COLUMNS = ["symbol", "ts_utc", "bid", "ask", "bid_size", "ask_size", "last", "exchange", "source"]


class MissingCredentialsError(RuntimeError):
    """Raised when a vendor adapter is constructed without API credentials."""


class DataSourceError(RuntimeError):
    """Raised when a vendor/data source returns an error or unexpected payload."""


# --------------------------------------------------------------------------- reference data
def load_fundamentals_seed(cfg: Mapping[str, Any]) -> pd.DataFrame:
    """Load daily ETF fundamentals from ``configs/fundamentals.yaml``."""
    from ..config import CONFIG_DIR
    import yaml

    path = cfg.get("fundamentals_file")
    if not path:
        candidate = Path(cfg.get("_meta", {}).get("config_dir", CONFIG_DIR)) / "fundamentals.yaml"
        path = candidate if candidate.exists() else CONFIG_DIR / "fundamentals.yaml"
    else:
        path = Path(path)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
    if not Path(path).exists():
        return pd.DataFrame(columns=["symbol", "as_of_date", "forward_pe", "pb", "beta", "dividend_yield", "profit_margin", "source"])
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    fund = data.get("fundamentals", {})
    as_of = pd.Timestamp(fund.get("as_of", "2025-01-01")).date()
    rows = []
    for sym, f in (fund.get("data") or {}).items():
        rows.append(
            {
                "symbol": sym.upper(),
                "as_of_date": as_of,
                "forward_pe": f.get("forward_pe"),
                "pb": f.get("pb"),
                "beta": f.get("beta"),
                "dividend_yield": f.get("dividend_yield"),
                "profit_margin": f.get("profit_margin"),
                "source": fund.get("source", "seed"),
            }
        )
    return pd.DataFrame(rows)


def write_reference_data(warehouse: DataWarehouse, cfg: Mapping[str, Any], *, write_events: bool = True) -> dict[str, int]:
    """Write instruments, fundamentals and the event calendar into SQL/Parquet."""
    counts: dict[str, int] = {}
    now = datetime.now(tz=UTC)
    inst = instruments_frame(cfg)
    if not inst.empty:
        inst["updated_at"] = now
        counts["instruments"] = warehouse.sql.upsert_df("instruments", inst)
    fund = load_fundamentals_seed(cfg)
    if not fund.empty:
        counts["fundamentals"] = warehouse.write("fundamentals", fund, parquet=True, dataset="fundamentals", date_col="as_of_date")
    if write_events:
        ev_cfg = cfg.get("events", {})
        ev_file = ev_cfg.get("file", "configs/events.yaml") if isinstance(ev_cfg, Mapping) else "configs/events.yaml"
        ev = EventCalendar.from_yaml(ev_file)
        if ev.events:
            counts["events"] = warehouse.sql.upsert_df("event_calendar", ev.to_frame())
    return counts


# --------------------------------------------------------------------------- canonical pipeline
def canonicalize_bars(df: pd.DataFrame, interval: str = "1m", source: str = "unknown") -> pd.DataFrame:
    """Normalise raw bar input to the canonical raw-bar schema."""
    if df is None or df.empty:
        return pd.DataFrame(columns=BAR_COLUMNS)
    b = df.copy()
    rename = {"timestamp": "ts_utc", "t": "ts_utc", "datetime": "ts_utc", "date": "ts_utc",
              "o": "open", "h": "high", "l": "low", "c": "close", "v": "volume", "n": "trades", "vw": "vwap"}
    b = b.rename(columns={k: v for k, v in rename.items() if k in b.columns and v not in b.columns})
    b["symbol"] = b["symbol"].astype(str).str.upper()
    ts = pd.to_datetime(b["ts_utc"], utc=True)
    b["ts_utc"] = ts
    b["ts_et"] = ts.dt.tz_convert(ET)
    b["session_date"] = b["ts_et"].dt.date
    b["interval"] = interval
    for col in ("open", "high", "low", "close", "volume"):
        b[col] = pd.to_numeric(b[col], errors="coerce")
    if "vwap" not in b.columns:
        b["vwap"] = (b["high"] + b["low"] + b["close"]) / 3.0
    if "trades" not in b.columns:
        b["trades"] = np.nan
    b["is_adjusted"] = False
    b["adj_factor"] = 1.0
    b["source"] = source
    b["ingested_at"] = datetime.now(tz=UTC)
    return b[BAR_COLUMNS].sort_values(["ts_utc", "symbol"]).reset_index(drop=True)


def ingest_bars_frame(
    warehouse: DataWarehouse,
    cfg: Mapping[str, Any],
    raw_bars: pd.DataFrame,
    *,
    source: str,
    quotes: pd.DataFrame | None = None,
    actions: Iterable[CorporateAction] | None = None,
    run_quality: bool = True,
    parquet: bool = True,
) -> dict[str, Any]:
    """Canonical ingestion: raw bars -> adjusted bars -> warehouse -> quality."""
    cal = ExchangeCalendar()
    raw = canonicalize_bars(raw_bars, interval=cfg.get("data", {}).get("bar_interval", "1m"), source=source)
    summary: dict[str, Any] = {"raw_bars": len(raw), "symbols": sorted(raw["symbol"].unique().tolist())}
    if raw.empty:
        return summary
    symbols = summary["symbols"]

    # Corporate actions: explicit list, else existing rows in the warehouse.
    if actions is None:
        existing = warehouse.sql.query_df(
            "SELECT * FROM corporate_actions WHERE symbol IN (" + ",".join(["?"] * len(symbols)) + ")", symbols
        )
        actions = frame_to_actions(existing)
    else:
        actions = list(actions)
    if actions:
        act_df = actions_to_frame(actions)
        act_df = act_df[act_df["symbol"].isin(symbols)]
        if not act_df.empty:
            warehouse.write("corporate_actions", act_df, parquet=parquet, dataset="corporate_actions", date_col="ex_date")
            summary["corporate_actions"] = len(act_df)

    adjusted = adjust_bars(raw, actions)
    bars = pd.concat([raw, adjusted], ignore_index=True)
    # De-duplicate on primary key (re-ingestion is idempotent).
    bars = bars.drop_duplicates(subset=["symbol", "interval", "ts_utc", "is_adjusted"], keep="last")
    warehouse.write("bars", bars, parquet=parquet, dataset="bars", date_col="session_date")
    summary["bars"] = len(bars)

    if quotes is not None and not quotes.empty:
        q = quotes.copy()
        q["symbol"] = q["symbol"].astype(str).str.upper()
        q["ts_utc"] = pd.to_datetime(q["ts_utc"], utc=True)
        for c in ("bid", "ask", "bid_size", "ask_size", "last"):
            if c not in q.columns:
                q[c] = np.nan
            q[c] = pd.to_numeric(q[c], errors="coerce")
        q["exchange"] = q.get("exchange", "UNKNOWN")
        q["source"] = q.get("source", source)
        q["session_date"] = q["ts_utc"].dt.tz_convert(ET).dt.date
        q = q[QUOTE_COLUMNS + ["session_date"]]
        warehouse.write("quotes", q, parquet=parquet, dataset="quotes", date_col="session_date")
        summary["quotes"] = len(q)

    if run_quality:
        checker = DataQualityChecker.from_config(cfg)
        adjusted_only = bars[bars["is_adjusted"]]
        report = checker.check_bars(adjusted_only, cal, symbols=symbols)
        if quotes is not None and not quotes.empty:
            qrep = checker.check_quotes(q)
            report.issues.extend(qrep.issues)
            report.checked += qrep.checked
        summary["quality"] = report.summary()
        summary["quality_passed"] = report.passed
        report.save(warehouse, source=source, parquet=parquet)
    return summary


def ingest_synthetic(
    warehouse: DataWarehouse,
    cfg: Mapping[str, Any],
    *,
    symbols: Sequence[str] | None = None,
    n_days: int | None = None,
    end_date: str | date | None = None,
    seed: int | None = None,
    write_reference: bool = True,
) -> dict[str, Any]:
    """Generate and ingest deterministic synthetic data (development only)."""
    from .synthetic import generate_synthetic_data

    scfg = cfg.get("data", {}).get("synthetic", {})
    symbols = list(symbols or cfg.get("universe", {}).get("defaults", ["SPY", "QQQ", "IWM", "DIA", "XLK", "XLF", "XLE", "XLV"]))
    data = generate_synthetic_data(
        symbols,
        n_days=int(n_days or scfg.get("n_days", 120)),
        end_date=end_date or scfg.get("end_date", "2025-06-30"),
        seed=int(seed if seed is not None else scfg.get("seed", 7)),
        calendar=ExchangeCalendar(),
        bar_minutes=int(cfg.get("data", {}).get("bar_minutes", 1)),
    )
    if write_reference:
        write_reference_data(warehouse, cfg)
    actions = frame_to_actions(data["corporate_actions"])
    summary = ingest_bars_frame(
        warehouse, cfg, data["bars"][~data["bars"]["is_adjusted"]], source="synthetic",
        quotes=data["quotes"], actions=actions,
    )
    parquet_bars = warehouse.parquet.read("bars")
    quotes_pq = warehouse.parquet.read("quotes")
    sel = build_universe_from_data(cfg, parquet_bars, quotes_pq)
    summary["universe_selected"] = sel.selected
    summary["universe_rejected"] = sel.rejected
    return summary


def ensure_synthetic_universe_data(
    warehouse: DataWarehouse,
    cfg: Mapping[str, Any],
    symbols: Sequence[str],
    *,
    start_date: str | date | None = None,
    end_date: str | date | None = None,
    lookback_days: int = 60,
) -> dict[str, Any]:
    """Ensure the warehouse has adjusted bars for ``symbols`` in the needed window.

    Missing fallback symbols are populated with deterministic synthetic data
    (``source='synthetic'``) so a troubleshooting fallback can run offline. The
    synthetic source tag is preserved so these bars never count toward the LIVE
    paper gate. Returns a summary with ``ingested`` (bool) and ``missing``.
    """
    syms = [str(s).upper() for s in symbols if str(s).strip()]
    if not syms:
        return {"ingested": False, "symbols": [], "missing": []}
    scfg = (cfg.get("data", {}) or {}).get("synthetic", {}) or {}
    end_default = scfg.get("end_date", "2025-06-30")
    end_d = pd.Timestamp(end_date).date() if end_date is not None else pd.Timestamp(end_default).date()
    start_d = pd.Timestamp(start_date).date() if start_date is not None else None

    sql = getattr(warehouse, "sql", warehouse)
    present: set[str] = set()
    try:
        where = ["is_adjusted = TRUE"]
        if start_d is not None:
            where.append(f"session_date >= DATE '{start_d.isoformat()}'")
        where.append(f"session_date <= DATE '{end_d.isoformat()}'")
        df = sql.query_df(
            "SELECT DISTINCT symbol FROM bars WHERE " + " AND ".join(where)
        )
        if df is not None and not df.empty:
            present = set(df["symbol"].astype(str).str.upper())
    except Exception:
        present = set()
    missing = [s for s in syms if s not in present]
    if not missing:
        return {"ingested": False, "symbols": syms, "missing": []}

    cal = ExchangeCalendar()
    if start_d is not None:
        lb_start = start_d - timedelta(days=int(lookback_days))
        n_days = max(2, len(cal.trading_days(lb_start, end_d)) + 1)
    else:
        n_days = int(scfg.get("n_days", 120))
    seed = int(scfg.get("seed", 7))
    summary = ingest_synthetic(
        warehouse, cfg, symbols=missing, n_days=n_days, end_date=end_d, seed=seed,
    )
    logging.getLogger("etf_system.universe").warning(
        "auto-ingested synthetic fallback data for %s (%s sessions ending %s; "
        "source='synthetic'; never counts toward the paper gate)",
        missing, n_days, end_d,
    )
    return {"ingested": True, "symbols": syms, "missing": missing, "synthetic": summary}


def ingest_csv(
    warehouse: DataWarehouse,
    cfg: Mapping[str, Any],
    path: Path | str,
    *,
    source: str = "csv",
    interval: str = "1m",
    actions_csv: Path | str | None = None,
    quotes_csv: Path | str | None = None,
) -> dict[str, Any]:
    """Ingest a CSV of bars (optionally actions/quotes CSVs) through the canonical pipeline."""
    df = pd.read_csv(path)
    raw = canonicalize_bars(df, interval=interval, source=source)
    actions: list[CorporateAction] | None = None
    if actions_csv:
        a = pd.read_csv(actions_csv)
        actions = frame_to_actions(a)
    quotes = pd.read_csv(quotes_csv) if quotes_csv else None
    return ingest_bars_frame(warehouse, cfg, raw, source=source, quotes=quotes, actions=actions)


# --------------------------------------------------------------------------- broker/vendor: Alpaca
class AlpacaDataSource:
    """Alpaca Markets historical data adapter (REST v2, injectable session)."""

    def __init__(
        self,
        key_id: str | None = None,
        secret_key: str | None = None,
        base_url: str = "https://data.alpaca.markets",
        session: Any | None = None,
        timeout: float = 30.0,
    ):
        self.key_id = key_id or get_secret("APCA_API_KEY_ID")
        self.secret_key = secret_key or get_secret("APCA_API_SECRET_KEY")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        if session is None:
            if not (self.key_id and self.secret_key):
                raise MissingCredentialsError(
                    "Alpaca data credentials missing: set APCA_API_KEY_ID and APCA_API_SECRET_KEY"
                )
            import requests

            session = requests.Session()
        self.session = session

    def _headers(self) -> dict[str, str]:
        return {"APCA-API-KEY-ID": self.key_id or "", "APCA-API-SECRET-KEY": self.secret_key or ""}

    def _get(self, path: str, params: Mapping[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        resp = self.session.get(url, params=dict(params), headers=self._headers(), timeout=self.timeout)
        status = getattr(resp, "status_code", 200)
        if status >= 400:
            raise DataSourceError(f"Alpaca GET {path} failed with HTTP {status}: {getattr(resp, 'text', '')[:300]}")
        try:
            return resp.json()
        except Exception as exc:  # pragma: no cover
            raise DataSourceError(f"Alpaca GET {path} returned invalid JSON") from exc

    @staticmethod
    def _page_params(start: datetime | str, end: datetime | str) -> dict[str, str]:
        def iso(v):
            if isinstance(v, str):
                return v
            v = v.astimezone(UTC) if v.tzinfo else v.replace(tzinfo=UTC)
            return v.strftime("%Y-%m-%dT%H:%M:%SZ")
        return {"start": iso(start), "end": iso(end)}

    def fetch_bars(
        self,
        symbols: Sequence[str],
        start: datetime | str,
        end: datetime | str,
        *,
        timeframe: str = "1Min",
        adjustment: str = "raw",
        feed: str = "iex",
        limit: int = 10000,
        max_pages: int = 1000,
    ) -> pd.DataFrame:
        """Fetch historical bars, following ``next_page_token`` pagination."""
        params: dict[str, Any] = {"symbols": ",".join(symbols), **self._page_params(start, end),
                                  "timeframe": timeframe, "adjustment": adjustment, "feed": feed, "limit": limit}
        rows: list[dict[str, Any]] = []
        for _ in range(max_pages):
            payload = self._get("/v2/stocks/bars", params)
            bars = payload.get("bars") or {}
            if isinstance(bars, list):  # some endpoints return a flat list
                bars = {b.get("S", "UNKNOWN"): [b] for b in bars}
            for sym, items in bars.items():
                for it in items or []:
                    rows.append(
                        {
                            "symbol": sym, "ts_utc": it.get("t"), "open": it.get("o"), "high": it.get("h"),
                            "low": it.get("l"), "close": it.get("c"), "volume": it.get("v"),
                            "trades": it.get("n"), "vwap": it.get("vw"),
                        }
                    )
            token = payload.get("next_page_token")
            if not token:
                break
            params = {**params, "page_token": token}
        return canonicalize_bars(pd.DataFrame(rows), interval={"1Min": "1m", "1Sec": "1s", "5Min": "5m"}.get(timeframe, timeframe),
                                 source=f"alpaca:{adjustment}:{feed}")

    def fetch_quotes(self, symbols: Sequence[str], start: datetime | str, end: datetime | str, *, feed: str = "iex",
                     max_pages: int = 1000) -> pd.DataFrame:
        params: dict[str, Any] = {"symbols": ",".join(symbols), **self._page_params(start, end), "feed": feed}
        rows: list[dict[str, Any]] = []
        for _ in range(max_pages):
            payload = self._get("/v2/stocks/quotes", params)
            quotes = payload.get("quotes") or {}
            for sym, items in quotes.items():
                for it in items or []:
                    rows.append(
                        {
                            "symbol": sym, "ts_utc": it.get("t"), "bid": it.get("bp"), "ask": it.get("ap"),
                            "bid_size": it.get("bs"), "ask_size": it.get("as"), "last": np.nan,
                            "exchange": it.get("bx") or it.get("ax"), "source": f"alpaca:{feed}",
                        }
                    )
            token = payload.get("next_page_token")
            if not token:
                break
            params = {**params, "page_token": token}
        return pd.DataFrame(rows, columns=QUOTE_COLUMNS)

    def fetch_trades(self, symbols: Sequence[str], start: datetime | str, end: datetime | str, *, feed: str = "iex",
                     max_pages: int = 1000) -> pd.DataFrame:
        params: dict[str, Any] = {"symbols": ",".join(symbols), **self._page_params(start, end), "feed": feed}
        rows: list[dict[str, Any]] = []
        for _ in range(max_pages):
            payload = self._get("/v2/stocks/trades", params)
            trades = payload.get("trades") or {}
            for sym, items in trades.items():
                for it in items or []:
                    rows.append(
                        {"symbol": sym, "ts_utc": it.get("t"), "price": it.get("p"), "size": it.get("s"),
                         "exchange": it.get("x"), "conditions": json.dumps(it.get("c")), "source": f"alpaca:{feed}"}
                    )
            token = payload.get("next_page_token")
            if not token:
                break
            params = {**params, "page_token": token}
        return pd.DataFrame(rows, columns=["symbol", "ts_utc", "price", "size", "exchange", "conditions", "source"])

    def fetch_corporate_actions(self, symbols: Sequence[str], start: date | str, end: date | str) -> list[CorporateAction]:
        """Fetch corporate-action announcements and map to canonical actions.

        Alpaca's corporate-actions endpoint availability depends on the data
        plan; a :class:`DataSourceError` is raised when unavailable so the
        caller can fall back to a maintained CSV (``--actions-csv``).
        """
        params = {"symbols": ",".join(symbols), "since": str(start), "until": str(end)}
        payload = self._get("/v2/corporate_actions/announcements", params)
        raw_items = payload.get("announcements") or payload.get("corporate_actions") or payload.get("data") or []
        out: list[CorporateAction] = []

        def _classify(kind: str, details: Mapping[str, Any], ex_date: date) -> None:
            k = str(kind).lower()
            if k in ("dividend", "cash_dividend") and details.get("cash") is not None:
                out.append(CorporateAction(sym, ex_date, DIVIDEND, float(details["cash"]),
                                           dividend_type=details.get("dividend_type") or details.get("ca_sub_type"),
                                           source="alpaca"))
            elif k in ("split", "stock_split") and details.get("new_rate") and details.get("old_rate"):
                ratio = float(details["new_rate"]) / float(details["old_rate"])
                out.append(CorporateAction(sym, ex_date, SPLIT, ratio, source="alpaca"))

        for item in raw_items:
            if not isinstance(item, Mapping):
                continue
            sym = str(item.get("symbol") or item.get("target_symbol") or item.get("initiating_symbol") or "").upper()
            ex = item.get("ex_date") or item.get("exdate")
            if not sym or not ex:
                continue
            ex_date = date.fromisoformat(str(ex)[:10])
            nested = item.get("corporate_actions")
            if isinstance(nested, Mapping):
                nested = [nested]
            acts = [a for a in (nested or []) if isinstance(a, Mapping)]
            handled = False
            for act in acts:
                # Shape A: {"dividend": {...}} / {"split": {...}} keyed entries.
                for kind, details in act.items():
                    if isinstance(details, Mapping):
                        _classify(kind, details, ex_date)
                        handled = True
                # Shape B: flat announcement entries with ca_type + cash/rates.
                if not handled and (act.get("ca_type") or act.get("type")):
                    _classify(act.get("ca_type") or act.get("type"), act, ex_date)
                    handled = True
            if not handled:
                # Shape C: top-level flat announcement (Alpaca announcements API).
                if item.get("ca_type") or item.get("type"):
                    _classify(item.get("ca_type") or item.get("type"), item, ex_date)
        return out


class DatabentoDataSource:
    """Databento Historical adapter. Requires ``databento`` and ``DATABENTO_API_KEY``."""

    PRICE_COLS = ("open", "high", "low", "close", "vwap", "bid", "ask", "price", "bid_px_00", "ask_px_00")

    def __init__(self, api_key: str | None = None, dataset: str = "EQUS.MINI"):
        key = api_key or get_secret("DATABENTO_API_KEY")
        if not key:
            raise MissingCredentialsError("Databento credentials missing: set DATABENTO_API_KEY")
        try:
            import databento as db  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise MissingCredentialsError("The 'databento' package is not installed (pip install databento)") from exc
        self.client = db.Historical(key)
        self.dataset = dataset

    @classmethod
    def map_bars(cls, df: pd.DataFrame, source: str = "databento") -> pd.DataFrame:
        """Map a Databento ``ohlcv-1m``/``ohlcv-1s`` frame to canonical raw bars."""
        if df is None or df.empty:
            return pd.DataFrame(columns=BAR_COLUMNS)
        d = df.copy()
        ts_col = "ts_event" if "ts_event" in d.columns else ("ts_recv" if "ts_recv" in d.columns else d.index.name)
        ts = pd.to_datetime(d[ts_col], utc=True)
        # Databento fixed-point 1e-9 prices when integer-typed.
        for c in ("open", "high", "low", "close", "vwap"):
            if c in d.columns:
                v = pd.to_numeric(d[c], errors="coerce").astype(float)
                if v.abs().max(skipna=True) > 1e6:
                    v = v * 1e-9
                d[c] = v
        out = pd.DataFrame(
            {
                "symbol": d["symbol"].astype(str).str.replace("=X", "", regex=False) if "symbol" in d.columns else "UNKNOWN",
                "ts_utc": ts,
                "open": d.get("open"),
                "high": d.get("high"),
                "low": d.get("low"),
                "close": d.get("close"),
                "volume": pd.to_numeric(d.get("volume"), errors="coerce") if "volume" in d.columns else 0.0,
                "vwap": d.get("vwap"),
            }
        )
        return canonicalize_bars(out, interval="1m", source=source)

    @classmethod
    def map_quotes(cls, df: pd.DataFrame, source: str = "databento") -> pd.DataFrame:
        """Map Databento ``mbp-1`` (top of book) records to canonical quotes."""
        if df is None or df.empty:
            return pd.DataFrame(columns=QUOTE_COLUMNS)
        d = df.copy()
        ts_col = "ts_event" if "ts_event" in d.columns else "ts_recv"
        ts = pd.to_datetime(d[ts_col], utc=True)
        bid = pd.to_numeric(d.get("bid_px_00"), errors="coerce").astype(float)
        ask = pd.to_numeric(d.get("ask_px_00"), errors="coerce").astype(float)
        scale = 1e-9 if max(bid.abs().max(skipna=True), ask.abs().max(skipna=True)) > 1e6 else 1.0
        return pd.DataFrame(
            {
                "symbol": d["symbol"].astype(str) if "symbol" in d.columns else "UNKNOWN",
                "ts_utc": ts,
                "bid": bid * scale,
                "ask": ask * scale,
                "bid_size": pd.to_numeric(d.get("bid_sz_00"), errors="coerce"),
                "ask_size": pd.to_numeric(d.get("ask_sz_00"), errors="coerce"),
                "last": np.nan,
                "exchange": "DATABENTO",
                "source": source,
            }
        )

    @classmethod
    def map_trades(cls, df: pd.DataFrame, source: str = "databento") -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame(columns=["symbol", "ts_utc", "price", "size", "exchange", "conditions", "source"])
        d = df.copy()
        ts_col = "ts_event" if "ts_event" in d.columns else "ts_recv"
        price = pd.to_numeric(d["price"], errors="coerce").astype(float)
        if price.abs().max(skipna=True) > 1e6:
            price = price * 1e-9
        return pd.DataFrame(
            {
                "symbol": d["symbol"].astype(str) if "symbol" in d.columns else "UNKNOWN",
                "ts_utc": pd.to_datetime(d[ts_col], utc=True),
                "price": price,
                "size": pd.to_numeric(d.get("size"), errors="coerce"),
                "exchange": d.get("publisher_id", "DATABENTO").astype(str) if "publisher_id" in d.columns else "DATABENTO",
                "conditions": d.get("flags", "").astype(str) if "flags" in d.columns else "",
                "source": source,
            }
        )

    def _get_df(self, symbols: Sequence[str], start: Any, end: Any, schema: str) -> pd.DataFrame:
        data = self.client.timeseries.get_range(
            dataset=self.dataset, symbols=list(symbols), schema=schema, start=start, end=end, stype_in="raw_symbol"
        )
        return data.to_df()

    def fetch_bars(self, symbols: Sequence[str], start: Any, end: Any, *, schema: str = "ohlcv-1m") -> pd.DataFrame:
        return self.map_bars(self._get_df(symbols, start, end, schema), source=f"databento:{schema}")

    def fetch_quotes(self, symbols: Sequence[str], start: Any, end: Any) -> pd.DataFrame:
        return self.map_quotes(self._get_df(symbols, start, end, "mbp-1"))


# --------------------------------------------------------------------------- vendor ingestion
def ingest_alpaca(
    warehouse: DataWarehouse,
    cfg: Mapping[str, Any],
    symbols: Sequence[str],
    start: datetime,
    end: datetime,
    *,
    feed: str | None = None,
    source: AlpacaDataSource | None = None,
    fetch_quotes: bool = True,
    actions_csv: Path | str | None = None,
) -> dict[str, Any]:
    """Ingest Alpaca bars (raw + adjusted) and optionally quotes."""
    ds = source or AlpacaDataSource()
    acfg = cfg.get("data", {}).get("alpaca", {})
    feed = feed or acfg.get("feed", "iex")
    raw = ds.fetch_bars(symbols, start, end, adjustment="raw", feed=feed)
    # Adjusted research bars are derived locally from raw bars + actions so the
    # adjustment method is identical across vendors.
    actions: list[CorporateAction] | None = None
    if actions_csv:
        actions = frame_to_actions(pd.read_csv(actions_csv).rename(columns={"date": "ex_date"}))
    else:
        try:
            actions = ds.fetch_corporate_actions(symbols, start.date() if isinstance(start, datetime) else start,
                                                 end.date() if isinstance(end, datetime) else end)
        except DataSourceError:
            actions = None  # falls back to actions already stored in the warehouse
    quotes = ds.fetch_quotes(symbols, start, end, feed=feed) if fetch_quotes else None
    if quotes is not None and not quotes.empty:
        quotes["ts_utc"] = pd.to_datetime(quotes["ts_utc"], utc=True)
        quotes["session_date"] = quotes["ts_utc"].dt.tz_convert(ET).dt.date
    return ingest_bars_frame(warehouse, cfg, raw, source=f"alpaca:{feed}", quotes=quotes, actions=actions)


def ingest_databento(
    warehouse: DataWarehouse,
    cfg: Mapping[str, Any],
    symbols: Sequence[str],
    start: Any,
    end: Any,
    *,
    schema: str = "ohlcv-1m",
    source: DatabentoDataSource | None = None,
    quotes: pd.DataFrame | None = None,
) -> dict[str, Any]:
    ds = source or DatabentoDataSource(dataset=cfg.get("data", {}).get("databento", {}).get("dataset", "EQUS.MINI"))
    raw = ds.fetch_bars(symbols, start, end, schema=schema)
    return ingest_bars_frame(warehouse, cfg, raw, source=f"databento:{schema}", quotes=quotes)
