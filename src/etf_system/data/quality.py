"""Data-quality checks for bars, quotes and trades.

Checks are deterministic, aggregate issues to one record per
``(symbol, session_date, check_type)`` and can be persisted to the
``data_quality`` table so monitoring reports can regenerate later.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from ..timeutils import ExchangeCalendar

UTC = timezone.utc


@dataclass
class QualityIssue:
    check_type: str
    severity: str  # "error" | "warning" | "info"
    symbol: str
    session_date: date | None
    message: str
    details: dict[str, Any] = field(default_factory=dict)
    passed: bool = False

    def to_record(self, source: str = "quality", now: datetime | None = None) -> dict[str, Any]:
        import uuid

        return {
            "check_id": f"DQ-{uuid.uuid4().hex[:16]}",
            "ts_utc": now or datetime.now(tz=UTC),
            "symbol": self.symbol,
            "check_type": self.check_type,
            "severity": self.severity,
            "passed": bool(self.passed),
            "details_json": json.dumps({"message": self.message, **self.details}, default=str),
            "session_date": self.session_date,
            "source": source,
        }


@dataclass
class QualityReport:
    issues: list[QualityIssue] = field(default_factory=list)
    checked: int = 0

    @property
    def errors(self) -> list[QualityIssue]:
        return [i for i in self.issues if i.severity == "error" and not i.passed]

    @property
    def warnings(self) -> list[QualityIssue]:
        return [i for i in self.issues if i.severity == "warning" and not i.passed]

    @property
    def passed(self) -> bool:
        return len(self.errors) == 0

    ok = passed

    def summary(self) -> dict[str, int]:
        out: dict[str, int] = {"checked": self.checked, "errors": len(self.errors), "warnings": len(self.warnings)}
        by_type: dict[str, int] = {}
        for i in self.errors + self.warnings:
            by_type[i.check_type] = by_type.get(i.check_type, 0) + 1
        out.update(by_type)
        return out

    def to_frame(self, source: str = "quality") -> pd.DataFrame:
        cols = ["check_id", "ts_utc", "symbol", "check_type", "severity", "passed", "details_json", "session_date", "source"]
        if not self.issues:
            return pd.DataFrame(columns=cols)
        now = datetime.now(tz=UTC)
        return pd.DataFrame([i.to_record(source=source, now=now) for i in self.issues], columns=cols)

    def save(self, warehouse, source: str = "quality", parquet: bool = True) -> int:
        df = self.to_frame(source)
        if df.empty:
            return 0
        return warehouse.write("data_quality", df, parquet=parquet, dataset="data_quality", date_col="session_date")


class DataQualityChecker:
    """Configurable checks for bars, quotes and trades."""

    def __init__(
        self,
        *,
        max_gap_bars: int = 1,
        bad_tick_pct: float = 0.25,
        zero_volume_pct: float = 0.05,
        stale_quote_sec: float = 5.0,
        max_spread_bps: float = 25.0,
        high_low_pct: float = 0.30,
        stale_bar_run: int = 20,
        bar_minutes: int = 1,
    ):
        self.max_gap_bars = int(max_gap_bars)
        self.bad_tick_pct = float(bad_tick_pct)
        self.zero_volume_pct = float(zero_volume_pct)
        self.stale_quote_sec = float(stale_quote_sec)
        self.max_spread_bps = float(max_spread_bps)
        self.high_low_pct = float(high_low_pct)
        self.stale_bar_run = int(stale_bar_run)
        self.bar_minutes = int(bar_minutes)

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> "DataQualityChecker":
        q = cfg.get("data", {}).get("quality", {})
        return cls(
            max_gap_bars=q.get("max_gap_bars", 1),
            bad_tick_pct=q.get("bad_tick_pct", 0.25),
            zero_volume_pct=q.get("zero_volume_pct", 0.05),
            stale_quote_sec=q.get("stale_quote_sec", 5.0),
            max_spread_bps=q.get("max_spread_bps", 25.0),
            high_low_pct=q.get("high_low_pct", 0.30),
            bar_minutes=cfg.get("data", {}).get("bar_minutes", 1),
        )

    # ------------------------------------------------------------------ bars
    def check_bars(
        self,
        bars: pd.DataFrame,
        calendar: ExchangeCalendar | None = None,
        *,
        expected_dates: Sequence[date] | None = None,
        symbols: Sequence[str] | None = None,
    ) -> QualityReport:
        cal = calendar or ExchangeCalendar()
        report = QualityReport()
        if bars is None or bars.empty:
            report.issues.append(QualityIssue("empty_bars", "error", "*", None, "no bars supplied"))
            return report
        df = bars.copy()
        if "ts_utc" in df.columns and not pd.api.types.is_datetime64_any_dtype(df["ts_utc"]):
            df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True)
        if "session_date" not in df.columns:
            df["session_date"] = df["ts_utc"].dt.tz_convert("America/New_York").dt.date
        if "symbol" not in df.columns:
            df["symbol"] = "UNKNOWN"
        report.checked = len(df)

        # 1) OHLC sanity -------------------------------------------------------
        o, h, l, c, v = (df[k].astype(float) for k in ("open", "high", "low", "close", "volume"))
        bad_price = (o <= 0) | (h <= 0) | (l <= 0) | (c <= 0) | ~np.isfinite(o + h + l + c)
        bad_ohlc = (h < np.maximum(o, c) - 1e-9) | (l > np.minimum(o, c) + 1e-9) | (h < l - 1e-9)
        bad_vol = (v < 0) | ~np.isfinite(v)
        bad = bad_price | bad_ohlc | bad_vol
        if bad.any():
            for (sym, sd), g in df[bad].groupby(["symbol", "session_date"]):
                report.issues.append(
                    QualityIssue("bad_ohlc", "error", str(sym), _as_date(sd),
                                 f"{len(g)} bars with invalid OHLC/volume",
                                 {"count": int(len(g)), "first_ts": str(g['ts_utc'].iloc[0])})
                )

        # 2) Duplicate timestamps ---------------------------------------------
        dup = df.duplicated(subset=["symbol", "ts_utc"], keep=False)
        if dup.any():
            for (sym, sd), g in df[dup].groupby(["symbol", "session_date"]):
                report.issues.append(
                    QualityIssue("duplicate_timestamp", "error", str(sym), _as_date(sd),
                                 f"{len(g)} duplicate bar timestamps", {"count": int(len(g))})
                )

        # 3) Out-of-session bars ----------------------------------------------
        for (sym, sd), g in df.groupby(["symbol", "session_date"]):
            d = _as_date(sd)
            if not cal.is_trading_day(d):
                report.issues.append(
                    QualityIssue("out_of_session", "error", str(sym), d, "bars on a non-trading day", {"count": int(len(g))})
                )
                continue
            o_utc, c_utc = cal.session_bounds_utc(d)
            o_ts = pd.Timestamp(o_utc).tz_convert("UTC")
            c_ts = pd.Timestamp(c_utc).tz_convert("UTC")
            outside = (g["ts_utc"] < o_ts) | (g["ts_utc"] >= c_ts)
            if outside.any():
                report.issues.append(
                    QualityIssue("out_of_session", "error", str(sym), d,
                                 f"{int(outside.sum())} bars outside the regular session",
                                 {"count": int(outside.sum())})
                )

        # 4) Gaps, zero volume, bad ticks, stale bars per symbol-day ----------
        dates = list(expected_dates) if expected_dates is not None else sorted({_as_date(d) for d in df["session_date"]})
        syms = list(symbols) if symbols is not None else sorted(df["symbol"].unique())
        by_key = {k: g.sort_values("ts_utc") for k, g in df.groupby(["symbol", "session_date"])}
        for sym in syms:
            prev_close: float | None = None
            prev_date: date | None = None
            for d in sorted(_as_date(x) for x in dates):
                if not cal.is_trading_day(d):
                    continue
                g = by_key.get((sym, d))
                expected = cal.session_minutes(d) // self.bar_minutes
                if g is None or len(g) == 0:
                    if expected > self.max_gap_bars:
                        report.issues.append(
                            QualityIssue("gap", "error", str(sym), d, f"missing entire session ({expected} bars)",
                                         {"missing": expected, "expected": expected})
                        )
                    continue
                missing = expected - len(g)
                if missing > self.max_gap_bars:
                    report.issues.append(
                        QualityIssue("gap", "error", str(sym), d, f"{missing} missing bars of {expected}",
                                     {"missing": int(missing), "expected": expected})
                    )
                # zero volume
                zv = float((g["volume"].to_numpy(dtype=float) <= 0).mean()) if len(g) else 0.0
                if zv > self.zero_volume_pct:
                    report.issues.append(
                        QualityIssue("zero_volume", "warning" if zv < 1.0 else "error", str(sym), d,
                                     f"{zv:.1%} of bars have zero volume", {"zero_fraction": zv})
                    )
                # continuity: close-to-close vs previous bar, and open gap vs prev close
                closes = g["close"].to_numpy(dtype=float)
                prev = np.concatenate([[prev_close if prev_close is not None else closes[0]], closes[:-1]])
                with np.errstate(divide="ignore", invalid="ignore"):
                    rets = np.abs(closes / prev - 1.0)
                day_open = float(g["open"].iloc[0])
                gap_bad = False
                if prev_close is not None and prev_close > 0:
                    gap_bad = abs(day_open / prev_close - 1.0) > self.bad_tick_pct * 2
                n_bad = int(np.nansum(rets[1:] > self.bad_tick_pct)) + (1 if gap_bad else 0)
                rng_pct = float(((g["high"].to_numpy(dtype=float) - g["low"].to_numpy(dtype=float))
                                 / np.maximum(g["low"].to_numpy(dtype=float), 1e-9)).max())
                if n_bad > 0 or rng_pct > self.high_low_pct:
                    report.issues.append(
                        QualityIssue("bad_tick", "error", str(sym), d,
                                     f"{n_bad} extreme returns, max bar range {rng_pct:.1%}",
                                     {"extreme_returns": n_bad, "max_range_pct": rng_pct})
                    )
                # stale bars: long run of identical closes
                if len(closes) > self.stale_bar_run:
                    same = np.diff(closes) == 0
                    run = 0
                    max_run = 0
                    for s in same:
                        run = run + 1 if s else 0
                        max_run = max(max_run, run)
                    if max_run >= self.stale_bar_run:
                        report.issues.append(
                            QualityIssue("stale_bars", "warning", str(sym), d,
                                         f"{max_run} consecutive unchanged closes", {"max_run": max_run})
                        )
                prev_close = float(closes[-1])
                prev_date = d
                _ = prev_date
        return report

    # ---------------------------------------------------------------- quotes
    def check_quotes(self, quotes: pd.DataFrame, now: datetime | None = None) -> QualityReport:
        report = QualityReport()
        if quotes is None or quotes.empty:
            report.issues.append(QualityIssue("empty_quotes", "error", "*", None, "no quotes supplied"))
            return report
        q = quotes.copy()
        if not pd.api.types.is_datetime64_any_dtype(q["ts_utc"]):
            q["ts_utc"] = pd.to_datetime(q["ts_utc"], utc=True)
        q["session_date"] = q["ts_utc"].dt.tz_convert("America/New_York").dt.date
        report.checked = len(q)
        bid, ask = q["bid"].astype(float), q["ask"].astype(float)
        last_ts = q["ts_utc"].max()
        reference_now = pd.Timestamp(now or last_ts).tz_convert("UTC") if now is not None else last_ts
        for sym, g in q.groupby("symbol"):
            sd = _as_date(g["session_date"].iloc[-1])
            crossed = g[bid.loc[g.index] > ask.loc[g.index]]
            if len(crossed):
                report.issues.append(QualityIssue("crossed_quote", "error", str(sym), sd,
                                                  f"{len(crossed)} crossed quotes", {"count": int(len(crossed))}))
            locked = g[bid.loc[g.index] == ask.loc[g.index]]
            if len(locked) > 0.25 * len(g):
                report.issues.append(QualityIssue("locked_quote", "warning", str(sym), sd,
                                                  f"{len(locked)} locked quotes", {"count": int(len(locked))}))
            nonpos = g[(bid.loc[g.index] <= 0) | (ask.loc[g.index] <= 0) | bid.loc[g.index].isna() | ask.loc[g.index].isna()]
            if len(nonpos):
                report.issues.append(QualityIssue("nonpositive_quote", "error", str(sym), sd,
                                                  f"{len(nonpos)} non-positive/missing quotes", {"count": int(len(nonpos))}))
            mid = 0.5 * (g["bid"] + g["ask"])
            spread_bps = (g["ask"] - g["bid"]) / mid * 10000.0
            wide = spread_bps > self.max_spread_bps
            if wide.any():
                report.issues.append(QualityIssue("wide_spread", "warning", str(sym), sd,
                                                  f"{int(wide.sum())} quotes wider than {self.max_spread_bps} bps",
                                                  {"count": int(wide.sum()), "max_bps": float(spread_bps.max())}))
            if "bid_size" in g.columns and "ask_size" in g.columns:
                nosize = (g["bid_size"].fillna(0) <= 0) | (g["ask_size"].fillna(0) <= 0)
                if nosize.any():
                    report.issues.append(QualityIssue("zero_quote_size", "warning", str(sym), sd,
                                                      f"{int(nosize.sum())} quotes with zero size",
                                                      {"count": int(nosize.sum())}))
            # stale: quote age at the end of the sample, or unchanged top of book
            g_sorted = g.sort_values("ts_utc")
            last_age = (reference_now - g_sorted["ts_utc"].iloc[-1]).total_seconds()
            if last_age > self.stale_quote_sec:
                report.issues.append(QualityIssue("stale_quote", "error", str(sym), sd,
                                                  f"last quote is {last_age:.1f}s old",
                                                  {"age_sec": last_age, "threshold_sec": self.stale_quote_sec}))
            if len(g_sorted) >= 2:
                unchanged = (g_sorted["bid"].diff() == 0) & (g_sorted["ask"].diff() == 0)
                dt = g_sorted["ts_utc"].diff().dt.total_seconds().fillna(0.0)
                # Length of the trailing unchanged run. A frozen feed is only
                # "stale" when updates arrive frequently (sub-second/1s feed)
                # yet the top of book never changes; snapshot data sampled at
                # 1-minute intervals legitimately shows an unchanged price.
                run_sec = 0.0
                run_updates = 0
                for i in range(len(g_sorted) - 1, 0, -1):
                    if unchanged.iloc[i]:
                        run_sec += float(dt.iloc[i])
                        run_updates += 1
                    else:
                        break
                mean_spacing = run_sec / run_updates if run_updates > 0 else float("inf")
                if run_updates >= 2 and run_sec > self.stale_quote_sec and mean_spacing <= 1.0:
                    report.issues.append(QualityIssue("stale_quote", "error", str(sym), sd,
                                                      f"top of book unchanged for {run_sec:.1f}s",
                                                      {"unchanged_sec": run_sec,
                                                       "updates": run_updates}))
        return report

    # ---------------------------------------------------------------- trades
    def check_trades(self, trades: pd.DataFrame, bars: pd.DataFrame | None = None) -> QualityReport:
        report = QualityReport()
        if trades is None or trades.empty:
            return report
        t = trades.copy()
        report.checked = len(t)
        t["session_date"] = pd.to_datetime(t["ts_utc"], utc=True).dt.tz_convert("America/New_York").dt.date
        bad = (t["price"] <= 0) | (t["size"] <= 0) | ~np.isfinite(t["price"])
        if bad.any():
            for (sym, sd), g in t[bad].groupby(["symbol", "session_date"]):
                report.issues.append(QualityIssue("bad_trade", "error", str(sym), _as_date(sd),
                                                  f"{len(g)} trades with non-positive price/size", {"count": int(len(g))}))
        if bars is not None and not bars.empty:
            # Trades are checked against raw (unadjusted) bars when present,
            # otherwise against whatever bar set was supplied.
            b = bars
            if "is_adjusted" in b.columns and (~b["is_adjusted"].astype(bool)).any():
                b = b[~b["is_adjusted"].astype(bool)]
            if "session_date" not in b.columns:
                b = b.assign(session_date=pd.to_datetime(b["ts_utc"], utc=True)
                             .dt.tz_convert("America/New_York").dt.date)
            agg = b.groupby(["symbol", "session_date"]).agg(high=("high", "max"), low=("low", "min")).reset_index()
            m = t.merge(agg, on=["symbol", "session_date"], how="left")
            outside = m[(m["price"] > m["high"] * 1.01) | (m["price"] < m["low"] * 0.99)]
            for (sym, sd), g in outside.groupby(["symbol", "session_date"]):
                report.issues.append(QualityIssue("off_bar_trade", "warning", str(sym), _as_date(sd),
                                                  f"{len(g)} trades outside the bar high/low",
                                                  {"count": int(len(g))}))
        return report


def _as_date(v: Any) -> date:
    if isinstance(v, pd.Timestamp):
        return v.date()
    if isinstance(v, datetime):
        return v.date()
    return v


def check_stale_feed(last_ts: datetime | pd.Timestamp | None, now: datetime, max_age_sec: float) -> QualityIssue | None:
    """Return a stale-data issue if the latest market timestamp is too old."""
    if last_ts is None:
        return QualityIssue("stale_feed", "error", "*", None, "no market data received", {"max_age_sec": max_age_sec})
    last = pd.Timestamp(last_ts)
    if last.tzinfo is None:
        last = last.tz_localize("UTC")
    age = (pd.Timestamp(now) - last).total_seconds()
    if age > max_age_sec:
        return QualityIssue("stale_feed", "error", "*", None, f"market data is {age:.1f}s old",
                            {"age_sec": age, "max_age_sec": max_age_sec})
    return None
