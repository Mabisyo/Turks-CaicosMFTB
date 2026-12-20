"""Read-only SQLAlchemy data-access layer.

* PostgreSQL (``postgresql+psycopg://...``), SQLite (``sqlite:///...``) and
  DuckDB via ``duckdb-engine`` (``duckdb:///...``) URLs are supported.
* Every connection made by :class:`Database` is switched to read-only mode at
  the driver level (SQLite ``PRAGMA query_only``, PostgreSQL
  ``default_transaction_read_only``) *and* :meth:`Database.read_df` only allows
  a single ``SELECT`` / ``WITH`` statement.  The dashboard therefore cannot
  place orders or modify trading data.
* Relative SQLite paths are resolved against the ``dashboard/`` directory.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import pandas as pd
from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.sql import bindparam

from .config import DASHBOARD_DIR, mask_url

CORE_TABLES = ("fills", "orders", "positions", "pnl_daily", "pnl_intraday",
               "strategy_performance", "risk_events", "system_health",
               "backtest_results", "system_mode")

_FORBIDDEN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|MERGE|GRANT|REVOKE|"
    r"ATTACH|DETACH|PRAGMA|VACUUM|CALL|EXEC|EXECUTE|COPY|LOCK|SET|BEGIN|COMMIT|ROLLBACK)\b",
    re.IGNORECASE,
)
_READ_START = re.compile(r"^\s*(SELECT|WITH)\b", re.IGNORECASE)


class DatabaseError(RuntimeError):
    """Raised when the dashboard cannot read from the database."""


class ReadOnlyViolation(DatabaseError):
    """Raised when a statement is not a single read-only SELECT / WITH query."""


def resolve_database_url(url: str, base_dir: Path | None = None) -> str:
    """Resolve a relative SQLite/DuckDB file URL against ``dashboard/``."""
    base = base_dir or DASHBOARD_DIR
    raw = str(url or "").strip()
    for scheme in ("sqlite:///", "duckdb:///"):
        if raw.startswith(scheme):
            path_part = raw[len(scheme):].split("?", 1)[0]
            if path_part and path_part != ":memory:" and not re.match(r"^[A-Za-z]:[\\/]", path_part):
                candidate = Path(path_part)
                if not candidate.is_absolute():
                    candidate = (base / candidate).resolve()
                    return scheme + candidate.as_posix() + (("?" + raw.split("?", 1)[1]) if "?" in raw else "")
    return raw


def make_engine(url: str, *, read_only: bool = True, timeout_seconds: int = 15,
                base_dir: Path | None = None) -> Engine:
    """Create a SQLAlchemy engine with read-only connection enforcement."""
    resolved = resolve_database_url(url, base_dir)
    kwargs: dict[str, Any] = {}
    if resolved.startswith("sqlite"):
        kwargs["connect_args"] = {"timeout": timeout_seconds, "check_same_thread": False}
    else:
        kwargs["pool_pre_ping"] = True
    try:
        engine = create_engine(resolved, **kwargs)
    except Exception as exc:  # bad URL / missing driver
        raise DatabaseError(f"cannot create database engine for {mask_url(resolved)}: {exc}") from exc

    dialect = engine.dialect.name

    if read_only:
        @event.listens_for(engine, "connect")
        def _enforce_read_only(dbapi_conn, _record):  # pragma: no cover - driver callback
            cursor = dbapi_conn.cursor()
            try:
                if dialect == "sqlite":
                    cursor.execute("PRAGMA query_only = ON")
                elif dialect == "postgresql":
                    cursor.execute("SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY")
                elif dialect == "duckdb":
                    try:
                        cursor.execute("SET default_transaction_read_only = true")
                    except Exception:
                        pass
            finally:
                cursor.close()
    return engine


def coerce_utc(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    """Normalise timestamp columns to UTC pandas datetimes (SQLite returns strings)."""
    for col in columns:
        if col in df.columns and not df.empty:
            df[col] = pd.to_datetime(df[col], utc=True, errors="coerce")
    return df


def coerce_dates(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    for col in columns:
        if col in df.columns and not df.empty:
            df[col] = pd.to_datetime(df[col], errors="coerce").dt.date
    return df


def _validate_read_sql(sql: str) -> str:
    clean = (sql or "").strip()
    if clean.endswith(";"):
        clean = clean[:-1].strip()
    if not clean:
        raise ReadOnlyViolation("empty query")
    if ";" in clean:
        raise ReadOnlyViolation("multiple SQL statements are not allowed")
    if not _READ_START.match(clean):
        raise ReadOnlyViolation("only SELECT / WITH queries are allowed on the dashboard connection")
    if _FORBIDDEN.search(clean):
        raise ReadOnlyViolation("write/DDL keywords are not allowed on the dashboard connection")
    return clean


class Database:
    """Read-only database facade used by all dashboard queries."""

    def __init__(self, url: str, *, read_only: bool = True, timeout_seconds: int = 15,
                 base_dir: Path | None = None):
        self.url = resolve_database_url(url, base_dir)
        self.read_only = bool(read_only)
        self.timeout_seconds = int(timeout_seconds)
        self.engine = make_engine(self.url, read_only=self.read_only,
                                  timeout_seconds=self.timeout_seconds, base_dir=base_dir)
        self.dialect = self.engine.dialect.name

    # -- lifecycle -------------------------------------------------------------
    def close(self) -> None:
        self.engine.dispose()

    def healthcheck(self) -> bool:
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True
        except Exception as exc:
            raise DatabaseError(f"database unavailable ({mask_url(self.url)}): {exc}") from exc

    # -- introspection ---------------------------------------------------------
    def table_names(self) -> set[str]:
        try:
            inspector = inspect(self.engine)
            return set(inspector.get_table_names()) | set(inspector.get_view_names())
        except Exception as exc:
            raise DatabaseError(f"cannot inspect database ({mask_url(self.url)}): {exc}") from exc

    def has_table(self, name: str) -> bool:
        try:
            return bool(inspect(self.engine).has_table(name))
        except Exception:
            return False

    def missing_core_tables(self) -> list[str]:
        names = self.table_names()
        return [t for t in CORE_TABLES if t not in names]

    def schema_ready(self) -> bool:
        return not self.missing_core_tables()

    # -- reads -----------------------------------------------------------------
    def read_df(self, sql: str, params: Mapping[str, Any] | None = None,
                *, expanding: Sequence[str] = ()) -> pd.DataFrame:
        """Run one validated read-only query and return a DataFrame.

        ``:name`` bind parameters are supported.  Parameters listed in
        ``expanding`` accept a Python list and expand to ``IN (?, ?, ...)``.
        """
        clean = _validate_read_sql(sql)
        stmt = text(clean)
        if expanding:
            binds = [bindparam(name, expanding=True) for name in expanding
                     if re.search(rf":{re.escape(name)}\b", clean)]
            if binds:
                stmt = stmt.bindparams(*binds)
        query_params = dict(params or {})
        try:
            with self.engine.connect() as conn:
                df = pd.read_sql(stmt, conn, params=query_params)
        except SQLAlchemyError as exc:
            raise DatabaseError(f"query failed ({mask_url(self.url)}): {exc}") from exc
        except Exception as exc:
            raise DatabaseError(f"query failed ({mask_url(self.url)}): {exc}") from exc
        return df
