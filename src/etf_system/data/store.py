"""SQL warehouse (DuckDB local / PostgreSQL production), schema migrations and
Parquet storage.

All timestamps are stored as UTC. DuckDB is the default local analytical store;
``PostgresWarehouse`` provides the same small interface for PostgreSQL and is
used when ``ETF_WAREHOUSE_DSN`` (a ``postgresql://...`` DSN) is configured.
"""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ..config import PROJECT_ROOT

UTC = timezone.utc


def utc_now() -> datetime:
    return datetime.now(tz=UTC)


def normalize_timestamps(df: pd.DataFrame) -> pd.DataFrame:
    """Make every datetime column timezone-aware UTC (naive values are UTC)."""
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[col]):
            if out[col].dt.tz is None:
                out[col] = out[col].dt.tz_localize("UTC")
            else:
                out[col] = out[col].dt.tz_convert("UTC")
    return out


def _split_sql(sql: str) -> list[str]:
    """Split a migration file into statements, ignoring ``--`` comments."""
    lines = []
    for line in sql.splitlines():
        stripped = line.strip()
        if stripped.startswith("--"):
            continue
        lines.append(line)
    cleaned = "\n".join(lines)
    return [s.strip() for s in cleaned.split(";") if s.strip()]


class MigrationError(RuntimeError):
    pass


def apply_migrations(conn, migrations_dir: Path) -> list[str]:
    """Apply ``*.sql`` migrations in filename order, tracking them in SQL."""
    migrations_dir = Path(migrations_dir)
    if not migrations_dir.exists():
        raise MigrationError(f"migrations directory not found: {migrations_dir}")
    conn.execute(
        "CREATE TABLE IF NOT EXISTS schema_migrations (version TEXT PRIMARY KEY, applied_at TIMESTAMPTZ NOT NULL)"
    )
    applied = {r[0] for r in conn.execute("SELECT version FROM schema_migrations").fetchall()}
    newly_applied: list[str] = []
    for path in sorted(migrations_dir.glob("*.sql")):
        version = path.stem
        if version in applied:
            continue
        for stmt in _split_sql(path.read_text(encoding="utf-8")):
            try:
                conn.execute(stmt)
            except Exception as exc:  # pragma: no cover - surfaced with file context
                raise MigrationError(f"migration {version} failed on statement:\n{stmt}\n{exc}") from exc
        conn.execute("INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)", [version, utc_now()])
        newly_applied.append(version)
    return newly_applied


class DuckDBWarehouse:
    """Local DuckDB warehouse with Parquet export."""

    dialect = "duckdb"

    def __init__(self, db_path: Path | str, migrations_dir: Path | str | None = None, *, read_only: bool = False):
        import duckdb

        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = duckdb.connect(str(self.db_path), read_only=read_only)
        self.migrations_dir = Path(migrations_dir) if migrations_dir else PROJECT_ROOT / "sql" / "migrations"
        if not read_only:
            self.applied_migrations = apply_migrations(self.conn, self.migrations_dir)
        else:
            self.applied_migrations = []

    # -- core helpers -------------------------------------------------------
    def execute(self, sql: str, params: Sequence[Any] | None = None) -> None:
        self.conn.execute(sql, list(params) if params is not None else None)

    def executemany(self, sql: str, rows: Iterable[Sequence[Any]]) -> None:
        rows = list(rows)
        if rows:
            self.conn.executemany(sql, rows)

    def query_df(self, sql: str, params: Sequence[Any] | None = None) -> pd.DataFrame:
        return self.conn.execute(sql, list(params) if params is not None else None).fetchdf()

    def query_one(self, sql: str, params: Sequence[Any] | None = None):
        row = self.conn.execute(sql, list(params) if params is not None else None).fetchone()
        return row[0] if row else None

    def table_columns(self, table: str) -> list[str]:
        rows = self.conn.execute(f"PRAGMA table_info('{table}')").fetchall()
        return [r[1] for r in rows]

    def table_names(self) -> list[str]:
        return [r[0] for r in self.conn.execute("SELECT table_name FROM information_schema.tables").fetchall()]

    def column_dtypes(self, table: str) -> dict[str, str]:
        rows = self.conn.execute(f"PRAGMA table_info('{table}')").fetchall()
        return {r[1]: str(r[2]).upper() for r in rows}

    def primary_key(self, table: str) -> list[str]:
        rows = self.conn.execute(f"PRAGMA table_info('{table}')").fetchall()
        pk = [(int(r[5]), r[1]) for r in rows if r[5]]
        return [name for _, name in sorted(pk)]

    # -- writes -------------------------------------------------------------
    def upsert_df(self, table: str, df: pd.DataFrame) -> int:
        """Insert or replace rows by primary key. Missing columns are omitted."""
        if df is None or df.empty:
            return 0
        df = normalize_timestamps(df)
        table_cols = self.table_columns(table)
        if not table_cols:
            raise MigrationError(f"unknown table: {table}")
        unknown = [c for c in df.columns if c not in table_cols]
        if unknown:
            raise MigrationError(f"columns {unknown} do not exist in table {table}")
        cols = [c for c in table_cols if c in df.columns]
        data = df[cols].copy()
        dtypes = self.column_dtypes(table)
        for c in cols:
            t = dtypes.get(c, "")
            if t.startswith("TIMESTAMP") and not pd.api.types.is_datetime64_any_dtype(data[c]):
                data[c] = pd.to_datetime(data[c], utc=True)
            elif t == "DATE" and not pd.api.types.is_datetime64_any_dtype(data[c]):
                data[c] = pd.to_datetime(data[c]).dt.date
            elif t.startswith(("DOUBLE", "BIGINT", "INTEGER")) and data[c].dtype == object:
                data[c] = pd.to_numeric(data[c], errors="coerce")
        self.conn.register("_upsert_df", data)
        col_sql = ", ".join(f'"{c}"' for c in cols)
        self.conn.execute(f'INSERT OR REPLACE INTO "{table}" ({col_sql}) SELECT {col_sql} FROM _upsert_df')
        self.conn.unregister("_upsert_df")
        return len(data)

    def insert_df(self, table: str, df: pd.DataFrame, *, ignore_conflicts: bool = False) -> int:
        """Plain insert; on conflict either raise or ignore conflicting rows."""
        if df is None or df.empty:
            return 0
        df = normalize_timestamps(df)
        table_cols = self.table_columns(table)
        cols = [c for c in table_cols if c in df.columns]
        data = df[cols].copy()
        self.conn.register("_insert_df", data)
        col_sql = ", ".join(f'"{c}"' for c in cols)
        verb = "INSERT OR IGNORE" if ignore_conflicts else "INSERT"
        self.conn.execute(f'{verb} INTO "{table}" ({col_sql}) SELECT {col_sql} FROM _insert_df')
        self.conn.unregister("_insert_df")
        return len(data)

    def delete_where(self, table: str, where: str, params: Sequence[Any] | None = None) -> None:
        self.execute(f'DELETE FROM "{table}" WHERE {where}', params)

    def close(self) -> None:
        self.conn.close()


class PostgresWarehouse:
    """PostgreSQL implementation of the warehouse interface (production option).

    Requires ``psycopg`` (v3) and a DSN such as
    ``postgresql://user:pass@host:5432/etf``. Migrations are the same SQL files
    as DuckDB. ``upsert_df`` builds ``INSERT ... ON CONFLICT (pk) DO UPDATE``
    from the table's primary key columns.
    """

    dialect = "postgres"

    def __init__(self, dsn: str, migrations_dir: Path | str | None = None):
        import psycopg  # lazy optional dependency

        self.dsn = dsn
        self.conn = psycopg.connect(dsn, autocommit=True)
        self.migrations_dir = Path(migrations_dir) if migrations_dir else PROJECT_ROOT / "sql" / "migrations"
        self.applied_migrations = self._apply_migrations()
        self._pk_cache: dict[str, list[str]] = {}

    def _apply_migrations(self) -> list[str]:
        cur = self.conn.cursor()
        cur.execute(
            "CREATE TABLE IF NOT EXISTS schema_migrations (version TEXT PRIMARY KEY, applied_at TIMESTAMPTZ NOT NULL)"
        )
        cur.execute("SELECT version FROM schema_migrations")
        applied = {r[0] for r in cur.fetchall()}
        new: list[str] = []
        for path in sorted(self.migrations_dir.glob("*.sql")):
            version = path.stem
            if version in applied:
                continue
            for stmt in _split_sql(path.read_text(encoding="utf-8")):
                try:
                    cur.execute(stmt)
                except Exception as exc:  # pragma: no cover
                    raise MigrationError(f"migration {version} failed on statement:\n{stmt}\n{exc}") from exc
            cur.execute("INSERT INTO schema_migrations (version, applied_at) VALUES (%s, %s)", (version, utc_now()))
            new.append(version)
        return new

    def execute(self, sql: str, params: Sequence[Any] | None = None) -> None:
        with self.conn.cursor() as cur:
            cur.execute(sql, params)
        self.conn.commit()

    def executemany(self, sql: str, rows: Iterable[Sequence[Any]]) -> None:
        rows = list(rows)
        if not rows:
            return
        with self.conn.cursor() as cur:
            cur.executemany(sql, rows)
        self.conn.commit()

    def query_df(self, sql: str, params: Sequence[Any] | None = None) -> pd.DataFrame:
        import psycopg

        # Convert DuckDB-style '?' placeholders to '%s'.
        sql_ps = sql.replace("?", "%s")
        with self.conn.cursor() as cur:
            cur.execute(sql_ps, params)
            cols = [d.name for d in cur.description]
            rows = cur.fetchall()
        return pd.DataFrame(rows, columns=cols)

    def query_one(self, sql: str, params: Sequence[Any] | None = None):
        df = self.query_df(sql, params)
        if df.empty:
            return None
        return df.iloc[0, 0]

    def table_columns(self, table: str) -> list[str]:
        df = self.query_df(
            "SELECT column_name FROM information_schema.columns WHERE table_name = ? ORDER BY ordinal_position", [table]
        )
        return df["column_name"].tolist()

    def _primary_key(self, table: str) -> list[str]:
        if table not in self._pk_cache:
            df = self.query_df(
                """SELECT kcu.column_name
                   FROM information_schema.table_constraints tc
                   JOIN information_schema.key_column_usage kcu
                     ON tc.constraint_name = kcu.constraint_name
                   WHERE tc.table_name = ? AND tc.constraint_type = 'PRIMARY KEY'
                   ORDER BY kcu.ordinal_position""",
                [table],
            )
            self._pk_cache[table] = df["column_name"].tolist()
        return self._pk_cache[table]

    def primary_key(self, table: str) -> list[str]:
        return self._primary_key(table)

    def upsert_df(self, table: str, df: pd.DataFrame) -> int:
        if df is None or df.empty:
            return 0
        df = normalize_timestamps(df)
        table_cols = self.table_columns(table)
        cols = [c for c in table_cols if c in df.columns]
        pk = self._primary_key(table) or [cols[0]]
        placeholders = ", ".join(["%s"] * len(cols))
        updates = ", ".join(f'"{c}" = EXCLUDED."{c}"' for c in cols if c not in pk)
        conflict = f'ON CONFLICT ({", ".join(chr(34) + p + chr(34) for p in pk)})'
        sql = (
            f'INSERT INTO "{table}" ({", ".join(chr(34) + c + chr(34) for c in cols)}) VALUES ({placeholders}) '
            + (f"{conflict} DO UPDATE SET {updates}" if updates else f"{conflict} DO NOTHING")
        )
        rows = [tuple(None if (isinstance(v, float) and pd.isna(v)) else v for v in rec) for rec in df[cols].itertuples(index=False, name=None)]
        self.executemany(sql, rows)
        return len(rows)

    def insert_df(self, table: str, df: pd.DataFrame, *, ignore_conflicts: bool = False) -> int:
        if df is None or df.empty:
            return 0
        df = normalize_timestamps(df)
        cols = [c for c in self.table_columns(table) if c in df.columns]
        placeholders = ", ".join(["%s"] * len(cols))
        conflict = " ON CONFLICT DO NOTHING" if ignore_conflicts else ""
        sql = f'INSERT INTO "{table}" ({", ".join(chr(34) + c + chr(34) for c in cols)}) VALUES ({placeholders}){conflict}'
        rows = [tuple(None if (isinstance(v, float) and pd.isna(v)) else v for v in rec) for rec in df[cols].itertuples(index=False, name=None)]
        self.executemany(sql, rows)
        return len(rows)

    def delete_where(self, table: str, where: str, params: Sequence[Any] | None = None) -> None:
        where_ps = where.replace("?", "%s")
        self.execute(f'DELETE FROM "{table}" WHERE {where_ps}', params)

    def close(self) -> None:
        self.conn.close()


class ParquetStore:
    """Partitioned Parquet storage: ``<root>/<dataset>/date=YYYY-MM-DD/data.parquet``.

    Each file is written atomically via a temp file + replace. Reads use
    DuckDB's Parquet scanner with hive partition support.
    """

    def __init__(self, root: Path | str):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._duck = None

    def _duckdb(self):
        if self._duck is None:
            import duckdb

            self._duck = duckdb.connect(":memory:")
        return self._duck

    def partition_path(self, dataset: str, date_str: str) -> Path:
        return self.root / dataset / f"date={date_str}" / "data.parquet"

    def write(self, dataset: str, df: pd.DataFrame, date_col: str | None = "session_date",
              key_cols: Sequence[str] | None = None) -> list[Path]:
        """Write a DataFrame to date partitions.

        When ``key_cols`` is given, rows are upserted into an existing
        partition (deduplicated on ``key_cols`` keeping the new row), matching
        the SQL warehouse's upsert semantics. Without ``key_cols`` the
        partition file is replaced. If ``date_col`` is None or missing,
        everything is written as ``date=all/data.parquet``.
        """
        if df is None or df.empty:
            return []
        df = normalize_timestamps(df)
        written: list[Path] = []
        if date_col and date_col in df.columns:
            dates = pd.to_datetime(df[date_col]).dt.strftime("%Y-%m-%d")
            for date_str, group in df.groupby(dates, sort=True):
                group = group.dropna(axis=1, how="all")
                path = self.partition_path(dataset, date_str)
                if key_cols and path.exists() and all(k in group.columns for k in key_cols):
                    existing = self._read_file(path)
                    if not existing.empty and all(k in existing.columns for k in key_cols):
                        # Date columns read back from Parquet are timestamps;
                        # align the new rows to that dtype before concatenating
                        # so the merged column does not degrade to object.
                        for c in group.columns:
                            if (c in existing.columns and pd.api.types.is_datetime64_any_dtype(existing[c])
                                    and not pd.api.types.is_datetime64_any_dtype(group[c])):
                                group = group.copy()
                                group[c] = pd.to_datetime(group[c], utc=True).astype(existing[c].dtype)
                        # Align the union of columns, new data last so it wins.
                        merged = pd.concat([existing, group], ignore_index=True, sort=False)
                        merged = merged.drop_duplicates(subset=list(key_cols), keep="last")
                        group = normalize_timestamps(merged)
                written.append(self._write_file(dataset, date_str, group))
        else:
            written.append(self._write_file(dataset, "all", df))
        return written

    def _read_file(self, path: Path) -> pd.DataFrame:
        duck = self._duckdb()
        df = duck.execute(f"SELECT * FROM read_parquet('{path.as_posix()}')").fetchdf()
        for col in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df[col]) and df[col].dt.tz is None:
                df[col] = df[col].dt.tz_localize("UTC")
        return df

    def _write_file(self, dataset: str, date_str: str, df: pd.DataFrame) -> Path:
        path = self.partition_path(dataset, date_str)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".parquet.tmp")
        # Convert tz-aware timestamps to UTC-naive microseconds for broad engine
        # compatibility; readers re-localize to UTC.
        table = pa.Table.from_pandas(df, preserve_index=False)
        for i, field in enumerate(table.schema):
            if pa.types.is_timestamp(field.type) and field.type.tz is not None:
                col = table.column(i).cast(pa.timestamp("us", tz="UTC")).cast(pa.timestamp("us"))
                table = table.set_column(i, pa.field(field.name, pa.timestamp("us")), col)
        pq.write_table(table, tmp, compression="snappy")
        tmp.replace(path)
        return path

    def read(self, dataset: str, symbols: Sequence[str] | None = None) -> pd.DataFrame:
        base = self.root / dataset
        if not base.exists() or not any(base.glob("date=*/data.parquet")):
            return pd.DataFrame()
        pattern = (base / "date=*" / "data.parquet").as_posix()
        duck = self._duckdb()
        sql = f"SELECT * EXCLUDE (date) FROM read_parquet('{pattern}', hive_partitioning=true)"
        # DuckDB may not support EXCLUDE on older versions; fall back safely.
        try:
            df = duck.execute(sql).fetchdf()
        except Exception:
            df = duck.execute(f"SELECT * FROM read_parquet('{pattern}', hive_partitioning=true)").fetchdf()
            if "date" in df.columns:
                df = df.drop(columns=["date"])
        if symbols and "symbol" in df.columns:
            df = df[df["symbol"].isin(list(symbols))].reset_index(drop=True)
        for col in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df[col]) and df[col].dt.tz is None:
                df[col] = df[col].dt.tz_localize("UTC")
        return df

    def datasets(self) -> list[str]:
        if not self.root.exists():
            return []
        return sorted(p.name for p in self.root.iterdir() if p.is_dir())


def open_warehouse(cfg: Mapping[str, Any], *, read_only: bool = False):
    """Open the configured warehouse (PostgreSQL DSN env var or DuckDB file)."""
    import os
    from ..config import get_path

    dsn = os.environ.get("ETF_WAREHOUSE_DSN")
    migrations_dir = get_path(cfg, "migrations_dir")
    if dsn and dsn.startswith("postgres"):
        return PostgresWarehouse(dsn, migrations_dir)
    return DuckDBWarehouse(get_path(cfg, "warehouse"), migrations_dir, read_only=read_only)


class DataWarehouse:
    """Facade that writes every dataset to both SQL and Parquet where useful."""

    def __init__(self, sql: DuckDBWarehouse | PostgresWarehouse, parquet: ParquetStore):
        self.sql = sql
        self.parquet = parquet

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any], *, read_only: bool = False) -> "DataWarehouse":
        from ..config import get_path

        sql = open_warehouse(cfg, read_only=read_only)
        parquet = ParquetStore(get_path(cfg, "parquet_dir"))
        return cls(sql, parquet)

    def write(self, table: str, df: pd.DataFrame, *, parquet: bool = True, dataset: str | None = None,
              date_col: str | None = "session_date", mode: str = "upsert") -> int:
        if df is None or df.empty:
            return 0
        # Columns such as session_date are storage/partition helpers and may not
        # exist in every table; project onto the table's actual columns.
        table_cols = set(self.sql.table_columns(table))
        if not table_cols:
            raise MigrationError(f"unknown table: {table}")
        keep = [c for c in df.columns if c in table_cols]
        if not keep:
            raise MigrationError(f"none of the columns {list(df.columns)} exist in table {table}")
        sql_df = df[keep]
        if mode == "upsert":
            n = self.sql.upsert_df(table, sql_df)
        else:
            n = self.sql.insert_df(table, sql_df)
        if parquet:
            pk = self.sql.primary_key(table) if mode == "upsert" else None
            self.parquet.write(dataset or table, df, date_col=date_col, key_cols=pk or None)
        return n

    def close(self) -> None:
        self.sql.close()


def new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:16]}"


def write_json(path: Path | str, obj: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    return path
