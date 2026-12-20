"""Shared pytest fixtures.

Tests never depend on network access, credentials or the user's real
``data/`` directory: every test gets an isolated temporary directory through
``cfg`` / ``warehouse`` and uses synthetic data clearly tagged
``source='synthetic'``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from etf_system.config import load_config  # noqa: E402
from etf_system.data.store import DataWarehouse  # noqa: E402


@pytest.fixture(scope="session")
def project_root() -> Path:
    return ROOT


@pytest.fixture
def cfg(tmp_path):
    """Isolated configuration (BACKTEST mode) pointing at temp paths."""
    c = load_config("backtest", apply_env=False)
    c["paths"].update(
        {
            "data_dir": str(tmp_path / "data"),
            "parquet_dir": str(tmp_path / "data" / "parquet"),
            "warehouse": str(tmp_path / "data" / "warehouse.duckdb"),
            "reports_dir": str(tmp_path / "reports"),
            "state_dir": str(tmp_path / "data" / "state"),
            "raw_dir": str(tmp_path / "data" / "raw"),
        }
    )
    return c


@pytest.fixture
def warehouse(cfg):
    wh = DataWarehouse.from_config(cfg)
    yield wh
    wh.close()


@pytest.fixture
def paper_cfg(cfg):
    from etf_system.config import deep_merge

    p = deep_merge(cfg, load_config("paper", apply_env=False))
    p["paths"] = dict(cfg["paths"])
    return p
