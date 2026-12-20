"""Shared pytest fixtures for the dashboard test-suite (isolated temp SQLite DB)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

DASHBOARD_DIR = Path(__file__).resolve().parents[1]
if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))

from etf_dashboard import cache  # noqa: E402
from etf_dashboard.config import load_config  # noqa: E402
from etf_dashboard.db import Database  # noqa: E402
from etf_dashboard.seed import seed_database  # noqa: E402


@pytest.fixture(scope="session")
def seeded_db_url(tmp_path_factory) -> str:
    """One seeded SQLite database (30 business days) shared by the test session."""
    tmp = tmp_path_factory.mktemp("dashboard_db")
    url = f"sqlite:///{(tmp / 'dashboard.sqlite').as_posix()}"
    cfg = load_config(overrides={
        "database": {"url": url, "writer_url": ""},
        "kill_switch": {"enabled": False},
        "auth": {"enabled": False},
    })
    seed_database(cfg, db_url=url, days=30, mode="PAPER", reset=True, seed=30)
    return url


@pytest.fixture()
def cfg(seeded_db_url, monkeypatch):
    monkeypatch.setenv("DASHBOARD_AUTH_ENABLED", "false")
    monkeypatch.delenv("DASHBOARD_PASSWORD", raising=False)
    monkeypatch.delenv("DASHBOARD_PASSWORD_HASH", raising=False)
    monkeypatch.delenv("DASHBOARD_ACCESS_TOKEN", raising=False)
    cache.clear()
    cache.configure(0)
    return load_config(overrides={
        "database": {"url": seeded_db_url, "writer_url": ""},
        "kill_switch": {"enabled": False},
        "auth": {"enabled": False},
    })


@pytest.fixture()
def db(cfg):
    database = Database(cfg.database_url, read_only=True, timeout_seconds=10)
    database.starting_capital = cfg.starting_capital
    yield database
    database.close()
