"""Dashboard configuration: YAML + .env / environment variables.

Secrets are only ever read from environment variables (or a local, git-ignored
``dashboard/.env``). ``config.yaml`` holds non-secret defaults and may reference
environment variables with ``${VAR}`` or ``${VAR:-default}``.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

DASHBOARD_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = DASHBOARD_DIR / "config.yaml"

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def parse_env_file(path: Path) -> dict[str, str]:
    """Parse a simple ``KEY=VALUE`` .env file (no shell expansion)."""
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if key:
            out[key] = value
    return out


def load_env(dashboard_dir: Path | None = None) -> None:
    """Load ``dashboard/.env`` into ``os.environ`` without overriding real env vars."""
    ddir = dashboard_dir or DASHBOARD_DIR
    values = parse_env_file(ddir / ".env")
    for key, value in values.items():
        os.environ.setdefault(key, value)


def _expand(value: Any) -> Any:
    if isinstance(value, str):
        def repl(match: re.Match[str]) -> str:
            name, default = match.group(1), match.group(2)
            found = os.environ.get(name)
            if found is not None and found != "":
                return found
            return default or ""
        return _ENV_PATTERN.sub(repl, value)
    if isinstance(value, Mapping):
        return {k: _expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v) for v in value]
    return value


def _flag(value: Any, default: bool) -> bool:
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class DashboardConfig:
    raw: dict[str, Any]
    dashboard_dir: Path
    database_url: str
    writer_url: str
    query_timeout_seconds: int
    cache_ttl_seconds: int
    read_only: bool
    title: str
    default_theme: str
    refresh_seconds: int
    market_hours_only: bool
    market_open: str
    market_close: str
    timezone: str
    default_range_days: int
    currency: str
    starting_capital: float
    stale_heartbeat_seconds: int
    decay_watch_pct: float
    decay_alert_pct: float
    auth_enabled: bool
    auth_session_minutes: int
    kill_switch_enabled: bool
    kill_switch_confirm_phrase: str

    # -- helpers ---------------------------------------------------------------
    def section(self, name: str) -> dict[str, Any]:
        return dict(self.raw.get(name, {}) or {})

    @property
    def masked_database_url(self) -> str:
        return mask_url(self.database_url)


def mask_url(url: str) -> str:
    """Hide credentials in a database URL before displaying it in errors/logs."""
    return re.sub(r"://([^:/@]+):([^@]*)@", r"://\1:***@", str(url))


def load_config(path: str | Path | None = None, *, load_dotenv_file: bool = True,
                overrides: Mapping[str, Any] | None = None) -> DashboardConfig:
    """Load YAML config, apply .env, environment expansion and optional overrides."""
    if load_dotenv_file:
        load_env(DASHBOARD_DIR)
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh) or {}

    # Direct environment overrides (environment wins over YAML).
    app = raw.setdefault("app", {})
    auth = raw.setdefault("auth", {})
    db = raw.setdefault("database", {})
    ks = raw.setdefault("kill_switch", {})
    if os.environ.get("DASHBOARD_REFRESH_SECONDS"):
        app["refresh_seconds"] = os.environ["DASHBOARD_REFRESH_SECONDS"]
    if os.environ.get("DASHBOARD_AUTH_ENABLED"):
        auth["enabled"] = os.environ["DASHBOARD_AUTH_ENABLED"]
    if os.environ.get("DASHBOARD_KILL_SWITCH_ENABLED"):
        ks["enabled"] = os.environ["DASHBOARD_KILL_SWITCH_ENABLED"]
    if os.environ.get("DASHBOARD_CACHE_TTL_SECONDS"):
        db["cache_ttl_seconds"] = os.environ["DASHBOARD_CACHE_TTL_SECONDS"]

    if overrides:
        raw = _deep_merge(raw, dict(overrides))

    raw = _expand(raw)
    app = raw.get("app", {}) or {}
    db = raw.get("database", {}) or {}
    auth = raw.get("auth", {}) or {}
    ks = raw.get("kill_switch", {}) or {}

    theme = str(app.get("default_theme", "dark")).lower()
    if theme not in {"dark", "light"}:
        theme = "dark"
    refresh = min(30, max(10, _int(app.get("refresh_seconds"), 15)))

    return DashboardConfig(
        raw=raw,
        dashboard_dir=DASHBOARD_DIR,
        database_url=str(db.get("url") or "sqlite:///data/dashboard.sqlite"),
        writer_url=str(db.get("writer_url") or ""),
        query_timeout_seconds=max(1, _int(db.get("query_timeout_seconds"), 15)),
        cache_ttl_seconds=max(0, _int(db.get("cache_ttl_seconds"), 10)),
        read_only=_flag(db.get("read_only"), True),
        title=str(app.get("title", "ETF Trading Monitor")),
        default_theme=theme,
        refresh_seconds=refresh,
        market_hours_only=_flag(app.get("market_hours_only"), True),
        market_open=str(app.get("market_open", "09:30")),
        market_close=str(app.get("market_close", "16:00")),
        timezone=str(app.get("timezone", "America/New_York")),
        default_range_days=max(1, _int(app.get("default_range_days"), 30)),
        currency=str(app.get("currency", "$")),
        starting_capital=max(1.0, _float(app.get("starting_capital"), 100000.0)),
        stale_heartbeat_seconds=max(10, _int(app.get("stale_heartbeat_seconds"), 300)),
        decay_watch_pct=max(0.0, _float(app.get("decay_watch_pct"), 0.01)),
        decay_alert_pct=max(0.0, _float(app.get("decay_alert_pct"), 0.025)),
        auth_enabled=_flag(auth.get("enabled"), True),
        auth_session_minutes=max(1, _int(auth.get("session_minutes"), 480)),
        kill_switch_enabled=_flag(ks.get("enabled"), False),
        kill_switch_confirm_phrase=str(ks.get("confirm_phrase", "TRIP KILL SWITCH")),
    )


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out
