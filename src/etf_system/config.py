"""Configuration loading, layered YAML merging and secret lookup.

Config files live in ``configs/``. ``load_config("paper")`` loads
``base.yaml``, then ``universe.yaml``, ``costs.yaml``, ``risk.yaml``,
``strategies.yaml``, ``ml.yaml``, ``monitoring.yaml`` and finally the named
file (e.g. ``paper.yaml``) so a mode file only overrides what it needs.
Environment variables of the form ``ETF_<SECTION>__<KEY>`` can override
scalars. Secrets are read from environment variables only and never stored in
YAML.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Mapping

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"

_BASE_LAYERS = ("base", "universe", "costs", "risk", "strategies", "ml", "monitoring")


class ConfigError(RuntimeError):
    """Raised for invalid or missing configuration."""


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into ``base`` without mutating inputs."""
    out: dict[str, Any] = copy.deepcopy(dict(base))
    for k, v in override.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), Mapping):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigError(f"config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"config file must contain a mapping: {path}")
    return data


def _apply_env_overrides(cfg: dict[str, Any]) -> dict[str, Any]:
    """Apply ``ETF_SECTION__KEY=value`` (or nested ``A__B__C``) overrides."""
    out = copy.deepcopy(cfg)
    for name, raw in os.environ.items():
        if not name.startswith("ETF_") or "__" not in name:
            continue
        path = [p.lower() for p in name[len("ETF_"):].split("__")]
        node: Any = out
        for key in path[:-1]:
            if not isinstance(node, dict):
                node = None
                break
            node = node.setdefault(key, {})
        if not isinstance(node, dict):
            continue
        node[path[-1]] = yaml.safe_load(raw)
    return out


def load_config(mode_file: str | None = None, *, layers: tuple[str, ...] | None = None,
                config_dir: Path | None = None, apply_env: bool = True) -> dict[str, Any]:
    """Load layered configuration.

    Parameters
    ----------
    mode_file:
        Optional final layer such as ``"paper"``, ``"live"`` or a path to a
        YAML file (absolute, or relative to ``config_dir``).
    layers:
        Override the default layer order for tests or specialised runs.
    """
    cdir = config_dir or CONFIG_DIR
    cfg: dict[str, Any] = {}
    for layer in (layers if layers is not None else _BASE_LAYERS):
        cfg = deep_merge(cfg, load_yaml(cdir / f"{layer}.yaml"))
    if mode_file:
        p = Path(mode_file)
        if not p.suffix:
            p = cdir / f"{mode_file}.yaml"
        elif not p.is_absolute():
            candidate = cdir / p
            p = candidate if candidate.exists() else p
        cfg = deep_merge(cfg, load_yaml(p))
    if apply_env:
        cfg = _apply_env_overrides(cfg)
    cfg.setdefault("_meta", {})["config_dir"] = str(cdir)
    return cfg


def resolve_path(cfg: Mapping[str, Any], key_path: str, default: str | None = None) -> Path:
    """Resolve a dotted key from ``cfg['paths']`` relative to the project root."""
    node: Any = cfg
    for part in key_path.split("."):
        if not isinstance(node, Mapping) or part not in node:
            if default is not None:
                candidate = default
                break
            raise ConfigError(f"missing config key: {key_path}")
        node = node[part]
    else:
        candidate = str(node)
    p = Path(os.path.expandvars(os.path.expanduser(candidate)))
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def get_path(cfg: Mapping[str, Any], name: str) -> Path:
    """Return a configured path (``paths.<name>``) resolved to an absolute Path."""
    paths = cfg.get("paths", {})
    defaults = {
        "data_dir": "data",
        "parquet_dir": "data/parquet",
        "warehouse": "data/warehouse.duckdb",
        "reports_dir": "reports",
        "state_dir": "data/state",
        "migrations_dir": "sql/migrations",
        "raw_dir": "data/raw",
    }
    raw = paths.get(name, defaults.get(name))
    if raw is None:
        raise ConfigError(f"unknown path key: {name}")
    env_override = os.environ.get(f"ETF_{name.upper()}_DIR")
    if env_override and name not in ("warehouse",):
        raw = env_override
    if env_override and name == "warehouse":
        raw = env_override
    p = Path(os.path.expandvars(os.path.expanduser(str(raw))))
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def get_secret(name: str, default: str | None = None, required: bool = False) -> str | None:
    """Read a secret from the environment (never from YAML).

    Raises :class:`ConfigError` when ``required`` and the variable is unset.
    """
    value = os.environ.get(name, default)
    if required and not value:
        raise ConfigError(f"missing required environment variable/secret: {name}")
    return value


def has_secret(name: str) -> bool:
    return bool(os.environ.get(name))
