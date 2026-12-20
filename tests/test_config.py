"""Configuration loading, merging and secret-handling tests."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from etf_system.config import (
    ConfigError,
    PROJECT_ROOT,
    deep_merge,
    get_path,
    get_secret,
    has_secret,
    load_config,
    load_yaml,
)


def test_base_layers_loaded():
    cfg = load_config(apply_env=False)
    for key in ("project", "paths", "session", "data", "universe", "costs", "risk",
                "strategies", "ml", "monitoring", "execution"):
        assert key in cfg, key
    assert cfg["session"]["timezone"] == "America/New_York"
    assert cfg["costs"]["impact"]["model"] == "square_root"
    assert cfg["risk"]["account"]["allow_short_selling"] is False
    assert cfg["risk"]["account"]["cash_account"] is True
    assert cfg["risk"]["loss_limits"]["halt_until_manual_reset"] is True
    assert cfg["strategies"]["legacy"]["enabled"] is True
    assert cfg["ml"]["walk_forward"]["embargo_bars"] > 0


def test_mode_overrides():
    paper = load_config("paper", apply_env=False)
    assert paper["mode"] == "PAPER"
    assert paper["paper"]["gate"]["min_trading_days"] == 30
    assert paper["paper"]["gate"]["require_live_data"] is True

    live = load_config("live", apply_env=False)
    assert live["mode"] == "LIVE"
    # LIVE must be explicitly opted into; both flags default off.
    assert live["live"]["enabled"] is False
    assert live["live"]["acknowledge_risk"] is False
    # Starter size stays tiny.
    ss = live["live"]["starter_size"]
    assert ss["enabled"] is True
    assert ss["max_order_shares"] <= 1
    assert ss["max_gross_exposure"] <= 5000

    bt = load_config("backtest", apply_env=False)
    assert bt["mode"] == "BACKTEST"
    assert bt["backtest"]["cash_account"] is True
    # Mode files are merges, not replacements: base risk limits survive.
    assert bt["risk"]["limits"]["max_order_shares"] == 500


def test_deep_merge_is_non_mutating():
    a = {"x": {"y": 1, "z": [1, 2]}, "keep": True}
    b = {"x": {"y": 2, "w": 3}}
    out = deep_merge(a, b)
    assert out == {"x": {"y": 2, "z": [1, 2], "w": 3}, "keep": True}
    assert a == {"x": {"y": 1, "z": [1, 2]}, "keep": True}
    # Lists are replaced, not concatenated.
    assert deep_merge({"l": [1, 2]}, {"l": [3]}) == {"l": [3]}


def test_custom_config_dir_and_layers(tmp_path):
    (tmp_path / "base.yaml").write_text(yaml.safe_dump({"a": {"b": 1, "c": 2}, "mode": "X"}), encoding="utf-8")
    (tmp_path / "extra.yaml").write_text(yaml.safe_dump({"a": {"c": 3}, "d": [1]}), encoding="utf-8")
    (tmp_path / "mode.yaml").write_text(yaml.safe_dump({"mode": "Y", "a": {"b": 10}}), encoding="utf-8")
    cfg = load_config("mode", layers=("base", "extra"), config_dir=tmp_path, apply_env=False)
    assert cfg["a"] == {"b": 10, "c": 3}
    assert cfg["d"] == [1]
    assert cfg["mode"] == "Y"
    assert cfg["_meta"]["config_dir"] == str(tmp_path)
    # Absolute path to a mode file also works.
    cfg2 = load_config(str(tmp_path / "mode.yaml"), layers=("base",), config_dir=tmp_path, apply_env=False)
    assert cfg2["mode"] == "Y"
    # Missing layer raises a clear error.
    with pytest.raises(ConfigError):
        load_config(layers=("does_not_exist",), config_dir=tmp_path, apply_env=False)


def test_bad_yaml_raises(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("- just\n- a list\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_yaml(p)
    with pytest.raises(ConfigError):
        load_yaml(tmp_path / "missing.yaml")


def test_env_overrides(monkeypatch):
    monkeypatch.setenv("ETF_RISK__LIMITS__MAX_ORDER_SHARES", "123")
    monkeypatch.setenv("ETF_DATA__SOURCE", "csv")
    monkeypatch.setenv("UNRELATED_VAR", "ignored")
    cfg = load_config(apply_env=True)
    assert cfg["risk"]["limits"]["max_order_shares"] == 123
    assert cfg["data"]["source"] == "csv"
    # The on-disk config is untouched.
    assert load_config(apply_env=False)["risk"]["limits"]["max_order_shares"] == 500


def test_paths_resolution(cfg, tmp_path):
    assert get_path(cfg, "warehouse") == Path(cfg["paths"]["warehouse"])
    assert get_path(cfg, "reports_dir") == tmp_path / "reports"
    # Default project paths resolve under the project root.
    base = load_config(apply_env=False)
    assert get_path(base, "migrations_dir") == PROJECT_ROOT / "sql" / "migrations"
    # Unknown path key without default raises.
    with pytest.raises(ConfigError):
        get_path(cfg, "nonexistent")
    with pytest.raises(ConfigError):
        get_path({"paths": {}}, "nonexistent")


def test_secrets_from_env_only(monkeypatch):
    monkeypatch.delenv("APCA_API_KEY_ID", raising=False)
    monkeypatch.delenv("SOME_REQUIRED_SECRET", raising=False)
    assert get_secret("APCA_API_KEY_ID") is None
    assert get_secret("APCA_API_KEY_ID", default="fallback") == "fallback"
    assert not has_secret("SOME_REQUIRED_SECRET")
    with pytest.raises(ConfigError, match="SOME_REQUIRED_SECRET"):
        get_secret("SOME_REQUIRED_SECRET", required=True)
    monkeypatch.setenv("SOME_REQUIRED_SECRET", "s3cr3t")
    assert has_secret("SOME_REQUIRED_SECRET")
    assert get_secret("SOME_REQUIRED_SECRET", required=True) == "s3cr3t"
    # No secrets are stored in any YAML config file.
    for f in (PROJECT_ROOT / "configs").glob("*.yaml"):
        text = f.read_text(encoding="utf-8")
        assert "APCA_API_SECRET_KEY" not in text.replace("APCA_API_SECRET_KEY\"", "")
        assert "password:" not in text.lower()
