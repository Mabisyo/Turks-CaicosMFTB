"""Tests for the Phase 3 ML pipeline: causal features, labels, models, walk-forward.

All data is deterministic synthetic data (no network, no real vendor files).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import etf_system.ml.models as models_mod
import etf_system.strategies.ml_strategy as ml_strategy_mod
from etf_system.ml import (
    ConstantModel,
    LightGBMModel,
    LogisticFallback,
    MLRunResult,
    NumpyMLPClassifier,
    RidgeFallback,
    build_labels,
    build_ml_features,
    build_sequence_matrix,
    fit_classifier,
    fit_regressor,
    permutation_importance,
    resolve_ml_config,
    run_ml_walk_forward,
    walk_forward_splits,
)
from etf_system.ml.features import (
    FUNDAMENTAL_COLUMNS,
    LEGACY_COLUMNS,
    MARKET_COLUMNS,
    ORDERBOOK_COLUMNS,
    PAIR_COLUMNS,
    TECHNICAL_COLUMNS,
    TIME_COLUMNS,
)
from etf_system.strategies import build_strategy
from etf_system.strategies._common import base_slippage_bps, commission_per_share, fallback_spread_bps


# --------------------------------------------------------------------- helpers
def _session_ts(n_days: int = 1, bars_per_day: int = 390, start_date: str = "2025-01-02") -> pd.DatetimeIndex:
    days = pd.bdate_range(start_date, periods=n_days)
    chunks = []
    for d in days:
        start = pd.Timestamp(f"{d.date()} 09:30", tz="America/New_York").tz_convert("UTC")
        chunks.append(pd.date_range(start, periods=bars_per_day, freq="1min", tz="UTC"))
    return pd.DatetimeIndex(np.concatenate([c.to_numpy() for c in chunks]))


def ml_frame(
    symbols: tuple[str, ...] = ("SPY", "QQQ", "XLF"),
    *,
    bars_per_day: int = 260,
    n_days: int = 1,
    seed: int = 7,
) -> pd.DataFrame:
    """Multi-symbol bar frame with a mild deterministic trend + oscillations."""
    ts = _session_ts(n_days, bars_per_day)
    n = len(ts)
    session_date = pd.Series(ts).dt.tz_convert("America/New_York").dt.date.to_numpy()
    mins = np.tile(np.arange(bars_per_day, dtype=float), n_days)
    frames = []
    for si, sym in enumerate(symbols):
        rng = np.random.default_rng(seed + si)
        drift = np.linspace(0.0, 0.02 + 0.005 * si, n)
        wave = 0.004 * np.sin(2.0 * np.pi * np.arange(n) / 35.0 + si)
        logp = drift + wave + np.cumsum(rng.normal(0.0, 0.0005, n))
        close = 100.0 * (1.0 + 0.5 * si) * np.exp(logp)
        volume = rng.lognormal(5.0, 0.35, n)
        frames.append(pd.DataFrame({
            "symbol": sym,
            "ts_utc": ts,
            "session_date": session_date,
            "open": close * (1.0 + rng.normal(0.0, 0.0002, n)),
            "high": close * 1.0012,
            "low": close * 0.9988,
            "close": close,
            "raw_close": close,
            "volume": volume,
            "vwap_session": pd.Series(close).rolling(20, min_periods=1).mean().to_numpy(),
            "spread_bps": np.full(n, 1.5),
            "book_imbalance": rng.normal(0.0, 0.25, n),
            "minutes_since_open": mins,
            "time_of_day": mins / float(bars_per_day),
        }))
    return pd.concat(frames, ignore_index=True).sort_values(["ts_utc", "symbol"]).reset_index(drop=True)


def small_ml_cfg(cfg, *, n_estimators: int = 20, num_leaves: int = 7, min_child_samples: int = 5):
    c = copy.deepcopy(cfg)
    c["ml"]["lightgbm"].update({
        "n_estimators": n_estimators, "num_leaves": num_leaves, "min_child_samples": min_child_samples,
        "n_jobs": 1,
    })
    return c


WF_PARAMS = {
    "min_train_bars": 80,
    "train_window_bars": 600,
    "test_window_bars": 60,
    "step_bars": 60,
    "embargo_bars": 5,
    "horizon_bars": 5,
}


# ----------------------------------------------------------------- config merge
def test_resolve_ml_config_precedence_and_overrides(cfg):
    original = copy.deepcopy(cfg)
    eff = resolve_ml_config(cfg, {
        "min_train_bars": 100, "test_window_bars": 50, "retrain_every_bars": 25,
        "horizon_bars": 7, "task": "regression", "random_seed": 9,
    })
    wf = eff["walk_forward"]
    assert wf["min_train_bars"] == 100 and wf["test_window_bars"] == 50 and wf["step_bars"] == 25
    assert eff["horizon_bars"] == 7 and eff["task"] == "regression" and eff["random_seed"] == 9
    assert eff["_strategy_params"]["min_train_bars"] == 100
    # input config is not mutated
    assert cfg == original
    assert cfg["ml"]["walk_forward"]["min_train_bars"] == 1500
    # defaults remain from ml.yaml when not overridden
    assert wf["embargo_bars"] == 30 and wf["train_window_bars"] == 6000

    # step_bars explicit override and strategy fallback when ml.yaml lacks the key
    eff2 = resolve_ml_config(cfg, {"step_bars": 17})
    assert eff2["walk_forward"]["step_bars"] == 17
    c2 = copy.deepcopy(cfg)
    c2["ml"] = {}
    c2["strategies"]["ml"].update({
        "min_train_bars": 123, "horizon_bars": 11, "retrain_every_bars": 33, "task": "regression",
    })
    eff3 = resolve_ml_config(c2, {})
    assert eff3["walk_forward"]["min_train_bars"] == 123
    assert eff3["walk_forward"]["step_bars"] == 33
    assert eff3["horizon_bars"] == 11 and eff3["task"] == "regression"
    # absent everywhere -> safe defaults
    eff4 = resolve_ml_config({}, {})
    wf4 = eff4["walk_forward"]
    assert wf4["min_train_bars"] == 1500 and wf4["test_window_bars"] == 390
    assert wf4["step_bars"] == 390 and wf4["purge_bars"] == 0
    assert eff4["task"] == "classification" and eff4["horizon_bars"] == 15


# ---------------------------------------------------------------- walk-forward
def test_walk_forward_splits_purge_embargo_rolling_and_expanding():
    splits = walk_forward_splits(
        300, min_train_bars=100, train_window_bars=60, test_window_bars=40, step_bars=40,
        embargo_bars=5, horizon_bars=10,
    )
    assert len(splits) == 5
    assert [s["fold"] for s in splits] == list(range(5))
    for i, s in enumerate(splits):
        t = 100 + 40 * i
        # purge = horizon + embargo = 15 -> label window never reaches the test fold
        assert s["purge_bars"] == 15
        assert s["train_hi"] == t - 15
        assert s["train_lo"] == max(0, t - 60)
        assert s["test_lo"] == t and s["test_hi"] == min(299, t + 39)
        assert s["train_hi"] < s["test_lo"]
        assert s["train_hi"] + 10 <= s["test_lo"] - 5  # purged by horizon and embargo
    assert splits[-1]["test_hi"] == 299

    # expanding window starts at 0; rolling window length is capped
    exp = walk_forward_splits(300, min_train_bars=100, train_window_bars=60, test_window_bars=40,
                              step_bars=40, embargo_bars=5, horizon_bars=10, expanding=True)
    assert all(s["train_lo"] == 0 for s in exp)
    assert exp[-1]["train_hi"] == 245
    assert all((s["train_hi"] - s["train_lo"] + 1) <= 60 - 15 + 1 for s in splits)

    # explicit purge_bars replaces the horizon+embargo rule
    custom = walk_forward_splits(200, min_train_bars=80, test_window_bars=30, step_bars=30,
                                 embargo_bars=99, horizon_bars=5, purge_bars=7)
    assert all(s["purge_bars"] == 7 and s["train_hi"] == s["test_lo"] - 7 for s in custom)
    assert custom[0]["train_lo"] == max(0, 80 - 6000)

    # a step smaller than the test window must not create overlapping test folds
    step_small = walk_forward_splits(300, min_train_bars=100, test_window_bars=40, step_bars=10,
                                     embargo_bars=5, horizon_bars=10)
    assert [s["test_lo"] for s in step_small] == [100, 140, 180, 220, 260]
    for a, b in zip(step_small, step_small[1:]):
        assert a["test_hi"] < b["test_lo"]

    # not enough history / no space for purge -> no folds
    assert walk_forward_splits(50, min_train_bars=100) == []
    assert walk_forward_splits(10, min_train_bars=1, horizon_bars=20, embargo_bars=0) == []
    # degenerate test window still yields valid folds
    tiny = walk_forward_splits(20, min_train_bars=5, test_window_bars=0, step_bars=0,
                               horizon_bars=1, embargo_bars=0)
    assert tiny and all(s["test_lo"] == s["test_hi"] for s in tiny)


# ------------------------------------------------------------- feature matrix
def test_build_ml_features_columns_flags_order_and_contract(cfg):
    frame = ml_frame(("SPY", "QQQ", "XLF"), bars_per_day=120)
    X = build_ml_features(frame, cfg)
    expected_all = (TECHNICAL_COLUMNS + ORDERBOOK_COLUMNS + TIME_COLUMNS + LEGACY_COLUMNS
                    + FUNDAMENTAL_COLUMNS + PAIR_COLUMNS + MARKET_COLUMNS)
    assert list(X.columns) == expected_all
    assert len(X) == len(frame) and X.index.equals(pd.RangeIndex(len(frame)))
    assert all(np.issubdtype(t, np.floating) for t in X.dtypes)
    # technical, legacy and time features are finite after per-symbol warm-up; missing fundamentals stay NaN
    warm = X.iloc[3 * 60:]
    for col in ("ret_1", "sma_20", "sma_50", "ema_12", "rsi_14", "macd", "macd_signal", "macd_hist",
                "bb_pctb", "bb_bandwidth", "vol_ratio", "vwap_dev_pct", "realized_vol_30",
                "px_sma20", "px_sma50", "sma_20_50", "range_pct", "log_volume", "vol_ma_20",
                "spread_bps", "book_imbalance", "time_of_day", "minutes_since_open",
                "legacy_score", "mkt_ret_1", "mkt_vol_30", "xs_mean_ret_1", "xs_disp_ret_1",
                "xs_mean_rvol"):
        assert np.isfinite(warm[col].to_numpy()).all(), col
    assert X["forward_pe"].isna().all() and X["pair_z"].isna().all()
    # basic sanity of individual features
    r0 = frame[frame["symbol"] == "SPY"].reset_index(drop=True)
    assert np.allclose(X.loc[X.index[frame["symbol"] == "SPY"], "ret_1"].iloc[1:],
                       np.log(r0["close"] / r0["close"].shift(1)).iloc[1:], rtol=1e-6, atol=1e-9)
    assert np.allclose(X.loc[X.index[frame["symbol"] == "SPY"], "log_volume"],
                       np.log1p(r0["volume"]), rtol=1e-9)

    # feature groups are selected by config flags alone, in canonical order
    c = copy.deepcopy(cfg)
    c["ml"]["features"] = {
        "technical": True, "orderbook": False, "time_of_day": False, "legacy_score": True,
        "fundamentals_context": False, "pair_zscore": False, "market_regime": False,
    }
    Xs = build_ml_features(frame, c)
    assert list(Xs.columns) == TECHNICAL_COLUMNS + LEGACY_COLUMNS
    X_none = build_ml_features(frame, {"ml": {"features": {k: False for k in (
        "technical", "orderbook", "time_of_day", "legacy_score", "fundamentals_context",
        "pair_zscore", "market_regime")}}})
    assert list(X_none.columns) == [] and len(X_none) == len(frame)

    # output rows follow the input row order even when the input is shuffled
    shuffled = frame.sample(frac=1.0, random_state=3).reset_index(drop=True)
    Xs2 = build_ml_features(shuffled, cfg)
    full = X.set_index([frame["symbol"].to_numpy(), pd.to_datetime(frame["ts_utc"], utc=True)])
    sh = full.reindex(pd.MultiIndex.from_arrays([
        shuffled["symbol"].to_numpy(), pd.to_datetime(shuffled["ts_utc"], utc=True),
    ])).to_numpy(dtype=float)
    assert np.allclose(Xs2.to_numpy(dtype=float), sh, equal_nan=True)


def test_build_ml_features_causal_prefix_and_future_corruption(cfg):
    frame = ml_frame(("SPY", "QQQ"), bars_per_day=160)
    full = build_ml_features(frame, cfg)
    cutoff = pd.Timestamp("2025-01-02 16:50", tz="UTC")  # 80th timestamp (09:30 + 80m)
    mask = pd.to_datetime(frame["ts_utc"], utc=True) <= cutoff
    part = build_ml_features(frame[mask].reset_index(drop=True), cfg)
    a = full.loc[mask].reset_index(drop=True)
    assert len(part) == len(a) and len(part) > 0
    assert np.allclose(a.to_numpy(dtype=float), part.to_numpy(dtype=float), equal_nan=True)

    # corrupting every future row must not change any feature at or before the cutoff
    corrupted = frame.copy()
    fut = pd.to_datetime(corrupted["ts_utc"], utc=True) > cutoff
    for col in ("open", "high", "low", "close", "raw_close", "volume", "spread_bps",
                "book_imbalance", "vwap_session"):
        corrupted.loc[fut, col] = corrupted.loc[fut, col] * 50.0 + 1234.0
    Xc = build_ml_features(corrupted, cfg)
    assert np.allclose(a.to_numpy(dtype=float), Xc.loc[mask].to_numpy(dtype=float), equal_nan=True)

    # fundamentals are only attached when present in the input frame
    f2 = frame.copy()
    f2["forward_pe"] = 21.5
    Xf = build_ml_features(f2, cfg)
    assert np.allclose(Xf["forward_pe"].to_numpy(), 21.5)

    # pair z-score feature is produced causally for a cointegrated pair
    rng = np.random.default_rng(11)
    ts = _session_ts(1, 220)
    n = len(ts)
    x = 500.0 * np.exp(np.cumsum(rng.normal(0.0, 0.00005, n)))
    spread = np.zeros(n)
    for i in range(1, n):
        spread[i] = 0.85 * spread[i - 1] + rng.normal(0.0, 0.35)
    y = x + spread
    base = ml_frame(("SPY",), bars_per_day=220)
    fr = pd.concat([base, base], ignore_index=True)
    fr["symbol"] = ["SPY"] * n + ["IVV"] * n
    fr["close"] = np.concatenate([y, x])
    fr["raw_close"] = fr["close"]
    fr = fr.sample(frac=1.0, random_state=5).reset_index(drop=True)
    c = copy.deepcopy(cfg)
    c["universe"] = {"pairs": [{"id": "P", "y": "SPY", "x": "IVV", "lookback_bars": 80}]}
    Xp = build_ml_features(fr, c)
    assert np.isfinite(Xp["pair_z"].to_numpy()).sum() > 20
    # causal on the pair feature as well
    cutoff_p = ts[120]
    mask_p = pd.to_datetime(fr["ts_utc"], utc=True) <= cutoff_p
    part_p = build_ml_features(fr[mask_p].reset_index(drop=True), c)
    assert np.allclose(Xp.loc[mask_p].reset_index(drop=True).to_numpy(dtype=float),
                       part_p.to_numpy(dtype=float), equal_nan=True)


# --------------------------------------------------------------------- labels
def test_build_labels_net_return_cost_model_and_session_boundary(cfg):
    ts = _session_ts(2, 25)
    n = len(ts)
    mins = np.tile(np.arange(25, dtype=float), 2)
    # 50 closes: deterministic oscillations plus mild drift so labels include both classes
    close = 100.0 * np.exp(0.003 * np.sin(np.arange(n) * 1.3) + 0.0002 * np.arange(n))
    frame = pd.DataFrame({
        "symbol": "SPY",
        "ts_utc": ts,
        "session_date": pd.Series(ts).dt.tz_convert("America/New_York").dt.date.to_numpy(),
        "open": close, "high": close * 1.001, "low": close * 0.999, "close": close,
        "raw_close": close, "volume": np.full(n, 1000.0),
        "spread_bps": np.full(n, 2.0), "minutes_since_open": mins, "time_of_day": mins / 390.0,
    })
    h = 5
    lab = build_labels(frame, cfg, horizon_bars=h, cost_buffer_bps=1.0, task="classification")
    assert list(lab.columns) == ["fwd_ret", "cost_bps", "net_fwd", "label", "label_valid"]
    comm = commission_per_share(cfg)
    slip = base_slippage_bps(cfg)
    exp_cost = (2.0 + 2.0 * slip + 2.0 * comm / close * 1e4 + 1.0) / 1e4
    valid = np.zeros(n, dtype=bool)
    for start in (0, 25):
        for i in range(start, start + 25 - h):
            valid[i] = True
            fwd = close[i + h] / close[i] - 1.0
            assert lab.loc[i, "fwd_ret"] == pytest.approx(fwd)
            assert lab.loc[i, "cost_bps"] == pytest.approx(exp_cost[i] * 1e4)
            assert lab.loc[i, "net_fwd"] == pytest.approx(fwd - exp_cost[i])
            assert lab.loc[i, "label"] == float(fwd - exp_cost[i] > 0.0)
    # rows whose forward horizon crosses a session boundary are never valid
    assert not lab.loc[20:24, "label_valid"].any()
    assert not lab.loc[25 + 20:25 + 24, "label_valid"].any()
    assert lab["label_valid"].to_numpy().tolist() == valid.tolist()
    assert np.isfinite(lab.loc[valid, "fwd_ret"]).all() and lab.loc[~valid, "fwd_ret"].isna().all()
    assert set(lab.loc[valid, "label"].unique()) == {0.0, 1.0}

    # missing quote falls back to the configured spread
    fb = fallback_spread_bps(cfg)
    no_spread = frame.drop(columns=["spread_bps"])
    lab_ns = build_labels(no_spread, cfg, horizon_bars=h, cost_buffer_bps=0.0)
    assert lab_ns.loc[0, "cost_bps"] == pytest.approx(fb + 2.0 * slip + 2.0 * comm / close[0] * 1e4)

    # regression: label equals net return; flat threshold invalidates tiny moves
    reg = build_labels(frame, cfg, horizon_bars=h, cost_buffer_bps=0.0, task="regression")
    assert np.allclose(reg.loc[valid, "label"], reg.loc[valid, "net_fwd"])
    flat = build_labels(frame, cfg, horizon_bars=h, cost_buffer_bps=0.0, task="regression",
                        flat_threshold_bps=1e9)
    assert not flat["label_valid"].any() and flat["label"].isna().all()
    flat_ok = build_labels(frame, cfg, horizon_bars=h, cost_buffer_bps=0.0, task="regression",
                           flat_threshold_bps=0.01)
    assert flat_ok["label_valid"].sum() == int((np.abs(reg["net_fwd"]) * 1e4 > 0.01).sum())

    # input row order is preserved for labels too
    shuffled = frame.sample(frac=1.0, random_state=2).reset_index(drop=True)
    lab_s = build_labels(shuffled, cfg, horizon_bars=h, cost_buffer_bps=1.0, task="classification")
    key = pd.to_datetime(shuffled["ts_utc"], utc=True)
    ref = lab.set_index(pd.to_datetime(frame["ts_utc"], utc=True)).reindex(key)
    assert np.allclose(ref["net_fwd"].to_numpy(dtype=float), lab_s["net_fwd"].to_numpy(dtype=float), equal_nan=True)
    assert ref["label_valid"].to_numpy().tolist() == lab_s["label_valid"].tolist()

    # empty input returns an empty typed frame
    assert build_labels(frame.iloc[:0], cfg).empty


def test_build_sequence_matrix_trailing_window_no_cross_symbol_lag():
    X = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]])
    symbols = np.array(["AAA", "AAA", "BBB", "BBB"])
    mat, names = build_sequence_matrix(X, symbols, ["a", "b"], 3)
    assert names == ["a_lag0", "b_lag0", "a_lag1", "b_lag1", "a_lag2", "b_lag2"]
    assert mat.shape == (4, 6)
    # lag 0 is the current row
    assert np.allclose(mat[:, :2], X)
    # AAA row 1 lag 1 = AAA row 0; lag 2 missing
    assert np.allclose(mat[1, 2:4], X[0]) and np.isnan(mat[1, 4:]).all()
    # BBB row 0 has no lag from AAA
    assert np.isnan(mat[2, 2:]).all()
    assert np.allclose(mat[3, 2:4], X[2]) and np.isnan(mat[3, 4:]).all()
    # seq_len 1 is the identity
    m1, n1 = build_sequence_matrix(X, symbols, ["a", "b"], 1)
    assert n1 == ["a_lag0", "b_lag0"] and np.allclose(m1, X)


# --------------------------------------------------------------------- models
def test_constant_and_fallback_models_fit_predict_importance_and_save(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    # single-class classifier -> Laplace-smoothed constant probability
    y1 = np.ones(30)
    m = fit_classifier(rng.normal(size=(30, 2)), y1, feature_names=["a", "b"])
    assert isinstance(m, ConstantModel) and m.model_kind == "constant" and not m.used_fallback
    assert m.value == pytest.approx((1.0 * 30 + 0.5) / 31.0)
    assert np.allclose(m.predict_score(np.zeros((4, 2))), m.value)
    assert m.importance() == {}
    p = m.save(tmp_path / "const")
    assert p.endswith(".json") and json.loads(open(p, encoding="utf-8").read())["type"] == "constant"
    m0 = fit_classifier(rng.normal(size=(5, 2)), np.zeros(5))
    assert isinstance(m0, ConstantModel) and m0.value == pytest.approx(0.5 / 6.0)

    # deterministic numpy fallbacks
    orig_lgb = models_mod._lgb
    monkeypatch.setattr(models_mod, "_lgb", None)
    X = rng.normal(size=(300, 3))
    y = (1.6 * X[:, 0] - 1.0 * X[:, 1] > 0.0).astype(float)
    X[:, 2] = np.nan  # missing column must be imputed causally from training stats only
    clf = fit_classifier(X, y, feature_names=["sig", "other", "missing"], seed=3)
    assert isinstance(clf, LogisticFallback) and clf.used_fallback and clf.model_kind == "logistic_fallback"
    p = clf.predict_score(X)
    assert p.shape == (300,) and (p >= 0.0).all() and (p <= 1.0).all()
    assert ((p >= 0.5).astype(float) == y).mean() > 0.95
    imp = clf.importance()
    assert set(imp) == {"sig", "other", "missing"} and sum(imp.values()) == pytest.approx(1.0)
    assert imp["sig"] > imp["other"] and imp["missing"] < 1e-9
    saved = clf.save(tmp_path / "logistic")
    assert saved.endswith(".json") and json.loads(open(saved, encoding="utf-8").read())["type"] == "logistic_fallback"
    # unseen NaN at predict time is imputed from training medians, never NaN score
    Xp = rng.normal(size=(5, 3))
    Xp[:, 2] = np.nan
    assert np.isfinite(clf.predict_score(Xp)).all()

    yr = 2.5 * X[:, 0] - 0.5 * X[:, 1] + 0.1
    reg = fit_regressor(X, yr, feature_names=["sig", "other", "missing"], seed=3)
    assert isinstance(reg, RidgeFallback) and reg.model_kind == "ridge_fallback"
    pr = reg.predict_score(X)
    assert pr.shape == (300,) and np.corrcoef(pr, yr)[0, 1] > 0.95
    ri = reg.importance()
    assert sum(ri.values()) == pytest.approx(1.0) and ri["sig"] > ri["other"]
    assert reg.save(tmp_path / "ridge").endswith(".json")
    # constant targets and empty input
    assert isinstance(fit_regressor(X, np.full(300, 3.0)), ConstantModel)
    assert fit_regressor(X, np.full(300, 3.0)).value == pytest.approx(3.0)
    assert fit_regressor(X[:0], np.array([])).value == 0.0

    # LightGBM wrappers (installed in this workspace; skipped otherwise)
    monkeypatch.setattr(models_mod, "_lgb", orig_lgb)
    if orig_lgb is not None:
        lgb_clf = fit_classifier(X, y, lgb_params={"n_estimators": 25, "num_leaves": 7, "min_child_samples": 5},
                                 feature_names=["sig", "other", "missing"], seed=3)
        assert isinstance(lgb_clf, LightGBMModel) and not lgb_clf.used_fallback
        pl = lgb_clf.predict_score(X)
        assert pl.shape == (300,) and (pl >= 0.0).all() and (pl <= 1.0).all()
        assert ((pl >= 0.5).astype(float) == y).mean() > 0.9
        imp_l = lgb_clf.importance()
        assert set(imp_l) == {"sig", "other", "missing"} and sum(imp_l.values()) == pytest.approx(1.0)
        assert imp_l["sig"] > imp_l["missing"]
        sp = lgb_clf.save(tmp_path / "lgbm_clf")
        assert sp.endswith(".txt") and (tmp_path / "lgbm_clf.txt").exists()

        lgb_reg = fit_regressor(X, yr, lgb_params={"n_estimators": 25, "num_leaves": 7, "min_child_samples": 5},
                                feature_names=["sig", "other", "missing"], seed=3)
        assert isinstance(lgb_reg, LightGBMModel) and lgb_reg.kind == "regression"
        p_reg = lgb_reg.predict_score(X)
        assert np.corrcoef(p_reg, yr)[0, 1] > 0.9
        assert lgb_reg.save(tmp_path / "lgbm_reg").endswith(".txt")


def test_numpy_mlp_sequence_model_and_permutation_importance(tmp_path):
    rng = np.random.default_rng(5)
    X = rng.normal(size=(160, 4))
    y = ((X[:, 0] + 0.5 * X[:, 1]) > 0.0).astype(float)
    model = fit_classifier(
        X, y, feature_names=["a", "b", "c", "d"], seed=7, use_sequence=True,
        sequence_cfg={"enabled": True, "hidden": 8, "epochs": 60, "learning_rate": 0.02, "l2": 0.001},
    )
    assert isinstance(model, NumpyMLPClassifier) and model.model_kind == "numpy_mlp"
    assert not isinstance(model, ConstantModel)
    p = model.predict_score(X)
    assert p.shape == (160,) and np.isfinite(p).all() and (p >= 0.0).all() and (p <= 1.0).all()
    assert ((p >= 0.5).astype(float) == y).mean() > 0.9
    imp = model.importance()
    assert set(imp) == {"a", "b", "c", "d"} and sum(imp.values()) == pytest.approx(1.0)
    assert imp["a"] > imp["b"] and imp["a"] > imp["d"]
    path = model.save(tmp_path / "mlp")
    assert path.endswith(".npz") and (tmp_path / "mlp.npz").exists()
    npz = np.load(path, allow_pickle=True)
    for k in ("W1", "b1", "W2", "b2", "med", "mean", "std", "feature_names"):
        assert k in npz
    assert npz["W1"].shape == (4, 8) and list(npz["feature_names"]) == ["a", "b", "c", "d"]
    # when use_sequence is requested but the sequence model is disabled -> tree/fallback path
    other = fit_classifier(X, y, feature_names=["a", "b", "c", "d"], seed=7, use_sequence=True,
                           sequence_cfg={"enabled": False})
    assert not isinstance(other, NumpyMLPClassifier)
    # single-class sequence data still returns the constant model
    single = fit_classifier(X, np.ones(len(X)), use_sequence=True,
                            sequence_cfg={"enabled": True, "hidden": 4, "epochs": 1})
    assert isinstance(single, ConstantModel)

    # permutation importance: informative column ranks above noise / missing
    Xi = rng.normal(size=(400, 4))
    Xi[:, 3] = np.nan
    yi = (1.8 * Xi[:, 0] - 1.2 * Xi[:, 1] > 0.0).astype(float)
    clf = fit_classifier(Xi, yi, feature_names=["sig", "sig2", "noise", "missing"], seed=1,
                         lgb_params={"n_estimators": 10, "num_leaves": 5, "min_child_samples": 5})
    perm = permutation_importance(clf, Xi, yi, ["sig", "sig2", "noise", "missing"],
                                  task="classification", repeats=2, seed=1, top_n=4)
    assert len(perm) == 4 and set(perm) == {"sig", "sig2", "noise", "missing"}
    # values are accuracy drops in error terms: shuffling an informative feature hurts (positive delta)
    assert list(perm)[0] in ("sig", "sig2")
    assert perm["sig"] > 0.05 and perm["sig"] > perm["noise"]
    # regression importance: MSE increase
    yr = 2.0 * Xi[:, 0] + 0.1
    reg = fit_regressor(Xi, yr, feature_names=["sig", "sig2", "noise", "missing"], seed=1,
                        lgb_params={"n_estimators": 10, "num_leaves": 5, "min_child_samples": 5})
    perm_r = permutation_importance(reg, Xi, yr, ["sig", "sig2", "noise", "missing"],
                                    task="regression", repeats=2, seed=1, top_n=4)
    assert len(perm_r) == 4 and list(perm_r)[0] == "sig"
    assert perm_r["sig"] > 0 and perm_r["sig"] > perm_r["noise"]
    assert permutation_importance(reg, Xi[:0], yr[:0], ["sig"], task="regression") == {}


# ------------------------------------------------------------- walk-forward run
def test_run_ml_walk_forward_classification_persistence_and_reports(cfg, warehouse, tmp_path):
    c = small_ml_cfg(cfg)
    frame = ml_frame(("SPY", "QQQ", "XLF"), bars_per_day=260)
    reports = tmp_path / "reports"
    run = run_ml_walk_forward(frame, c, WF_PARAMS, warehouse=warehouse, persist=True, reports_dir=reports)
    assert len(run.models) == 3 and len(run.folds) == 3
    assert [f["fold"] for f in run.folds] == [0, 1, 2]
    for f, sp in zip(run.folds, [
        {"train_lo": 0, "train_hi": 70, "test_lo": 80, "test_hi": 139},
        {"train_lo": 0, "train_hi": 130, "test_lo": 140, "test_hi": 199},
        {"train_lo": 0, "train_hi": 190, "test_lo": 200, "test_hi": 259},
    ]):
        assert not f.get("skipped")
        for k, v in sp.items():
            assert f[k] == v
        assert f["purge_bars"] == 10 and f["n_train"] == (sp["train_hi"] - sp["train_lo"] + 1) * 3
        assert f["n_test"] == 60 * 3
        # final fold includes 5 trailing timestamps whose forward labels are unrealized
        assert f["n_eval"] == (165 if f["fold"] == 2 else 180)
        assert 0.0 <= f["accuracy"] <= 1.0 and f["model_kind"] in ("lightgbm", "logistic_fallback", "constant")
        assert f["accuracy"] is not None and f["positive_rate_pred"] is not None
    assert run.metrics_db_count == 3

    pred = run.predictions
    assert len(pred) == len(frame)
    assert list(pred.columns) == ["symbol", "ts_utc", "pred", "fold"]
    assert set(pred["fold"].unique()) == {-1, 0, 1, 2}
    assert pred.loc[pred["fold"] == -1, "pred"].isna().all()
    scored = pred[pred["fold"] >= 0]
    assert len(scored) == 3 * 60 * 3
    assert np.isfinite(scored["pred"].to_numpy()).all()
    assert (scored["pred"] >= 0.0).all() and (scored["pred"] <= 1.0).all()

    # sorted layout: fold ids line up with the global timestamp grid, no fold overlap
    ts_u = sorted(pd.unique(pd.to_datetime(frame["ts_utc"], utc=True)))
    t_index = pd.DatetimeIndex(ts_u).get_indexer(pd.DatetimeIndex(scored["ts_utc"]))
    assert (t_index >= 80).all() and (t_index <= 259).all()
    # every symbol got a prediction at every test timestamp
    assert len(scored) == len(ts_u[80:]) * 3

    assert len(run.feature_names) == 35
    assert run.importance and len(run.importance) <= 15
    vals = list(run.importance.values())
    assert vals == sorted(vals, reverse=True) and all(np.isfinite(vals))
    assert set(run.permutation_importance) <= set(run.feature_names)
    assert run.params["ml"]["horizon_bars"] == 5 and run.params["strategy_params"]["min_train_bars"] == 80

    # artifacts + JSON report written
    assert run.report_path is not None and Path(run.report_path).exists()
    report = json.loads(Path(run.report_path).read_text(encoding="utf-8"))
    assert report["n_models"] == 3 and report["horizon_bars"] == 5 and len(report["folds"]) == 3
    assert len(report["features"]) == 35
    for rec in run.models:
        assert Path(rec["artifact_path"]).exists(), rec["artifact_path"]
        assert Path(rec["artifact_path"]).parent == reports / "ml_models"
        assert rec["model_id"].startswith("ML-")
        m = json.loads(rec["metrics_json"])
        assert {"accuracy", "n_train", "n_test", "model_kind", "used_fallback"} <= set(m)
        assert json.loads(rec["params_json"])["purge_bars"] == 10

    # ml_models SQL table holds the persisted records
    df = warehouse.sql.query_df("SELECT model_id, strategy, metrics_json, artifact_path FROM ml_models ORDER BY model_id")
    assert len(df) == 3 and set(df["strategy"]) == {"ml"}
    assert set(df["model_id"]) == {r["model_id"] for r in run.models}
    assert all(Path(p).exists() for p in df["artifact_path"])

    # persisting again without a warehouse / persist=False writes nothing new
    run2 = run_ml_walk_forward(frame, c, WF_PARAMS, warehouse=warehouse, persist=False)
    assert len(run2.models) == 3 and run2.metrics_db_count == 0
    df2 = warehouse.sql.query_df("SELECT COUNT(*) AS n FROM ml_models")
    assert int(df2["n"].iloc[0]) == 3


def test_run_ml_walk_forward_regression_and_sequence_model(cfg):
    c = small_ml_cfg(cfg)
    c["ml"]["task"] = "regression"
    frame = ml_frame(("SPY", "QQQ"), bars_per_day=180)
    params = {**WF_PARAMS, "test_window_bars": 50, "step_bars": 50}
    run = run_ml_walk_forward(frame, c, params, persist=False)
    assert len(run.models) == 2 and len(run.folds) == 2
    for f in run.folds:
        assert {"rmse", "mae", "mean_pred", "mean_actual", "ic", "model_kind"} <= set(f)
        assert f["rmse"] >= 0.0 and f["mae"] >= 0.0
    assert run.importance and len(run.importance) <= 15
    assert set(run.predictions["fold"].unique()) == {-1, 0, 1}
    scored = run.predictions[run.predictions["fold"] >= 0]
    assert np.isfinite(scored["pred"].to_numpy()).all() and len(scored) == 2 * 50 * 2
    assert np.unique(scored["pred"]).size > 1  # regression output, not probabilities

    # optional sequence model (numpy MLP) with lagged feature windows
    c2 = small_ml_cfg(cfg)
    c2["ml"]["features"] = {k: False for k in (
        "technical", "orderbook", "time_of_day", "legacy_score", "fundamentals_context",
        "pair_zscore", "market_regime")}
    c2["ml"]["features"].update({"technical": True, "time_of_day": True})
    c2["ml"]["sequence_model"].update({"enabled": True, "seq_len": 3, "hidden": 4, "epochs": 2,
                                       "learning_rate": 0.01, "l2": 0.001})
    params2 = {**params, "min_train_bars": 80}
    run2 = run_ml_walk_forward(frame, c2, params2, persist=False)
    assert len(run2.folds) == 2 and not any(f.get("skipped") for f in run2.folds)
    assert all(f["model_kind"] == "numpy_mlp" for f in run2.folds)
    assert len(run2.feature_names) == (len(TECHNICAL_COLUMNS) + len(TIME_COLUMNS)) * 3
    assert all(n.endswith(("_lag0", "_lag1", "_lag2")) for n in run2.feature_names)
    scored2 = run2.predictions[run2.predictions["fold"] >= 0]
    assert np.isfinite(scored2["pred"].to_numpy()).all()
    assert (scored2["pred"] >= 0.0).all() and (scored2["pred"] <= 1.0).all()


# ---------------------------------------------------------------- ML strategy
def _ml_signal_frame(symbol: str = "SPY", bars: int = 390) -> pd.DataFrame:
    ts = _session_ts(1, bars)
    rng = np.random.default_rng(3)
    close = 100.0 * np.exp(np.linspace(0.0, 0.01, bars) + np.cumsum(rng.normal(0.0, 0.0003, bars)))
    mins = np.arange(bars, dtype=float)
    return pd.DataFrame({
        "symbol": symbol, "ts_utc": ts,
        "session_date": pd.Series(ts).dt.tz_convert("America/New_York").dt.date.to_numpy(),
        "open": close, "high": close * 1.0008, "low": close * 0.9992, "close": close, "raw_close": close,
        "volume": rng.lognormal(5.0, 0.3, bars),
        "vwap_session": pd.Series(close).rolling(20, min_periods=1).mean().to_numpy(),
        "spread_bps": np.full(bars, 1.0), "book_imbalance": np.zeros(bars),
        "minutes_since_open": mins, "time_of_day": mins / 390.0,
    })


def _fake_ml_run(pred: np.ndarray, ts: pd.DatetimeIndex, symbol: str = "SPY", horizon: int = 5,
                 task: str = "classification") -> MLRunResult:
    fold = np.where(np.isfinite(pred), 0, -1).astype(int)
    preds = pd.DataFrame({
        "symbol": symbol, "ts_utc": ts,
        "pred": np.asarray(pred, dtype=float), "fold": fold,
    })
    return MLRunResult(
        predictions=preds, models=[{"model_id": "M0"}], importance={"ret_1": 0.5},
        feature_names=["ret_1"], folds=[], params={"ml": {"horizon_bars": horizon, "task": task}},
        report_path=None, metrics_db_count=0,
    )


def test_ml_strategy_state_machine_gates_short_and_session_flatten(cfg, monkeypatch):
    frame = _ml_signal_frame("SPY", 390)
    ts = pd.DatetimeIndex(pd.to_datetime(frame["ts_utc"], utc=True))
    bars = len(frame)
    pred = np.full(bars, 0.5)
    pred[:15] = np.nan                    # warm-up: no model yet
    pred[15:19] = [0.70, 0.70, 0.70, 0.40]  # long entry at 15, exit_signal at 18
    pred[19:23] = 0.70                    # long 19, max_hold=3 -> exit at 22
    pred[25:29] = [0.10, 0.10, 0.10, 0.60]  # short entry at 25, cover at 28
    pred[29:33] = 0.10                    # short 29, max_hold exit at 32
    pred[40] = 0.70                       # wide spread -> blocked
    pred[41] = 0.70                       # missing quote -> blocked
    frame.loc[40, "spread_bps"] = 50.0
    frame.loc[41, "spread_bps"] = np.nan
    pred[42:45] = [0.70, 0.70, np.nan]     # entry 42, exit_no_data at 44
    pred[377:390] = 0.70                  # entry 377, flattened at session close window (>=380)

    monkeypatch.setattr(ml_strategy_mod, "run_ml_walk_forward",
                        lambda *a, **k: _fake_ml_run(pred, ts))
    st = build_strategy("ml", cfg, params={"allow_short": True, "max_position_shares": 75,
                                           "max_hold_bars": 3, "entry_prob_threshold": 0.58,
                                           "exit_prob_threshold": 0.45, "max_spread_bps": 5.0})
    sig = st.generate(frame)
    assert len(sig) == bars
    assert list(sig["ts_utc"]) == list(frame["ts_utc"])
    assert (sig["horizon_bars"] == 5).all()
    assert set(sig["action"]) <= {"BUY", "SELL", "HOLD"}
    assert (sig["target_qty"].abs() <= 75.0).all()

    # warmup rows have no model and stay flat
    assert (sig["_fold"].iloc[:15] == -1).all() and sig["_state"].iloc[:15].eq("warmup_no_model").all()
    assert (sig["target_qty"].iloc[:15] == 0.0).all()

    # long entry / exit
    assert sig.loc[15, "action"] == "BUY" and sig.loc[15, "target_qty"] == 75.0
    assert sig.loc[15, "reason"].startswith("enter_long") and "fold=0" in sig.loc[15, "reason"]
    assert sig.loc[15, "strength"] == pytest.approx(0.4)
    assert sig.loc[16, "target_qty"] == 75.0 and sig.loc[17, "target_qty"] == 75.0
    assert sig.loc[18, "action"] == "SELL" and sig.loc[18, "target_qty"] == 0.0
    assert sig.loc[18, "_state"] == "exit_signal" and sig.loc[18, "reason"].startswith("exit_signal p=0.400")
    # max hold exit
    assert sig.loc[19, "target_qty"] == 75.0 and sig.loc[22, "_state"] == "exit_max_hold"
    assert sig.loc[22, "target_qty"] == 0.0 and sig.loc[21, "target_qty"] == 75.0
    # short entry / cover
    assert sig.loc[25, "action"] == "SELL" and sig.loc[25, "target_qty"] == -75.0
    assert sig.loc[25, "_state"] == "enter_short"
    assert sig.loc[28, "action"] == "BUY" and sig.loc[28, "target_qty"] == 0.0
    assert sig.loc[28, "_state"] == "exit_signal"
    assert sig.loc[32, "_state"] == "exit_max_hold" and sig.loc[32, "target_qty"] == 0.0
    # quote gates
    assert sig.loc[40, "_state"].startswith("blocked:") and "spread=50.0>5" in sig.loc[40, "reason"]
    assert sig.loc[40, "target_qty"] == 0.0
    assert sig.loc[41, "_state"].startswith("blocked:") and "no_quote" in sig.loc[41, "reason"]
    # missing prediction while held exits on data loss
    assert sig.loc[42, "_state"] == "enter_long" and sig.loc[42, "target_qty"] == 75.0
    assert sig.loc[44, "_state"] == "exit_no_data" and sig.loc[44, "target_qty"] == 0.0
    # session flatten in the final 10 minutes, no re-entry inside the flatten window
    assert sig.loc[377, "_state"] == "enter_long" and sig.loc[377, "target_qty"] == 75.0
    assert sig.loc[379, "target_qty"] == 75.0
    assert sig.loc[380, "_state"] == "exit_session_close" and sig.loc[380, "target_qty"] == 0.0
    assert (sig["target_qty"].iloc[380:] == 0.0).all()
    assert sig["_state"].iloc[381:].str.startswith("blocked:").all()
    assert st.last_diagnostics_["entries"] == 6 and st.last_diagnostics_["exits"] == 6
    assert st.last_diagnostics_["task"] == "classification"
    assert st.last_diagnostics_["top_features"] == [("ret_1", 0.5)]

    # long-only mode blocks the short entry
    st_l = build_strategy("ml", cfg, params={"allow_short": False, "max_position_shares": 75,
                                             "max_hold_bars": 3, "entry_prob_threshold": 0.58})
    sig_l = st_l.generate(frame)
    assert (sig_l["target_qty"] >= 0.0).all()
    assert not sig_l["_state"].eq("enter_short").any()
    assert sig_l.loc[25, "_state"].startswith("blocked:") and "short_disabled" in sig_l.loc[25, "reason"]

    # explicit task override switches the strategy to regression thresholds
    pred_reg = np.full(bars, 0.0)
    pred_reg[:15] = np.nan
    pred_reg[15:20] = [0.005, 0.005, 0.005, 0.001, 0.001]  # enter long (>=30bps), exit (<=0bps? no) ...
    pred_reg[15:23] = [0.005, 0.005, 0.005, -0.0001, 0.005, 0.005, 0.005, 0.005]
    pred_reg[30:35] = [-0.004, -0.004, -0.004, 0.0001, -0.004]
    monkeypatch.setattr(ml_strategy_mod, "run_ml_walk_forward",
                        lambda *a, **k: _fake_ml_run(pred_reg, ts, task="regression"))
    st_r = build_strategy("ml", cfg, params={"task": "regression", "allow_short": True,
                                             "entry_return_bps": 30.0, "exit_return_bps": 0.0,
                                             "max_position_shares": 50, "max_hold_bars": 20})
    sig_r = st_r.generate(frame)
    assert st_r.last_diagnostics_["task"] == "regression"
    assert sig_r.loc[15, "_state"] == "enter_long" and sig_r.loc[15, "target_qty"] == 50.0
    assert "exp_ret=+50.00bps" in sig_r.loc[15, "reason"]
    assert sig_r.loc[18, "_state"] == "exit_signal" and sig_r.loc[18, "target_qty"] == 0.0
    assert sig_r.loc[30, "_state"] == "enter_short" and sig_r.loc[30, "target_qty"] == -50.0
    assert sig_r.loc[33, "action"] == "BUY" and sig_r.loc[33, "target_qty"] == 0.0
    assert sig_r["_prob"].isna().all()


def test_ml_strategy_integration_persists_models_and_trades(cfg, warehouse, tmp_path):
    c = small_ml_cfg(cfg)
    frame = ml_frame(("SPY", "QQQ", "XLF"), bars_per_day=260)
    params = {**WF_PARAMS, "allow_short": False, "entry_prob_threshold": 0.0,
              "exit_prob_threshold": 0.0, "max_hold_bars": 6, "max_position_shares": 25,
              "open_skip_minutes": 0.0}
    st = build_strategy("ml", c, params=params)
    reports = tmp_path / "ml_reports"
    sig = st.generate(frame, context={"warehouse": warehouse, "reports_dir": reports})
    assert len(sig) == len(frame)
    assert len(st.models_) == 3 and len(st.folds_) == 3 and len(st.feature_names_) == 35
    assert st.ml_report_path_ is not None and Path(st.ml_report_path_).exists()
    assert st.importance_
    assert st.last_diagnostics_["n_models"] == 3 and st.last_diagnostics_["entries"] > 0
    assert st.last_diagnostics_["exits"] > 0
    assert set(sig["_fold"].unique()) >= {-1, 0, 1, 2}
    # predictions only exist inside test folds; warmup rows stay flat without a model
    assert (sig.loc[sig["_fold"] == -1, "target_qty"] == 0.0).all()
    assert (sig.loc[sig["_fold"] == -1, "_state"] == "warmup_no_model").all()
    assert (sig.loc[sig["_fold"] >= 0, "action"] != "HOLD").any()
    assert (sig["target_qty"].abs() <= 25.0).all() and (sig["target_qty"] >= 0.0).all()
    # entries/exits use the configured hard max holding period (positions close on schedule)
    assert (sig["_state"] == "exit_max_hold").any()
    df = warehouse.sql.query_df("SELECT COUNT(*) AS n FROM ml_models")
    assert int(df["n"].iloc[0]) == 3
    assert (reports / "ml_models").exists() and len(list((reports / "ml_models").glob("ML-*"))) >= 3

    # persist_ml=False disables persistence even when a warehouse is in context
    st2 = build_strategy("ml", c, params=params)
    sig2 = st2.generate(frame, context={"warehouse": warehouse, "persist_ml": False,
                                        "reports_dir": tmp_path / "ml_reports_off"})
    assert len(st2.models_) == 3
    df2 = warehouse.sql.query_df("SELECT COUNT(*) AS n FROM ml_models")
    assert int(df2["n"].iloc[0]) == 3  # no new rows
    assert not (tmp_path / "ml_reports_off" / "ml_models").exists()
    # deterministic state machine outputs independent of persistence
    assert sig["target_qty"].tolist() == sig2["target_qty"].tolist()
