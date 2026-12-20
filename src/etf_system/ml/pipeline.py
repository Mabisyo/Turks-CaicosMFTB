"""Walk-forward ML pipeline: causal features, purged/embargoed CV, persistence.

The timeline clock is the sorted set of unique bar timestamps.  For every test
fold starting at global bar index ``test_start``:

* training uses timestamps in ``[test_start - train_window, test_start - purge]``
  (or ``[0, test_start - purge]`` when expanding);
* ``purge = purge_bars if purge_bars > 0 else horizon_bars + embargo_bars``
  ensures no training label (which uses ``horizon_bars`` forward bars) can
  overlap the embargoed region or the test fold;
* the model is fit only on rows whose label is fully realized before the test
  fold, predicts the fold's timestamps, and is retrained every ``step_bars``.

Nothing from the test fold (or later) enters feature scaling, imputation,
training, column selection or model selection.  All feature columns are
selected from configuration flags alone.
"""

from __future__ import annotations

import copy
import json
import uuid
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from ..config import get_path
from ..data.store import utc_now
from .features import build_labels, build_ml_features
from .models import fit_classifier, fit_regressor, permutation_importance


def _rankdata(values: np.ndarray) -> np.ndarray:
    """Average ranks (1-based), matching ``scipy.stats.rankdata`` tie handling."""
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    ranks[order] = np.arange(1, len(values) + 1, dtype=float)
    sorted_vals = values[order]
    i = 0
    while i < len(values):
        j = i + 1
        while j < len(values) and sorted_vals[j] == sorted_vals[i]:
            j += 1
        if j - i > 1:
            ranks[order[i:j]] = (i + 1 + j) / 2.0
        i = j
    return ranks


def roc_auc_score(y_true, scores) -> float | None:
    """Rank-based ROC AUC with tie handling (no scikit-learn dependency)."""
    y = np.asarray(y_true, dtype=float)
    s = np.asarray(scores, dtype=float)
    mask = np.isfinite(y) & np.isfinite(s)
    y, s = y[mask], s[mask]
    pos = y == 1.0
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = _rankdata(s)
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


@dataclass
class MLRunResult:
    predictions: pd.DataFrame
    models: list[dict[str, Any]] = field(default_factory=list)
    importance: dict[str, float] = field(default_factory=dict)
    permutation_importance: dict[str, float] = field(default_factory=dict)
    feature_names: list[str] = field(default_factory=list)
    folds: list[dict[str, Any]] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)
    report_path: str | None = None
    metrics_db_count: int = 0


# ---------------------------------------------------------------------- config
def resolve_ml_config(cfg: Mapping[str, Any] | None, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Merge ``ml.yaml`` with explicit per-run overrides.

    ``configs/ml.yaml`` is the canonical source for the ML pipeline (task,
    horizon, walk-forward windows, LightGBM hyper-parameters, sequence model
    and importance settings).  Values duplicated under ``strategies.ml`` are
    only used as fallbacks when the key is absent from ``ml.yaml``; explicit
    per-run parameters (e.g. ``build_strategy("ml", cfg, params={...})``) win
    over both.
    """
    cfg = cfg or {}
    base = copy.deepcopy(dict(cfg.get("ml") or {}))
    strat = dict(((cfg.get("strategies") or {}).get("ml") or {}))
    overrides = dict(params or {})
    wf = base.setdefault("walk_forward", {})
    for k in ("min_train_bars", "train_window_bars", "test_window_bars", "purge_bars", "embargo_bars"):
        if overrides.get(k) is not None:
            wf[k] = overrides[k]
        elif wf.get(k) is None and strat.get(k) is not None:
            wf[k] = strat[k]
    if overrides.get("retrain_every_bars") is not None:
        wf["step_bars"] = overrides["retrain_every_bars"]
    elif overrides.get("step_bars") is not None:
        wf["step_bars"] = overrides["step_bars"]
    elif wf.get("step_bars") is None and strat.get("retrain_every_bars") is not None:
        wf["step_bars"] = strat["retrain_every_bars"]
    for k in ("horizon_bars", "label_cost_buffer_bps", "flat_threshold_bps", "task", "random_seed"):
        if overrides.get(k) is not None:
            base[k] = overrides[k]
        elif base.get(k) is None and strat.get(k) is not None:
            base[k] = strat[k]
    base.setdefault("horizon_bars", 15)
    base.setdefault("label_cost_buffer_bps", 1.0)
    base.setdefault("flat_threshold_bps", 0.0)
    base.setdefault("task", "classification")
    base.setdefault("random_seed", 42)
    wf.setdefault("min_train_bars", 1500)
    wf.setdefault("train_window_bars", 6000)
    wf.setdefault("test_window_bars", 390)
    wf.setdefault("step_bars", wf["test_window_bars"])
    wf.setdefault("embargo_bars", 30)
    wf.setdefault("purge_bars", 0)
    wf.setdefault("expanding", False)
    base.setdefault("lightgbm", {})
    base.setdefault("sequence_model", {"enabled": False})
    base.setdefault("importance", {"report_top_n": 15, "permutation": False, "permutation_repeats": 2})
    base.setdefault("features", {})
    base["_strategy_params"] = dict(overrides)
    return base


# -------------------------------------------------------------------- splitter
def walk_forward_splits(
    n_times: int,
    *,
    min_train_bars: int = 1500,
    train_window_bars: int = 6000,
    test_window_bars: int = 390,
    step_bars: int | None = None,
    embargo_bars: int = 30,
    purge_bars: int = 0,
    expanding: bool = False,
    horizon_bars: int = 15,
) -> list[dict[str, int]]:
    """Purged, embargoed walk-forward splits over global bar indices (inclusive ranges)."""
    purge = int(purge_bars) if purge_bars and int(purge_bars) > 0 else int(horizon_bars) + int(embargo_bars)
    purge = max(0, purge)
    test_w = max(1, int(test_window_bars))
    step = int(step_bars) if step_bars and int(step_bars) > 0 else test_w
    # Test folds must never overlap: an overlapping later fold would retrain
    # on timestamps that earlier folds already used as out-of-sample tests.
    step = max(test_w, int(step))
    first = max(int(min_train_bars), purge + 1, 1)
    splits: list[dict[str, int]] = []
    t = first
    while t < n_times:
        train_hi = t - purge
        train_lo = 0 if expanding else max(0, t - int(train_window_bars))
        test_lo = t
        test_hi = min(n_times - 1, t + test_w - 1)
        if train_hi >= train_lo and test_hi >= test_lo:
            splits.append({
                "fold": len(splits), "purge_bars": purge, "train_lo": train_lo, "train_hi": train_hi,
                "test_lo": test_lo, "test_hi": test_hi,
            })
        t += step
    return splits


# ------------------------------------------------------------- sequence matrix
def _symbol_blocks(symbols: np.ndarray) -> list[np.ndarray]:
    blocks = []
    start = 0
    n = len(symbols)
    for i in range(1, n + 1):
        if i == n or symbols[i] != symbols[start]:
            blocks.append(np.arange(start, i))
            start = i
    return blocks


def build_sequence_matrix(X: np.ndarray, symbols: np.ndarray, feature_names: list[str],
                          seq_len: int) -> tuple[np.ndarray, list[str]]:
    """Flatten the causal trailing ``seq_len`` rows per symbol (lag 0 = current)."""
    seq_len = max(1, int(seq_len))
    n, d = X.shape
    out = np.full((n, d * seq_len), np.nan, dtype=float)
    for pos in _symbol_blocks(symbols):
        block = X[pos]
        m = len(pos)
        for k in range(seq_len):
            if k == 0:
                shifted = block
            else:
                shifted = np.full_like(block, np.nan)
                if k < m:
                    shifted[k:] = block[:m - k]
            out[pos, k * d:(k + 1) * d] = shifted
    names = [f"{name}_lag{k}" for k in range(seq_len) for name in feature_names]
    return out, names


# --------------------------------------------------------------------- pipeline
def _reports_dir(cfg: Mapping[str, Any] | None) -> Path | None:
    if not isinstance(cfg, Mapping) or not cfg:
        return None
    try:
        return get_path(cfg, "reports_dir")
    except Exception:  # pragma: no cover
        return None


def run_ml_walk_forward(
    features: pd.DataFrame,
    cfg: Mapping[str, Any] | None = None,
    params: Mapping[str, Any] | None = None,
    *,
    warehouse: Any = None,
    persist: bool = True,
    reports_dir: Path | str | None = None,
) -> MLRunResult:
    """Run the full causal walk-forward and return OOS predictions + model records."""
    ml_cfg = resolve_ml_config(cfg, params)
    wf = ml_cfg["walk_forward"]
    task = str(ml_cfg.get("task", "classification")).lower()
    horizon = int(ml_cfg["horizon_bars"])
    if not persist:
        warehouse = None

    X_in = build_ml_features(features, cfg)
    labels_in = build_labels(
        features, cfg, horizon_bars=horizon, cost_buffer_bps=float(ml_cfg["label_cost_buffer_bps"]),
        flat_threshold_bps=float(ml_cfg.get("flat_threshold_bps", 0.0)), task=task,
    )
    base = pd.DataFrame({"symbol": features["symbol"].astype(str).str.upper().reset_index(drop=True)})
    base["ts_utc"] = pd.to_datetime(features["ts_utc"], utc=True).reset_index(drop=True)
    n = len(base)
    if n == 0 or X_in.empty:
        return MLRunResult(predictions=pd.DataFrame(columns=["symbol", "ts_utc", "pred", "fold"]),
                           params={"ml": ml_cfg})

    # stable sort by (symbol, ts_utc)
    order = base.sort_values(["symbol", "ts_utc"], kind="mergesort").index.to_numpy()
    b = base.iloc[order].reset_index(drop=True)
    X_sorted = X_in.iloc[order].reset_index(drop=True)
    y_sorted = labels_in.iloc[order].reset_index(drop=True)
    feature_names = list(X_sorted.columns)
    X_np = X_sorted.to_numpy(dtype=float, copy=True)
    X_np[~np.isfinite(X_np)] = np.nan
    symbols = b["symbol"].to_numpy()
    ts_unique = pd.DatetimeIndex(sorted(pd.unique(b["ts_utc"])))
    t_idx = ts_unique.get_indexer(pd.DatetimeIndex(b["ts_utc"]))
    T = len(ts_unique)

    seq_cfg = ml_cfg.get("sequence_model") or {}
    use_sequence = bool(seq_cfg.get("enabled", False))
    if use_sequence:
        X_model, model_features = build_sequence_matrix(
            X_np, symbols, feature_names, int(seq_cfg.get("seq_len", 10))
        )
    else:
        X_model, model_features = X_np, feature_names

    splits = walk_forward_splits(
        T, min_train_bars=int(wf["min_train_bars"]), train_window_bars=int(wf["train_window_bars"]),
        test_window_bars=int(wf["test_window_bars"]), step_bars=int(wf["step_bars"]),
        embargo_bars=int(wf["embargo_bars"]), purge_bars=int(wf["purge_bars"]),
        expanding=bool(wf.get("expanding", False)), horizon_bars=horizon,
    )

    y_label = y_sorted["label"].to_numpy(dtype=float)
    label_valid = y_sorted["label_valid"].to_numpy(dtype=bool)
    pred = np.full(n, np.nan, dtype=float)
    fold_of = np.full(n, -1, dtype=int)
    models: list[dict[str, Any]] = []
    folds: list[dict[str, Any]] = []
    importance_sum: dict[str, float] = {c: 0.0 for c in model_features}
    importance_count = 0
    perm_importance: dict[str, float] = {}

    lgb_params = dict(ml_cfg.get("lightgbm") or {})
    seed = int(ml_cfg.get("random_seed", 42))
    reports_root = Path(reports_dir) if reports_dir is not None else _reports_dir(cfg)
    model_dir = (reports_root / "ml_models") if (reports_root is not None and persist) else None
    if model_dir is not None:
        model_dir.mkdir(parents=True, exist_ok=True)
    run_stamp = utc_now().strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6]

    last_perm_data: tuple[Any, np.ndarray, np.ndarray, int, dict[str, Any]] | None = None

    for sp in splits:
        fold = int(sp["fold"])
        train_mask = (t_idx >= sp["train_lo"]) & (t_idx <= sp["train_hi"]) & label_valid & np.isfinite(y_label)
        test_mask = (t_idx >= sp["test_lo"]) & (t_idx <= sp["test_hi"])
        n_train = int(train_mask.sum())
        n_test = int(test_mask.sum())
        if n_train < 10 or n_test == 0:
            folds.append({"fold": fold, **sp, "n_train": n_train, "n_test": n_test, "skipped": True})
            continue
        Xtr, ytr = X_model[train_mask], y_label[train_mask]
        Xte, yte = X_model[test_mask], y_label[test_mask]
        if task.startswith("reg"):
            model = fit_regressor(Xtr, ytr, lgb_params=lgb_params, seed=seed, feature_names=model_features)
            p = model.predict_score(Xte)
        else:
            model = fit_classifier(
                Xtr, ytr, lgb_params=lgb_params, seed=seed, feature_names=model_features,
                use_sequence=use_sequence, sequence_cfg=seq_cfg,
            )
            p = model.predict_score(Xte)
        p = np.asarray(p, dtype=float)
        # deterministic guard against non-finite predictions
        p = np.where(np.isfinite(p), p, 0.5 if not task.startswith("reg") else 0.0)
        pred[test_mask] = p
        fold_of[test_mask] = fold

        # ---- fold metrics (test fold rows with realized labels only) --------
        # Every test row still gets a prediction (the strategy trades on them);
        # evaluation excludes rows whose forward label is not yet realized
        # (horizon / session-boundary rows, e.g. the final bars of a session).
        eval_mask = np.isfinite(yte) & np.isfinite(p)
        pe, ye = p[eval_mask], yte[eval_mask]
        n_eval = int(eval_mask.sum())
        if task.startswith("reg"):
            if n_eval > 0:
                err = pe - ye
                metrics: dict[str, Any] = {
                    "rmse": float(np.sqrt(np.mean(err ** 2))),
                    "mae": float(np.mean(np.abs(err))),
                    "mean_pred": float(np.mean(pe)),
                    "mean_actual": float(np.mean(ye)),
                }
                if len(pe) > 2 and np.std(pe) > 0 and np.std(ye) > 0:
                    metrics["ic"] = float(np.corrcoef(pe, ye)[0, 1])
                else:
                    metrics["ic"] = None
            else:
                metrics = {"rmse": None, "mae": None, "mean_pred": None, "mean_actual": None, "ic": None}
        else:
            if n_eval > 0:
                cls = (pe >= 0.5).astype(float)
                acc = float(np.mean(cls == ye))
                metrics = {
                    "accuracy": acc,
                    "positive_rate_pred": float(np.mean(cls)),
                    "positive_rate_actual": float(np.mean(ye)),
                }
                try:
                    metrics["auc"] = roc_auc_score(ye, pe) if len(np.unique(ye)) >= 2 else None
                except Exception:  # pragma: no cover - defensive
                    metrics["auc"] = None
            else:
                metrics = {"accuracy": None, "positive_rate_pred": None, "positive_rate_actual": None, "auc": None}
        metrics.update({
            "n_train": n_train, "n_test": n_test, "n_eval": n_eval, "model_kind": model.model_kind,
            "used_fallback": bool(model.used_fallback),
        })

        # ---- importance ------------------------------------------------------
        imp = model.importance()
        for k, v in imp.items():
            importance_sum[k] = importance_sum.get(k, 0.0) + float(v)
        importance_count += 1

        # ---- artifact + record ----------------------------------------------
        model_id = f"ML-{run_stamp}-F{fold:03d}"
        artifact_path: str | None = None
        if model_dir is not None and persist:
            try:
                artifact_path = model.save(model_dir / model_id)
            except Exception:  # pragma: no cover - artifact failure must not break signals
                artifact_path = None
        train_start = pd.Timestamp(ts_unique[sp["train_lo"]]).date()
        train_end = pd.Timestamp(ts_unique[sp["train_hi"]]).date()
        test_start = pd.Timestamp(ts_unique[sp["test_lo"]]).date()
        test_end = pd.Timestamp(ts_unique[sp["test_hi"]]).date()
        record = {
            "model_id": model_id,
            "trained_ts": utc_now(),
            "strategy": "ml",
            "train_start": train_start,
            "train_end": train_end,
            "test_start": test_start,
            "test_end": test_end,
            "params_json": json.dumps({
                "task": task, "horizon_bars": horizon, "purge_bars": sp["purge_bars"],
                "embargo_bars": int(wf["embargo_bars"]), "sequence_model": use_sequence,
                "n_features": len(model_features), "seed": seed,
            }, sort_keys=True),
            "metrics_json": json.dumps(metrics, sort_keys=True, default=str),
            "feature_importance_json": json.dumps(
                {k: round(float(v), 8) for k, v in sorted(imp.items(), key=lambda kv: (-kv[1], kv[0]))[:30]},
                sort_keys=True,
            ),
            "artifact_path": artifact_path,
        }
        models.append(record)
        metrics_out = {"fold": fold, **sp, **metrics}
        folds.append(metrics_out)
        last_perm_data = (model, Xte, yte, fold, record)

    # ---- permutation importance on the final fold only (bounded cost) --------
    imp_cfg = dict(ml_cfg.get("importance") or {})
    if (last_perm_data is not None and bool(imp_cfg.get("permutation", False)) and not use_sequence):
        model, Xte, yte, fold, record = last_perm_data
        try:
            perm_importance = permutation_importance(
                model, Xte, yte, model_features, task=task,
                repeats=int(imp_cfg.get("permutation_repeats", 2)), seed=seed,
                top_n=int(imp_cfg.get("report_top_n", 15)),
            )
            try:
                mj = json.loads(record["metrics_json"])
            except Exception:
                mj = {}
            mj["permutation_importance"] = perm_importance
            record["metrics_json"] = json.dumps(mj, sort_keys=True, default=str)
        except Exception:  # pragma: no cover - diagnostic only
            perm_importance = {}

    importance: dict[str, float] = {}
    if importance_count > 0:
        for k, v in importance_sum.items():
            importance[k] = float(v / importance_count)
    top_n = int(imp_cfg.get("report_top_n", 15))
    importance = dict(sorted(importance.items(), key=lambda kv: (-kv[1], kv[0]))[:max(1, top_n)])

    pred_df = pd.DataFrame({
        "symbol": symbols,
        "ts_utc": pd.to_datetime(b["ts_utc"], utc=True).reset_index(drop=True),
        "pred": pred, "fold": fold_of,
    })
    result = MLRunResult(
        predictions=pred_df, models=models, importance=importance, permutation_importance=perm_importance,
        feature_names=model_features, folds=folds,
        params={"ml": {k: v for k, v in ml_cfg.items() if k != "_strategy_params"},
                "strategy_params": ml_cfg.get("_strategy_params", {})},
    )

    # ---- persistence ---------------------------------------------------------
    if persist and warehouse is not None and models:
        try:
            df_models = pd.DataFrame(models)
            for c in ("train_start", "train_end", "test_start", "test_end"):
                df_models[c] = pd.to_datetime(df_models[c]).dt.date
            df_models["trained_ts"] = pd.to_datetime(df_models["trained_ts"], utc=True)
            result.metrics_db_count = int(warehouse.write("ml_models", df_models, parquet=False, date_col=None) or 0)
        except Exception:  # pragma: no cover - persistence must not break a backtest
            pass
    if persist and reports_root is not None:
        try:
            report = {
                "run_stamp": run_stamp, "task": task, "horizon_bars": horizon,
                "features": model_features, "folds": folds, "importance": importance,
                "permutation_importance": perm_importance, "n_models": len(models),
                "generated_ts": utc_now().isoformat(),
            }
            path = reports_root / "ml_models" / f"{run_stamp}_report.json"
            path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
            result.report_path = str(path)
        except Exception:  # pragma: no cover
            pass
    return result


__all__ = [
    "MLRunResult", "resolve_ml_config", "walk_forward_splits", "build_sequence_matrix",
    "run_ml_walk_forward",
]
