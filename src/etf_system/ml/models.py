"""ML model wrappers with a graceful numpy/scikit fallback and optional MLP.

The primary estimators are LightGBM gradient-boosted trees (binary classifier
or regressor).  When LightGBM is unavailable (or training fails) a deterministic
numpy fallback (logistic / ridge regression) is used instead so the pipeline
still runs and tests never require an optional binary.  ``ml.sequence_model``
optionally swaps the classifier for a small numpy MLP over lagged windows.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

try:  # pragma: no cover - exercised implicitly (installed in this workspace)
    import lightgbm as _lgb
except Exception:  # pragma: no cover
    _lgb = None


def _finite_array(X) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    arr[~np.isfinite(arr)] = np.nan
    return arr


def _impute_scale(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xi = np.where(np.isfinite(X), X, med)
    mean = Xi.mean(axis=0)
    std = Xi.std(axis=0)
    std = np.where(std > 1e-12, std, 1.0)
    return med, mean, std


# ----------------------------------------------------------------- constants
class ConstantModel:
    """Single-class / constant-target predictor (Laplace-smoothed probability)."""

    def __init__(self, *, kind: str, value: float):
        self.kind = kind          # classification | regression
        self.value = float(value)
        self.artifact_ext = ".json"
        self.used_fallback = False
        self.model_kind = "constant"

    def predict_score(self, X) -> np.ndarray:
        n = len(X)
        return np.full(n, self.value, dtype=float)

    def importance(self) -> dict[str, float]:
        return {}

    def save(self, path: str | Path) -> str:
        p = Path(path).with_suffix(".json")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"type": "constant", "kind": self.kind, "value": self.value}, indent=2),
                     encoding="utf-8")
        return str(p)


# ------------------------------------------------------------- numpy fallbacks
class LogisticFallback:
    artifact_ext = ".json"
    model_kind = "logistic_fallback"
    used_fallback = True

    def __init__(self, *, l2: float = 1e-2, iterations: int = 250, lr: float = 0.5, seed: int = 42):
        self.l2 = float(l2)
        self.iterations = int(iterations)
        self.lr = float(lr)
        self.seed = int(seed)
        self.feature_names_: list[str] = []
        self.med_: np.ndarray | None = None
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.w_: np.ndarray | None = None
        self.b_: float = 0.0

    def fit(self, X, y, feature_names: Sequence[str] | None = None):
        Xa = _finite_array(X)
        ya = np.asarray(y, dtype=float)
        self.feature_names_ = list(feature_names or [f"f{i}" for i in range(Xa.shape[1])])
        self.med_, self.mean_, self.std_ = _impute_scale(Xa)
        Xs = (np.where(np.isfinite(Xa), Xa, self.med_) - self.mean_) / self.std_
        n, d = Xs.shape
        w = np.zeros(d, dtype=float)
        b = float(np.log(max(ya.mean(), 1e-6) / max(1.0 - ya.mean(), 1e-6)))
        lr = self.lr / max(1.0, np.sqrt(n) / 100.0)
        for _ in range(self.iterations):
            z = Xs @ w + b
            p = 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))
            err = p - ya
            gw = Xs.T @ err / n + self.l2 * w
            gb = float(err.mean())
            w -= lr * gw
            b -= lr * gb
        self.w_, self.b_ = w, b
        return self

    def _prep(self, X) -> np.ndarray:
        Xa = _finite_array(X)
        return (np.where(np.isfinite(Xa), Xa, self.med_) - self.mean_) / self.std_

    def predict_score(self, X) -> np.ndarray:
        z = self._prep(X) @ self.w_ + self.b_
        return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))

    def importance(self) -> dict[str, float]:
        imp = np.abs(self.w_)
        s = imp.sum()
        if s > 0:
            imp = imp / s
        return {str(n): float(v) for n, v in zip(self.feature_names_, imp)}

    def save(self, path: str | Path) -> str:
        p = Path(path).with_suffix(".json")
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "type": self.model_kind, "feature_names": self.feature_names_,
            "med": self.med_.tolist(), "mean": self.mean_.tolist(), "std": self.std_.tolist(),
            "w": self.w_.tolist(), "b": self.b_, "l2": self.l2, "seed": self.seed,
        }
        p.write_text(json.dumps(payload), encoding="utf-8")
        return str(p)


class RidgeFallback:
    artifact_ext = ".json"
    model_kind = "ridge_fallback"
    used_fallback = True

    def __init__(self, *, l2: float = 1.0, seed: int = 42):
        self.l2 = float(l2)
        self.seed = int(seed)
        self.feature_names_: list[str] = []
        self.med_ = None
        self.mean_ = None
        self.std_ = None
        self.w_ = None
        self.b_ = 0.0

    def fit(self, X, y, feature_names: Sequence[str] | None = None):
        Xa = _finite_array(X)
        ya = np.asarray(y, dtype=float)
        self.feature_names_ = list(feature_names or [f"f{i}" for i in range(Xa.shape[1])])
        self.med_, self.mean_, self.std_ = _impute_scale(Xa)
        Xs = (np.where(np.isfinite(Xa), Xa, self.med_) - self.mean_) / self.std_
        n, d = Xs.shape
        y_mean = float(ya.mean())
        yc = ya - y_mean
        A = Xs.T @ Xs / max(n, 1) + self.l2 * np.eye(d)
        rhs = Xs.T @ yc / max(n, 1)
        try:
            w = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:  # pragma: no cover
            w = np.linalg.lstsq(A, rhs, rcond=None)[0]
        self.w_, self.b_ = w, y_mean
        return self

    def _prep(self, X):
        Xa = _finite_array(X)
        return (np.where(np.isfinite(Xa), Xa, self.med_) - self.mean_) / self.std_

    def predict_score(self, X) -> np.ndarray:
        return self._prep(X) @ self.w_ + self.b_

    def importance(self) -> dict[str, float]:
        imp = np.abs(self.w_)
        s = imp.sum()
        if s > 0:
            imp = imp / s
        return {str(n): float(v) for n, v in zip(self.feature_names_, imp)}

    def save(self, path: str | Path) -> str:
        p = Path(path).with_suffix(".json")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({
            "type": self.model_kind, "feature_names": self.feature_names_,
            "med": self.med_.tolist(), "mean": self.mean_.tolist(), "std": self.std_.tolist(),
            "w": self.w_.tolist(), "b": self.b_, "l2": self.l2, "seed": self.seed,
        }), encoding="utf-8")
        return str(p)


# -------------------------------------------------------------- LightGBM wrapper
class LightGBMModel:
    """Thin wrapper around a native ``lightgbm.Booster``.

    The native training API is used deliberately: the scikit-learn wrapper
    (``lightgbm.sklearn``) imports ``sklearn.model_selection``, and a broken or
    partially blocked scikit-learn install then makes LightGBM unusable.  The
    native booster needs only the compiled LightGBM library, so research and
    live inference keep working on any machine where LightGBM itself imports.
    """

    artifact_ext = ".txt"
    model_kind = "lightgbm"
    used_fallback = False

    def __init__(self, *, kind: str, booster_model, feature_names: Sequence[str]):
        self.kind = kind
        self._model = booster_model
        self.feature_names_ = list(feature_names)

    def predict_score(self, X) -> np.ndarray:
        Xa = _finite_array(X)
        # For a binary objective ``Booster.predict`` already returns P(y=1);
        # for regression it returns the raw prediction.
        return np.asarray(self._model.predict(Xa), dtype=float).ravel()

    def importance(self) -> dict[str, float]:
        try:
            imp = np.asarray(self._model.feature_importance(importance_type="gain"), dtype=float)
        except Exception:  # pragma: no cover
            imp = np.zeros(len(self.feature_names_))
        if imp.size != len(self.feature_names_):
            imp = np.resize(imp, len(self.feature_names_))
        s = imp.sum()
        imp = imp / s if s > 0 else np.zeros_like(imp)
        return {str(n): float(v) for n, v in zip(self.feature_names_, imp)}

    def save(self, path: str | Path) -> str:
        p = Path(path).with_suffix(".txt")
        p.parent.mkdir(parents=True, exist_ok=True)
        self._model.save_model(str(p))
        return str(p)


# ------------------------------------------------------------- optional sequence
class NumpyMLPClassifier:
    """Small one-hidden-layer MLP trained with mini-batch Adam (optional)."""

    artifact_ext = ".npz"
    model_kind = "numpy_mlp"
    used_fallback = True

    def __init__(self, *, hidden: int = 16, epochs: int = 30, lr: float = 0.01, l2: float = 1e-3,
                 seed: int = 42, batch_size: int = 1024):
        self.hidden = int(hidden)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.l2 = float(l2)
        self.seed = int(seed)
        self.batch_size = int(batch_size)
        self.feature_names_: list[str] = []

    def fit(self, X, y, feature_names: Sequence[str] | None = None):
        Xa = _finite_array(X)
        ya = np.asarray(y, dtype=float)
        self.feature_names_ = list(feature_names or [f"f{i}" for i in range(Xa.shape[1])])
        self.med_, self.mean_, self.std_ = _impute_scale(Xa)
        Xs = (np.where(np.isfinite(Xa), Xa, self.med_) - self.mean_) / self.std_
        n, d = Xs.shape
        rng = np.random.default_rng(self.seed)
        h = max(1, self.hidden)
        W1 = rng.normal(0.0, np.sqrt(2.0 / max(d, 1)), size=(d, h))
        b1 = np.zeros(h)
        W2 = rng.normal(0.0, np.sqrt(1.0 / h), size=(h,))
        b2 = 0.0
        params = [W1, b1, W2, b2]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0
        bs = max(16, min(self.batch_size, n))
        for _epoch in range(max(1, self.epochs)):
            order = rng.permutation(n)
            for start in range(0, n, bs):
                idx = order[start:start + bs]
                xb, yb = Xs[idx], ya[idx]
                z1 = xb @ W1 + b1
                a1 = np.tanh(z1)
                z2 = a1 @ W2 + b2
                p = 1.0 / (1.0 + np.exp(-np.clip(z2, -35.0, 35.0)))
                dz2 = (p - yb) / len(idx)
                gW2 = a1.T @ dz2 + self.l2 * W2
                gb2 = np.asarray(dz2.sum())
                da1 = np.outer(dz2, W2)
                dz1 = da1 * (1.0 - a1 * a1)
                gW1 = xb.T @ dz1 + self.l2 * W1
                gb1 = dz1.sum(axis=0)
                grads = [gW1, gb1, gW2, gb2]
                step += 1
                for i in range(4):
                    m[i] = beta1 * m[i] + (1.0 - beta1) * grads[i]
                    v[i] = beta2 * v[i] + (1.0 - beta2) * (grads[i] ** 2)
                    mh = m[i] / (1.0 - beta1 ** step)
                    vh = v[i] / (1.0 - beta2 ** step)
                    params[i] -= self.lr * mh / (np.sqrt(vh) + eps)
                W1, b1, W2, b2 = params
        self.W1, self.b1, self.W2, self.b2 = W1, b1, W2, float(b2)
        return self

    def _prep(self, X):
        Xa = _finite_array(X)
        return (np.where(np.isfinite(Xa), Xa, self.med_) - self.mean_) / self.std_

    def predict_score(self, X) -> np.ndarray:
        a1 = np.tanh(self._prep(X) @ self.W1 + self.b1)
        z = a1 @ self.W2 + self.b2
        return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))

    def importance(self) -> dict[str, float]:
        imp = np.abs(self.W1).sum(axis=1)
        s = imp.sum()
        if s > 0:
            imp = imp / s
        return {str(n): float(v) for n, v in zip(self.feature_names_, imp)}

    def save(self, path: str | Path) -> str:
        p = Path(path).with_suffix(".npz")
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            p, W1=self.W1, b1=self.b1, W2=self.W2, b2=np.array([self.b2]),
            med=self.med_, mean=self.mean_, std=self.std_,
            feature_names=np.array(self.feature_names_, dtype=object),
        )
        return str(p)


# -------------------------------------------------------------------- factories
# scikit-learn style keys (used in configs/ml.yaml) -> native LightGBM params.
_LGB_PARAM_MAP: dict[str, str] = {
    "learning_rate": "learning_rate",
    "num_leaves": "num_leaves",
    "max_depth": "max_depth",
    "min_child_samples": "min_data_in_leaf",
    "reg_alpha": "lambda_l1",
    "reg_lambda": "lambda_l2",
    "n_jobs": "num_threads",
    "max_bin": "max_bin",
}


def _class_weights(spec: Any, y: np.ndarray) -> np.ndarray | None:
    """Translate a sklearn ``class_weight`` value into per-row LightGBM weights."""
    if spec is None:
        return None
    if isinstance(spec, str):
        if spec.strip().lower() != "balanced":
            return None
        vals, counts = np.unique(y[np.isfinite(y)], return_counts=True)
        if vals.size != 2:
            return None
        n = float(len(y))
        table = {float(vals[0]): n / (2.0 * float(counts[0])),
                 float(vals[1]): n / (2.0 * float(counts[1]))}
    elif isinstance(spec, Mapping):
        table = {float(k): float(v) for k, v in spec.items()}
    else:  # pragma: no cover - defensive
        return None
    return np.asarray([table.get(float(v), 1.0) for v in y], dtype=float)


def _lgb_train(X: np.ndarray, y: np.ndarray, *, objective: str, lgb_params: Mapping[str, Any],
               seed: int):
    """Train a native LightGBM booster (no scikit-learn dependency)."""
    lp = dict(lgb_params or {})
    params: dict[str, Any] = {
        "objective": objective,
        "verbose": -1,
        "seed": int(seed),
        "deterministic": True,
        "force_row_wise": True,
    }
    for src, dst in _LGB_PARAM_MAP.items():
        if lp.get(src) is not None:
            params[dst] = lp[src]
    if lp.get("subsample") is not None:
        params["bagging_fraction"] = float(lp["subsample"])
        params["bagging_freq"] = int(lp.get("subsample_freq") or 1)
    if lp.get("colsample_bytree") is not None:
        params["feature_fraction"] = float(lp["colsample_bytree"])
    weights = _class_weights(lp.get("class_weight"), y) if objective == "binary" else None
    rounds = int(lp.get("n_estimators") or 100)
    dataset = _lgb.Dataset(X, label=y, weight=weights, free_raw_data=False)
    return _lgb.train(params, dataset, num_boost_round=max(1, rounds))


def fit_classifier(
    X_train, y_train, *, lgb_params: Mapping[str, Any] | None = None, seed: int = 42,
    feature_names: Sequence[str] | None = None, use_sequence: bool = False,
    sequence_cfg: Mapping[str, Any] | None = None,
):
    Xa = np.asarray(X_train, dtype=float)
    ya = np.asarray(y_train, dtype=float)
    names = list(feature_names or [f"f{i}" for i in range(Xa.shape[1])])
    uniq = np.unique(ya[np.isfinite(ya)])
    if uniq.size < 2:
        val = float(uniq[0]) if uniq.size == 1 else 0.5
        # Laplace-smoothed single-class probability (never 0/1 certainty)
        n = max(len(ya), 1)
        val = (val * n + 0.5) / (n + 1.0)
        return ConstantModel(kind="classification", value=val)
    seq = sequence_cfg or {}
    if use_sequence and bool(seq.get("enabled", False)):
        return NumpyMLPClassifier(
            hidden=int(seq.get("hidden", 16)), epochs=int(seq.get("epochs", 30)),
            lr=float(seq.get("learning_rate", 0.01)), l2=float(seq.get("l2", 0.001)), seed=seed,
        ).fit(Xa, ya, names)
    if _lgb is not None:
        try:
            booster = _lgb_train(Xa, ya, objective="binary", lgb_params=lgb_params or {}, seed=seed)
            return LightGBMModel(kind="classification", booster_model=booster, feature_names=names)
        except Exception:  # pragma: no cover - fallback path is tested separately
            pass
    return LogisticFallback(seed=seed).fit(Xa, ya, names)


def fit_regressor(
    X_train, y_train, *, lgb_params: Mapping[str, Any] | None = None, seed: int = 42,
    feature_names: Sequence[str] | None = None,
):
    Xa = np.asarray(X_train, dtype=float)
    ya = np.asarray(y_train, dtype=float)
    names = list(feature_names or [f"f{i}" for i in range(Xa.shape[1])])
    if ya.size == 0:
        return ConstantModel(kind="regression", value=0.0)
    if np.nanstd(ya) < 1e-15:
        return ConstantModel(kind="regression", value=float(np.nanmean(ya)))
    if _lgb is not None:
        try:
            booster = _lgb_train(Xa, ya, objective="regression", lgb_params=lgb_params or {}, seed=seed)
            return LightGBMModel(kind="regression", booster_model=booster, feature_names=names)
        except Exception:  # pragma: no cover
            pass
    return RidgeFallback(seed=seed).fit(Xa, ya, names)


def permutation_importance(model, X_val, y_val, feature_names: Sequence[str], *, task: str,
                           repeats: int = 2, seed: int = 42, max_rows: int = 2000,
                           top_n: int = 15) -> dict[str, float]:
    """Accuracy drop (classification) / MSE increase (regression) when a column is shuffled."""
    Xa = np.asarray(X_val, dtype=float)
    ya = np.asarray(y_val, dtype=float)
    if len(ya) == 0:
        return {}
    if len(ya) > max_rows:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(ya), size=max_rows, replace=False)
        Xa, ya = Xa[idx], ya[idx]

    def score(pred: np.ndarray) -> float:
        if task.startswith("reg"):
            return float(np.mean((pred - ya) ** 2))
        cls = (pred >= 0.5).astype(float)
        return float(-np.mean(cls == ya))

    base = score(model.predict_score(Xa))
    rng = np.random.default_rng(seed)
    drops: dict[str, float] = {}
    for j, name in enumerate(feature_names):
        vals = []
        for _ in range(max(1, int(repeats))):
            Xp = Xa.copy()
            Xp[:, j] = Xp[rng.permutation(len(Xp)), j]
            vals.append(score(model.predict_score(Xp)) - base)
        drops[str(name)] = float(np.mean(vals))
    ordered = sorted(drops.items(), key=lambda kv: (-abs(kv[1]), kv[0]))[:int(top_n)]
    return dict(ordered)


__all__ = [
    "ConstantModel", "LogisticFallback", "RidgeFallback", "LightGBMModel", "NumpyMLPClassifier",
    "fit_classifier", "fit_regressor", "permutation_importance",
]
