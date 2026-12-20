"""Machine-learning package: causal features, labels, walk-forward and models."""

from .features import build_labels, build_ml_features
from .models import (
    ConstantModel,
    LightGBMModel,
    LogisticFallback,
    NumpyMLPClassifier,
    RidgeFallback,
    fit_classifier,
    fit_regressor,
    permutation_importance,
)
from .pipeline import (
    MLRunResult,
    build_sequence_matrix,
    resolve_ml_config,
    run_ml_walk_forward,
    walk_forward_splits,
)

__all__ = [
    "build_labels", "build_ml_features", "ConstantModel", "LightGBMModel", "LogisticFallback",
    "NumpyMLPClassifier", "RidgeFallback", "fit_classifier", "fit_regressor",
    "permutation_importance", "MLRunResult", "build_sequence_matrix", "resolve_ml_config",
    "run_ml_walk_forward", "walk_forward_splits",
]
