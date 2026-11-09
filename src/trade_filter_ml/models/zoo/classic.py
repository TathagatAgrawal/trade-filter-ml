"""Tier 0-2 models: base rate, L1/L2 logistic regression, random forest and LightGBM.

Model libraries are imported inside ``build`` so registering the zoo loads none of them; LightGBM in
particular must never share a process with torch (see :mod:`trade_filter_ml.isolation`).
"""

from typing import Any

from sklearn.base import ClassifierMixin

from trade_filter_ml.config import ComputeConfig
from trade_filter_ml.models.spec import ModelSpec, register


def _constant(params: dict[str, Any], compute: ComputeConfig) -> ClassifierMixin:
    """Return a classifier that always predicts the weighted training base rate."""
    from sklearn.dummy import DummyClassifier

    return DummyClassifier(strategy="prior")


def _logreg(l1_ratio: float) -> Any:
    """Return a builder for logistic regression with the given elastic-net mix."""

    def build(params: dict[str, Any], compute: ComputeConfig) -> ClassifierMixin:
        """Build a regularized logistic regression (L1 via saga, L2 via lbfgs)."""
        from sklearn.linear_model import LogisticRegression

        solver = "saga" if l1_ratio > 0 else "lbfgs"
        return LogisticRegression(l1_ratio=l1_ratio, solver=solver, **params)

    return build


def _random_forest(params: dict[str, Any], compute: ComputeConfig) -> ClassifierMixin:
    """Return a random forest; ``max_samples`` is typically the mean uniqueness (AFML ch. 4)."""
    from sklearn.ensemble import RandomForestClassifier

    return RandomForestClassifier(n_jobs=compute.n_jobs, **params)


def _lightgbm(params: dict[str, Any], compute: ComputeConfig) -> ClassifierMixin:
    """Return a LightGBM classifier using all configured CPU threads."""
    from lightgbm import LGBMClassifier

    return LGBMClassifier(n_jobs=compute.n_jobs, verbose=-1, **params)


def _lightgbm_early_stopping(X_val: Any, y_val: Any, w_val: Any, rounds: int) -> dict[str, Any]:
    """Return LightGBM fit kwargs that stop when validation log loss stops improving."""
    import lightgbm

    return {
        "eval_X": (X_val,),
        "eval_y": (y_val,),
        "eval_sample_weight": [w_val],
        "eval_metric": "binary_logloss",
        "callbacks": [lightgbm.early_stopping(rounds, verbose=False)],
    }


CONSTANT = register(ModelSpec("constant", _constant, needs_imputation=False))
LOGREG_L1 = register(ModelSpec("logreg_l1", _logreg(1.0), needs_scaling=True))
LOGREG_L2 = register(ModelSpec("logreg_l2", _logreg(0.0), needs_scaling=True))
RANDOM_FOREST = register(ModelSpec("random_forest", _random_forest, needs_imputation=False))
LIGHTGBM = register(
    ModelSpec(
        "lightgbm",
        _lightgbm,
        needs_imputation=False,  # LightGBM routes missing values itself
        early_stopping=_lightgbm_early_stopping,
        libraries=("lightgbm",),
    )
)
