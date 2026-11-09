"""Fit any registered model with preprocessing learned inside the training fold only.

``fit_model`` builds a scikit-learn pipeline (median imputer and standard scaler where the model
needs them, then the estimator), passes sample weights to the estimator, and gives models that
support it an early-stopping validation set transformed by the already-fitted preprocessing.
"""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from trade_filter_ml.config import ComputeConfig
from trade_filter_ml.isolation import require_compatible
from trade_filter_ml.models.spec import ModelSpec, resolve_params


def make_pipeline(spec: ModelSpec, params: dict[str, Any], compute: ComputeConfig) -> Pipeline:
    """Return an unfitted pipeline for ``spec`` with ``params``."""
    steps: list[tuple[str, Any]] = []
    if spec.needs_imputation:
        steps.append(("impute", SimpleImputer(strategy="median", keep_empty_features=True)))
    if spec.needs_scaling:
        steps.append(("scale", StandardScaler()))
    steps.append(("model", spec.build(params, compute)))
    return Pipeline(steps)


def fit_model(
    spec: ModelSpec,
    params: dict[str, Any],
    compute: ComputeConfig,
    X: pd.DataFrame,
    y: pd.Series,
    weight: pd.Series,
    *,
    uniqueness: pd.Series | None = None,
    valid: tuple[pd.DataFrame, pd.Series, pd.Series] | None = None,
    early_stopping_rounds: int = 50,
) -> Pipeline:
    """Fit a pipeline on one training fold; weights are renormalized to mean 1 within the fold."""
    for library in spec.libraries:
        require_compatible(library)
    mean_u = float(uniqueness.mean()) if uniqueness is not None and len(uniqueness) else 1.0
    pipeline = make_pipeline(spec, resolve_params(params, mean_u), compute)
    w = weight.to_numpy(dtype=float)
    w = w * (len(w) / w.sum())
    fit_kwargs: dict[str, Any] = {"model__sample_weight": w}
    if spec.early_stopping is not None and valid is not None and len(valid[0]):
        preprocess = Pipeline(pipeline.steps[:-1]) if len(pipeline.steps) > 1 else None
        if preprocess is not None:
            preprocess.fit(X)
        X_val, y_val, w_val = valid
        X_val_t = preprocess.transform(X_val) if preprocess is not None else X_val
        extra = spec.early_stopping(
            X_val_t, y_val.to_numpy(), w_val.to_numpy(dtype=float), early_stopping_rounds
        )
        fit_kwargs.update({f"model__{k}": v for k, v in extra.items()})
    pipeline.fit(X, y.to_numpy(), **fit_kwargs)
    return pipeline


def predict_proba(pipeline: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Return the predicted probability of class 1."""
    proba = pipeline.predict_proba(X)
    classes = list(pipeline.classes_)
    if 1 not in classes:
        return np.zeros(len(X))
    return np.asarray(proba[:, classes.index(1)], dtype=float)
