"""SHAP importances per fitted walk-forward model, for stability analysis across folds.

Tree models use TreeExplainer and linear models LinearExplainer, both on the pipeline's
preprocessed features; other models fall back to permutation-based SHAP on a small sample. Mean
absolute SHAP per feature, per fold, feeds :func:`features.selection.importance_stability`.
"""

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

MAX_EXPLAIN_ROWS = 500


def _preprocessed(model: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Return ``X`` passed through the pipeline's fitted preprocessing steps."""
    if len(model.steps) == 1:
        return X
    values = Pipeline(model.steps[:-1]).transform(X)
    return pd.DataFrame(values, columns=X.columns, index=X.index)


def mean_abs_shap(model: Pipeline, X: pd.DataFrame, seed: int = 0) -> pd.Series:
    """Return mean |SHAP value| per feature of the positive-class output on ``X``."""
    import shap

    sample = X.sample(n=min(MAX_EXPLAIN_ROWS, len(X)), random_state=seed)
    estimator = model[-1]
    data = _preprocessed(model, sample)
    name = type(estimator).__name__
    if name in ("LGBMClassifier", "RandomForestClassifier"):
        values = shap.TreeExplainer(estimator).shap_values(data)
    elif name == "LogisticRegression":
        values = shap.LinearExplainer(estimator, data).shap_values(data)
    elif name == "DummyClassifier":
        values = np.zeros(data.shape)
    else:
        explainer = shap.Explainer(lambda x: estimator.predict_proba(x)[:, 1], data, seed=seed)
        values = explainer(data).values  # noqa: PD011 - shap.Explanation, not pandas
    values = np.asarray(values)
    if values.ndim == 3:  # (rows, features, classes)
        values = values[..., 1]
    return pd.Series(np.abs(values).mean(axis=0), index=X.columns)


def shap_by_fold(models: list[Pipeline], X_by_fold: list[pd.DataFrame]) -> pd.DataFrame:
    """Return mean |SHAP| per feature (columns) for each fold's model (rows)."""
    rows = [
        mean_abs_shap(m, X, seed=i) for i, (m, X) in enumerate(zip(models, X_by_fold, strict=True))
    ]
    return pd.DataFrame(rows).reset_index(drop=True)
