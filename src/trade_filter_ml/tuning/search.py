"""Inner-loop hyperparameter search with Optuna on purged cross-validation.

Each trial is scored by the mean over purged inner folds. Within a fold, early stopping uses a
purged slice carved from that fold's own training rows, never the fold's test rows, so the score
is not flattered by choosing the stopping point on the data being scored. Every trial is kept in
the returned trial table, because the deflated Sharpe ratio needs the true number of trials.
"""

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import log_loss

from trade_filter_ml.config import ComputeConfig, ModelConfig, TuningConfig
from trade_filter_ml.models.pipeline import fit_model, predict_proba
from trade_filter_ml.models.spec import ModelSpec, sample_params
from trade_filter_ml.validation.schedule import calibration_split
from trade_filter_ml.validation.splitters import SPLITTERS

VALIDATION_FRACTION = 0.2


@dataclass(frozen=True)
class TuningResult:
    """Best parameters, their inner-CV score and the full trial log."""

    best_params: dict[str, Any]
    best_value: float
    direction: str
    trials: pd.DataFrame


def precision_at_coverage(
    y: np.ndarray, proba: np.ndarray, weight: np.ndarray, coverage: float
) -> float:
    """Return the weighted precision of the top ``coverage`` share of predictions."""
    k = max(1, round(coverage * len(proba)))
    top = np.argsort(-proba, kind="stable")[:k]
    return float(np.average(y[top], weights=weight[top]))


def score(
    metric: str, y: np.ndarray, proba: np.ndarray, weight: np.ndarray, coverage: float
) -> float:
    """Return the tuning metric (log loss is minimized, precision maximized)."""
    if metric == "log_loss":
        return float(
            log_loss(y, np.clip(proba, 1e-7, 1 - 1e-7), sample_weight=weight, labels=[0, 1])
        )
    return precision_at_coverage(y, proba, weight, coverage)


def cv_score(
    spec: ModelSpec,
    params: dict[str, Any],
    compute: ComputeConfig,
    table: pd.DataFrame,
    features: list[str],
    splits: list[tuple[np.ndarray, np.ndarray]],
    cfg: TuningConfig,
    trial: optuna.Trial | None = None,
) -> float:
    """Return the mean inner-fold score of ``params``; reports each fold to the pruner."""
    X, y = table[features], table["label"]
    w, u = table["weight"], table["uniqueness"]
    embargo = pd.Timedelta(cfg.splitter.embargo)
    scores = []
    for step, (train, test) in enumerate(splits):
        fit_rows, valid_rows = calibration_split(
            table["signal_time"], table["t1"], train, VALIDATION_FRACTION, embargo
        )
        valid = (X.iloc[valid_rows], y.iloc[valid_rows], w.iloc[valid_rows])
        model = fit_model(
            spec,
            params,
            compute,
            X.iloc[fit_rows],
            y.iloc[fit_rows],
            w.iloc[fit_rows],
            uniqueness=u.iloc[fit_rows],
            valid=valid,
        )
        proba = predict_proba(model, X.iloc[test])
        scores.append(
            score(cfg.metric, y.iloc[test].to_numpy(), proba, w.iloc[test].to_numpy(), cfg.coverage)
        )
        if trial is not None:
            trial.report(float(np.mean(scores)), step)
            if trial.should_prune():
                raise optuna.TrialPruned()
    return float(np.mean(scores))


def tune(
    spec: ModelSpec,
    model_cfg: ModelConfig,
    table: pd.DataFrame,
    features: list[str],
    cfg: TuningConfig,
    compute: ComputeConfig,
    *,
    storage: str | None = None,
    study_name: str | None = None,
) -> TuningResult:
    """Search ``model_cfg``'s space with purged inner CV; return the best and every trial."""
    splitter = SPLITTERS.get(cfg.splitter.name)(cfg.splitter)  # type: ignore[call-arg]
    splits = list(splitter.split(table["t0"], table["t1"], table["signal_time"]))
    direction: Literal["minimize", "maximize"] = (
        "minimize" if cfg.metric == "log_loss" else "maximize"
    )
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction=direction,
        sampler=optuna.samplers.TPESampler(seed=cfg.seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1),
        storage=storage,
        study_name=study_name,
        load_if_exists=storage is not None,
    )

    def objective(trial: optuna.Trial) -> float:
        """Score one sampled configuration."""
        params = sample_params(trial, model_cfg)
        return cv_score(spec, params, compute, table, features, splits, cfg, trial)

    n_trials = cfg.n_trials if model_cfg.search_space else 1
    n_jobs = 1 if spec.uses_device else compute.parallel_trials
    study.optimize(objective, n_trials=n_trials, n_jobs=n_jobs)
    best = {**model_cfg.params, **study.best_trial.params}
    return TuningResult(best, float(study.best_value), direction, study.trials_dataframe())
