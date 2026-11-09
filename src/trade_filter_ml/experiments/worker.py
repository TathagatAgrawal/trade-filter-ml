"""One experiment job (a strategy scope × a variant), run in its own spawned process.

The parent process never imports a model library: it pickles a :class:`Job`, a fresh interpreter
runs :func:`run_job`, and only DataFrames and arrays come back. One process per job keeps torch and
LightGBM apart, and ``spawn`` (not ``fork``) is required on macOS, where forked children abort when
they touch Metal.

Steps: tune on the events resolved before the first walk-forward test block; walk forward with
the best parameters; rerun with permuted labels and with time-shifted features (controls that
must fail); optionally score combinatorial purged CV paths; compute SHAP per fold.
"""

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from trade_filter_ml.config import (
    ComputeConfig,
    ModelConfig,
    SplitterConfig,
    TrainingConfig,
    TuningConfig,
)


@dataclass
class Job:
    """Everything a worker needs; must be picklable."""

    scope: str  # strategy name, or "pooled"
    variant: str
    model: ModelConfig
    table: pd.DataFrame
    features: list[str]
    training: TrainingConfig
    tuning: TuningConfig
    tuning_window: str
    compute: ComputeConfig
    seed: int
    permutation: bool = False
    shifted_table: pd.DataFrame | None = None
    cpcv: SplitterConfig | None = None
    shap: bool = False


@dataclass
class JobResult:
    """What a worker sends back."""

    scope: str
    variant: str
    model: str
    best_params: dict[str, object]
    tuning_score: float
    tuning_direction: str
    trials: pd.DataFrame
    predictions: pd.DataFrame
    folds: pd.DataFrame
    device: str
    seconds: float
    permuted_predictions: pd.DataFrame | None = None
    shifted_predictions: pd.DataFrame | None = None
    cpcv_gaps: np.ndarray | None = None
    shap: pd.DataFrame | None = None
    notes: list[str] = field(default_factory=list)


def tuning_rows(table: pd.DataFrame, training: TrainingConfig, window: str) -> pd.DataFrame:
    """Return the rows tuning may use: by default, events resolved before the first test block."""
    if window == "all":
        return table
    from trade_filter_ml.validation.splitters import CalendarWalkForward

    blocks = CalendarWalkForward(training.splitter).blocks(table["signal_time"])
    if not blocks:
        return table
    cutoff = blocks[0][0] - pd.Timedelta(training.splitter.embargo)
    return table[table["t1"] < cutoff].reset_index(drop=True)


def cpcv_gaps(job: Job, params: dict[str, object]) -> np.ndarray:
    """Return, per CPCV path, the filter's expectancy (R) minus unfiltered expectancy.

    Each fold's model takes test events whose probability exceeds the fold's training base rate;
    purgedcv assembles the folds into backtest paths covering every event.
    """
    import purgedcv

    from trade_filter_ml.models.pipeline import fit_model, predict_proba
    from trade_filter_ml.models.spec import MODELS
    from trade_filter_ml.validation.splitters import SPLITTERS

    assert job.cpcv is not None
    table = job.table[job.table["period"] == "dev"].reset_index(drop=True)
    spec = MODELS.get(job.model.name)
    splitter = SPLITTERS.get("cpcv")(job.cpcv)  # type: ignore[call-arg]
    X, y, w = table[job.features], table["label"], table["weight"]
    fold_takes, fold_tests = [], []
    for train, test in splitter.split(table["t0"], table["t1"], table["signal_time"]):
        model = fit_model(
            spec,
            dict(params),
            job.compute,
            X.iloc[train],
            y.iloc[train],
            w.iloc[train],
            uniqueness=table["uniqueness"].iloc[train],
        )
        base_rate = float(np.average(y.iloc[train], weights=w.iloc[train]))
        fold_takes.append((predict_proba(model, X.iloc[test]) > base_rate).astype(float))
        fold_tests.append(test)
    paths = purgedcv.reconstruct_paths(
        fold_takes, fold_tests, job.cpcv.n_splits, job.cpcv.n_test_groups, len(table)
    )
    r = table["r_multiple"].to_numpy()
    gaps = []
    for take in np.asarray(paths):
        chosen = take == 1.0
        gaps.append(float(r[chosen].mean() - r.mean()) if chosen.any() else np.nan)
    return np.asarray(gaps)


def run_job(job: Job) -> JobResult:
    """Tune, walk forward, run controls and explain one job (call in a spawned process)."""
    from trade_filter_ml.models import zoo  # noqa: F401  (registers models)
    from trade_filter_ml.models.spec import MODELS
    from trade_filter_ml.training.walk_forward import walk_forward
    from trade_filter_ml.tuning.search import tune

    started = time.perf_counter()
    spec = MODELS.get(job.model.name)
    device = "cpu"
    if spec.uses_device:
        from trade_filter_ml.models.device import resolve_device

        device = resolve_device(job.compute)
    tune_table = tuning_rows(job.table, job.training, job.tuning_window)
    tuned = tune(spec, job.model, tune_table, job.features, job.tuning, job.compute)
    params = tuned.best_params
    result = walk_forward(job.table, job.features, spec, params, job.training, job.compute)
    out = JobResult(
        scope=job.scope,
        variant=job.variant,
        model=job.model.name,
        best_params=params,
        tuning_score=tuned.best_value,
        tuning_direction=tuned.direction,
        trials=tuned.trials,
        predictions=result.predictions,
        folds=result.folds,
        device=device,
        seconds=0.0,
    )
    if job.permutation:
        out.permuted_predictions = walk_forward(
            job.table,
            job.features,
            spec,
            params,
            job.training,
            job.compute,
            permute_labels_seed=job.seed,
        ).predictions
    if job.shifted_table is not None:
        out.shifted_predictions = walk_forward(
            job.shifted_table, job.features, spec, params, job.training, job.compute
        ).predictions
    if job.cpcv is not None:
        out.cpcv_gaps = cpcv_gaps(job, params)
    if job.shap:
        from trade_filter_ml.evaluation.explain import shap_by_fold

        by_fold = result.predictions.groupby("fold_id")["event_id"]
        indexed = job.table.set_index("event_id")
        frames = [indexed.loc[ids.to_numpy(), job.features] for _, ids in by_fold]
        try:
            out.shap = shap_by_fold(result.models, frames)
        except Exception as exc:
            out.notes.append(f"shap failed: {exc!r}")
    out.seconds = time.perf_counter() - started
    return out
