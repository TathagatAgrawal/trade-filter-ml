"""Walk-forward training: retrain on resolved past events, calibrate, decide, predict ahead.

At each retrain date ``T`` (quarterly by default):

1. Training rows are events that exited before ``T - embargo``.
2. The most recent ``calibration_fraction`` of them form the calibration slice; the model fits on
   the older rows that exited an embargo before that slice starts (early stopping uses the slice).
3. The calibrator and any data-dependent decision threshold are fitted on the slice.
4. Events signaled in ``[T, next T)`` are predicted, calibrated and decided.

Stitched together, the test blocks form one out-of-sample prediction per event after the first
retrain date, ready for the trade ledger.
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import pandera.pandas as pa
from sklearn.pipeline import Pipeline

from trade_filter_ml.calibration import make_calibrator
from trade_filter_ml.config import ComputeConfig, TrainingConfig
from trade_filter_ml.data.schema import TIME_DTYPE
from trade_filter_ml.decision import make_rule
from trade_filter_ml.models.pipeline import fit_model, predict_proba
from trade_filter_ml.models.spec import ModelSpec
from trade_filter_ml.validation.schedule import calibration_split
from trade_filter_ml.validation.splitters import CalendarWalkForward

MIN_CALIBRATION_ROWS = 50

PREDICTIONS_SCHEMA = pa.DataFrameSchema(
    {
        "event_id": pa.Column(str, unique=True),
        "fold_id": pa.Column(int, pa.Check.ge(0)),
        "train_end": pa.Column(TIME_DTYPE),
        "proba_raw": pa.Column(float, pa.Check.in_range(0, 1)),
        "proba_cal": pa.Column(float, pa.Check.in_range(0, 1)),
        "take": pa.Column(bool),
        "size": pa.Column(float, pa.Check.in_range(0, 1)),
    },
    strict=True,
    ordered=True,
)


@dataclass
class WalkForwardResult:
    """Out-of-sample predictions, per-fold bookkeeping and the fitted models."""

    predictions: pd.DataFrame
    folds: pd.DataFrame
    models: list[Pipeline] = field(default_factory=list)


def _best_iteration(model: Pipeline) -> float:
    """Return the early-stopped iteration or epoch count of the final estimator, if any."""
    estimator = model[-1]
    for attr in ("best_iteration_", "n_epochs_"):
        value = getattr(estimator, attr, None)
        if value:
            return float(value)
    return float("nan")


def walk_forward(
    table: pd.DataFrame,
    features: list[str],
    spec: ModelSpec,
    params: dict[str, Any],
    cfg: TrainingConfig,
    compute: ComputeConfig,
    *,
    permute_labels_seed: int | None = None,
) -> WalkForwardResult:
    """Run the walk-forward routine over ``table`` (sorted by signal time).

    With ``permute_labels_seed``, labels are shuffled within each fold's fitting rows and within
    its calibration rows (the label-permutation control): the model should then find nothing.
    """
    splitter = CalendarWalkForward(cfg.splitter)
    embargo = pd.Timedelta(cfg.splitter.embargo)
    X, y = table[features], table["label"]
    w, u = table["weight"], table["uniqueness"]
    blocks = dict(enumerate(splitter.blocks(table["signal_time"])))
    times = pd.DatetimeIndex(table["signal_time"])
    rows, folds, models = [], [], []
    for train, test in splitter.split(table["t0"], table["t1"], table["signal_time"]):
        fold = _fold_of(times[test[0]], blocks)
        fit_rows, cal_rows = calibration_split(
            table["signal_time"], table["t1"], train, cfg.calibration_fraction, embargo
        )
        if len(cal_rows) < MIN_CALIBRATION_ROWS or len(fit_rows) < cfg.splitter.min_train_events:
            continue
        y_fold = y
        if permute_labels_seed is not None:
            rng = np.random.default_rng(permute_labels_seed + fold)
            values = y.to_numpy().copy()
            values[fit_rows] = rng.permutation(values[fit_rows])
            values[cal_rows] = rng.permutation(values[cal_rows])
            y_fold = pd.Series(values, index=y.index)
        model = fit_model(
            spec,
            params,
            compute,
            X.iloc[fit_rows],
            y_fold.iloc[fit_rows],
            w.iloc[fit_rows],
            uniqueness=u.iloc[fit_rows],
            valid=(X.iloc[cal_rows], y_fold.iloc[cal_rows], w.iloc[cal_rows]),
            early_stopping_rounds=cfg.early_stopping_rounds,
        )
        calibrator = make_calibrator(cfg.calibrator).fit(
            predict_proba(model, X.iloc[cal_rows]),
            y_fold.iloc[cal_rows].to_numpy(),
            w.iloc[cal_rows].to_numpy(),
        )
        rule = make_rule(cfg.decision).fit(
            calibrator.transform(predict_proba(model, X.iloc[cal_rows]))
        )
        raw = predict_proba(model, X.iloc[test])
        calibrated = calibrator.transform(raw)
        take, size = rule.decide(calibrated)
        begin = blocks[fold][0]
        rows.append(
            pd.DataFrame(
                {
                    "event_id": table["event_id"].iloc[test].to_numpy(),
                    "fold_id": fold,
                    "train_end": begin,
                    "proba_raw": raw,
                    "proba_cal": calibrated,
                    "take": take,
                    "size": size,
                }
            )
        )
        folds.append(
            {
                "fold_id": fold,
                "train_end": begin,
                "test_end": blocks[fold][1],
                "n_fit": len(fit_rows),
                "n_calibration": len(cal_rows),
                "n_test": len(test),
                "last_fit_exit": table["t1"].iloc[fit_rows].max(),
                "best_iteration": _best_iteration(model),
            }
        )
        models.append(model)
    if not rows:
        raise ValueError("no walk-forward fold had enough training and calibration events")
    predictions = pd.concat(rows, ignore_index=True)
    predictions["train_end"] = predictions["train_end"].astype(TIME_DTYPE)
    return WalkForwardResult(PREDICTIONS_SCHEMA.validate(predictions), pd.DataFrame(folds), models)


def _fold_of(time: pd.Timestamp, blocks: dict[int, tuple[pd.Timestamp, pd.Timestamp]]) -> int:
    """Return the id of the test block containing ``time``."""
    for fold, (begin, end) in blocks.items():
        if begin <= time < end:
            return fold
    raise ValueError(f"{time} is outside every walk-forward block")
