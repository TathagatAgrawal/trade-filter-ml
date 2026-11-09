"""Tuning and walk-forward training on a synthetic dataset."""

import numpy as np
import pandas as pd
import pytest

from trade_filter_ml.config import (
    ComputeConfig,
    CostConfig,
    FeatureConfig,
    LabelingConfig,
    SplitterConfig,
    StrategyConfig,
    TrainingConfig,
    TuningConfig,
    load_model_configs,
)
from trade_filter_ml.dataset.build import build_dataset, pooled_dataset
from trade_filter_ml.events.build import build_events
from trade_filter_ml.features.build import build_features, feature_columns
from trade_filter_ml.labeling.labels import label_events
from trade_filter_ml.models import zoo  # noqa: F401
from trade_filter_ml.models.spec import MODELS
from trade_filter_ml.strategies import build_strategy
from trade_filter_ml.training.walk_forward import walk_forward
from trade_filter_ml.tuning.search import precision_at_coverage, tune

BAR = pd.Timedelta(hours=1)
CPU = ComputeConfig(device="cpu", n_jobs=2)
SYMBOLS = ("AUSDT", "BUSDT", "CUSDT", "DUSDT")
TRAINING = TrainingConfig(
    splitter=SplitterConfig(
        name="walk_forward", retrain_freq="MS", first_test_start="2020-07-01", min_train_events=100
    ),
    calibrator="platt",
)


def strategy_table(bars: pd.DataFrame, name: str) -> pd.DataFrame:
    """Return the dataset of one strategy on ``bars``."""
    from trade_filter_ml.synthetic import generate  # noqa: F401

    cfg = StrategyConfig(name=name)
    start, end = bars["open_time"].min(), bars["open_time"].max() + BAR
    events = build_events(bars, cfg, atr_window=14, bar=BAR, start=start, end=end)
    labels = label_events(events, bars, LabelingConfig(), CostConfig(), BAR)
    features = build_features(
        events,
        bars,
        labels,
        {name: build_strategy(cfg)},
        FeatureConfig(params={"cross_asset": {"market_symbol": "AUSDT"}}),
        BAR,
    )
    return build_dataset(events, labels, features, "dev")


@pytest.fixture(scope="module")
def tables() -> dict[str, pd.DataFrame]:
    """Return Donchian and Bollinger+RSI datasets on one synthetic market."""
    from trade_filter_ml.synthetic import SyntheticConfig, generate

    bars = generate(SyntheticConfig(n_bars=24 * 330, symbols=SYMBOLS)).bars
    return {name: strategy_table(bars, name) for name in ("donchian", "bb_rsi")}


def test_precision_at_coverage_by_hand() -> None:
    """Top 50% by probability are rows 3 and 1 (labels 1, 0): weighted precision 3/(3+1)."""
    y = np.array([0, 0, 1, 1])
    proba = np.array([0.1, 0.6, 0.2, 0.9])
    w = np.array([1.0, 1.0, 1.0, 3.0])
    assert precision_at_coverage(y, proba, w, 0.5) == pytest.approx(0.75)


@pytest.mark.parametrize("metric", ["log_loss", "precision_at_coverage"])
def test_tune_logs_every_trial(metric: str, tables: dict[str, pd.DataFrame]) -> None:
    """Tuning runs the requested trials, keeps them all, and returns in-range parameters."""
    table = tables["donchian"]
    cfg = TuningConfig(n_trials=4, metric=metric, splitter=SplitterConfig(n_splits=3))
    model_cfg = load_model_configs()["logreg_l2"]
    result = tune(MODELS.get("logreg_l2"), model_cfg, table, feature_columns(table), cfg, CPU)
    assert len(result.trials) == 4
    assert result.direction == ("minimize" if metric == "log_loss" else "maximize")
    assert 0.001 <= result.best_params["C"] <= 10.0


def test_walk_forward_predictions_are_out_of_sample(tables: dict[str, pd.DataFrame]) -> None:
    """Every prediction comes from a model fitted only on events resolved before its block."""
    table = tables["donchian"]
    result = walk_forward(
        table,
        feature_columns(table),
        MODELS.get("logreg_l2"),
        load_model_configs()["logreg_l2"].params,
        TRAINING,
        CPU,
    )
    predictions = result.predictions.merge(table[["event_id", "signal_time"]], on="event_id")
    assert len(result.folds) >= 3
    assert (predictions["signal_time"] >= predictions["train_end"]).all()
    embargo = pd.Timedelta(TRAINING.splitter.embargo)
    assert (result.folds["last_fit_exit"] < result.folds["train_end"] - embargo).all()
    assert predictions["event_id"].is_unique
    assert len(result.models) == len(result.folds)


def test_walk_forward_with_lightgbm_early_stopping(tables: dict[str, pd.DataFrame]) -> None:
    """LightGBM trains through the same routine, early-stopping on the calibration slice."""
    table = tables["donchian"]
    params = {**load_model_configs()["lightgbm"].params, "n_estimators": 200, "learning_rate": 0.1}
    result = walk_forward(
        table, feature_columns(table), MODELS.get("lightgbm"), params, TRAINING, CPU
    )
    assert (result.folds["best_iteration"] < 200).all()


def test_pooled_dataset_recomputes_overlap_and_flags_strategy(
    tables: dict[str, pd.DataFrame],
) -> None:
    """Pooling lowers uniqueness (more overlap) and adds one-hot strategy features."""
    pooled = pooled_dataset(tables, BAR)
    assert len(pooled) == sum(len(t) for t in tables.values())
    per_strategy = pd.concat(tables.values()).set_index("event_id")["uniqueness"]
    pooled_u = pooled.set_index("event_id")["uniqueness"]
    assert (pooled_u <= per_strategy.reindex(pooled_u.index) + 1e-12).all()
    assert {"strategy__is_bb_rsi", "strategy__is_donchian"} <= set(pooled.columns)
    assert pooled["weight"].mean() == pytest.approx(1.0)
