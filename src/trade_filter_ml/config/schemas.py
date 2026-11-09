"""Typed, frozen configuration models validated from the YAML files in ``configs/``.

Schemas for later pipeline stages (features, models, experiments) are added alongside the code
that consumes them.
"""

from pathlib import Path
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from trade_filter_ml.timeutils import utc


class FrozenModel(BaseModel):
    """Base for all config models: immutable and strict about unknown keys."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class Period(FrozenModel):
    """A half-open UTC time interval ``[start, end)``."""

    start: pd.Timestamp
    end: pd.Timestamp

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    @field_validator("start", "end", mode="before")
    @classmethod
    def _to_utc(cls, value: Any) -> pd.Timestamp:
        """Parse dates and datetimes as UTC timestamps."""
        return utc(value)

    @model_validator(mode="after")
    def _ordered(self) -> "Period":
        """Require ``start < end``."""
        if self.start >= self.end:
            raise ValueError(f"period start {self.start} must be before end {self.end}")
        return self


class PathsConfig(FrozenModel):
    """Data and output locations, relative to the project root unless absolute."""

    raw_dir: Path = Path("data/raw")
    clean_dir: Path = Path("data/clean")
    derived_dir: Path = Path("data/derived")
    reports_dir: Path = Path("reports")
    mlruns_dir: Path = Path("mlruns")
    preregistration_file: Path = Path("preregistration.md")


class CostConfig(FrozenModel):
    """Per-side trading costs in basis points; ``multiplier`` scales both (2.0 for the 2x check)."""

    fee_bps: float = 5.0
    slippage_bps: float = 2.0
    multiplier: float = 1.0

    @property
    def round_trip(self) -> float:
        """Return the round-trip cost as a fraction of notional (entry plus exit)."""
        return 2.0 * (self.fee_bps + self.slippage_bps) * self.multiplier / 1e4


class ComputeConfig(FrozenModel):
    """Hardware settings: device for models that can use a GPU, and CPU parallelism."""

    device: Literal["auto", "mps", "cpu"] = "auto"
    n_jobs: int = -1
    parallel_trials: int = 1
    parallel_folds: int = 1
    parallel_jobs: int = 1  # experiment jobs run at once, each in its own spawned process


class DataConfig(FrozenModel):
    """Raw data source and download/cleaning settings."""

    source: Literal["binance_spot"] = "binance_spot"
    download_start: pd.Timestamp = utc("2020-08-01")
    max_workers: int = 8
    outlier_log_return: float = 0.25

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    @field_validator("download_start", mode="before")
    @classmethod
    def _to_utc(cls, value: Any) -> pd.Timestamp:
        """Parse the download start as a UTC timestamp."""
        return utc(value)


class BacktestConfig(FrozenModel):
    """Position sizing shared by every filter so their results are comparable."""

    risk_per_trade: float = 0.005  # fraction of capital lost if a full-size trade hits its stop
    periods_per_year: int = 365  # daily P&L in a 24/7 market


class BaseConfig(FrozenModel):
    """Project-wide settings shared by every pipeline stage."""

    symbols: tuple[str, ...]
    bar_size: str = "1h"
    dev_period: Period
    holdout_period: Period
    data: DataConfig = DataConfig()
    costs: CostConfig = CostConfig()
    backtest: BacktestConfig = BacktestConfig()
    compute: ComputeConfig = ComputeConfig()
    paths: PathsConfig = PathsConfig()
    seed: int = 42

    @property
    def bar(self) -> pd.Timedelta:
        """Return the bar size as a ``Timedelta``."""
        return pd.Timedelta(self.bar_size)

    @model_validator(mode="after")
    def _holdout_after_dev(self) -> "BaseConfig":
        """Require the holdout to start no earlier than the dev period ends."""
        if self.holdout_period.start < self.dev_period.end:
            raise ValueError("holdout_period must start at or after dev_period ends")
        if self.data.download_start > self.dev_period.start:
            raise ValueError("data.download_start must not be after dev_period.start")
        return self


class StrategyConfig(FrozenModel):
    """One primary strategy: registry name, fixed parameters, and event policy."""

    name: str
    params: dict[str, float | int] = {}
    fire_on: Literal["edge", "level"] = "edge"
    held_out: bool = False


class FeatureConfig(FrozenModel):
    """Which feature groups to compute, their parameters, and the time-shift control."""

    groups: tuple[str, ...] = (
        "price_return",
        "volatility",
        "trend_noise",
        "classic",
        "volume_flow",
        "signal",
        "strategy_state",
        "calendar",
        "side",
        "cross_asset",
    )
    params: dict[str, dict[str, Any]] = {}
    shift_bars: int = 0  # > 0 samples bar features this many bars early (feature-shift control)


class LabelingConfig(FrozenModel):
    """Triple-barrier labeling and sample-weight settings."""

    backend: Literal["fynance", "reference"] = "reference"
    atr_window: int = 14
    pt_mult: float = 1.5
    sl_mult: float = 1.5
    vertical_bars: int = 48
    tie_rule: Literal["stop_first", "target_first"] = "stop_first"
    weight_by_return: bool = False


class SplitterConfig(FrozenModel):
    """Cross-validation splitter: purged K-fold, CPCV or calendar walk-forward."""

    name: Literal["purged_kfold", "cpcv", "walk_forward"] = "purged_kfold"
    n_splits: int = 5
    n_test_groups: int = 2  # CPCV only
    embargo: str = "48h"  # about the vertical barrier
    retrain_freq: str = "QS"  # walk-forward only: quarterly retraining
    first_test_start: str | None = None  # walk-forward only; default one year after the first event
    min_train_events: int = 500


class ModelConfig(FrozenModel):
    """One model family: registry name, fixed parameters and Optuna search space."""

    name: str
    params: dict[str, Any] = {}
    # name -> {"type": "float"|"int"|"categorical", "low", "high", "log", "choices"}
    search_space: dict[str, dict[str, Any]] = {}


class DecisionConfig(FrozenModel):
    """How calibrated probabilities become take/skip decisions and position sizes."""

    name: Literal["fixed_threshold", "top_quantile", "linear_size"] = "fixed_threshold"
    threshold: float = 0.5  # fixed_threshold
    coverage: float = 0.5  # top_quantile: share of signals to take
    p_low: float = 0.5  # linear_size: size 0 at or below
    p_high: float = 0.65  # linear_size: full size at or above


class TrainingConfig(FrozenModel):
    """Walk-forward training: splitter, calibration slice, calibrator, decision rule."""

    splitter: SplitterConfig = SplitterConfig(name="walk_forward")
    calibration_fraction: float = 0.2
    calibrator: Literal["none", "platt", "isotonic"] = "isotonic"
    decision: DecisionConfig = DecisionConfig()
    early_stopping_rounds: int = 50
    scope: Literal["per_strategy", "pooled"] = "per_strategy"


class TuningConfig(FrozenModel):
    """Inner-loop hyperparameter search."""

    n_trials: int = 100
    metric: Literal["log_loss", "precision_at_coverage"] = "log_loss"
    coverage: float = 0.5  # for precision_at_coverage
    splitter: SplitterConfig = SplitterConfig(name="purged_kfold")
    seed: int = 42
