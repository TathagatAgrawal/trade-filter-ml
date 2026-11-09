"""Experiment configuration: data source, variants (explicit or a grid), controls and criteria.

A variant changes one thing relative to ``base`` (model, feature groups, training scope,
calibrator, decision rule, tuning metric or budget). ``grid`` expands a cartesian product of
variant fields, which is how E4 (calibrator × decision rule) and E5 (metric × budget) are written.
"""

import itertools
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from trade_filter_ml.config import (
    DecisionConfig,
    SplitterConfig,
    TrainingConfig,
    TuningConfig,
    load_model,
)
from trade_filter_ml.config.schemas import FrozenModel
from trade_filter_ml.evaluation.controls import RuleFilterConfig
from trade_filter_ml.evaluation.criteria import CriteriaConfig
from trade_filter_ml.synthetic import SyntheticConfig

CONTROLS = ("unfiltered", "random", "rule", "permutation", "feature_shift")


class VariantConfig(FrozenModel):
    """One configuration to train and evaluate; unset fields inherit the experiment defaults."""

    name: str
    model: str = "lightgbm"
    feature_groups: tuple[str, ...] | None = None  # None: every configured group
    scope: Literal["per_strategy", "pooled"] = "per_strategy"
    calibrator: Literal["none", "platt", "isotonic"] | None = None
    decision: DecisionConfig | None = None
    tuning_metric: Literal["log_loss", "precision_at_coverage"] | None = None
    n_trials: int | None = None

    def training(self, base: TrainingConfig) -> TrainingConfig:
        """Return ``base`` with this variant's calibrator, decision rule and scope applied."""
        update: dict[str, Any] = {"scope": self.scope}
        if self.calibrator is not None:
            update["calibrator"] = self.calibrator
        if self.decision is not None:
            update["decision"] = self.decision
        return base.model_copy(update=update)

    def tuning(self, base: TuningConfig) -> TuningConfig:
        """Return ``base`` with this variant's metric and trial budget applied."""
        update: dict[str, Any] = {}
        if self.tuning_metric is not None:
            update["metric"] = self.tuning_metric
        if self.n_trials is not None:
            update["n_trials"] = self.n_trials
        return base.model_copy(update=update)


class BootstrapConfig(FrozenModel):
    """Stationary block bootstrap settings."""

    n_boot: int = 2000
    block_days: int = 20
    level: float = 0.95


class ExperimentConfig(FrozenModel):
    """A complete, reproducible experiment specification."""

    name: str
    description: str = ""
    data: Literal["real", "synthetic_null", "synthetic_planted"] = "real"
    synthetic: SyntheticConfig = SyntheticConfig()
    final_run: bool = False
    strategies: tuple[str, ...] = ("donchian", "bb_rsi")
    base: dict[str, Any] = Field(default_factory=dict)
    variants: tuple[dict[str, Any], ...] = ()
    grid: dict[str, list[Any]] = Field(default_factory=dict)
    tuning: TuningConfig = TuningConfig()
    tuning_window: Literal["before_first_test", "all"] = "before_first_test"
    training: TrainingConfig = TrainingConfig()
    controls: tuple[str, ...] = CONTROLS
    random_draws: int = 1000
    rule: RuleFilterConfig = RuleFilterConfig()
    cpcv: SplitterConfig | None = None
    shap: bool = True
    cost_multipliers: tuple[float, ...] = (1.0, 2.0)
    bootstrap: BootstrapConfig = BootstrapConfig()
    criteria: CriteriaConfig = CriteriaConfig()
    seed: int = 42

    def expand_variants(self) -> list[VariantConfig]:
        """Return the explicit variants followed by the grid's cartesian product over ``base``."""
        variants = [VariantConfig.model_validate({**self.base, **v}) for v in self.variants]
        if self.grid:
            keys = list(self.grid)
            for values in itertools.product(*(self.grid[k] for k in keys)):
                fields = dict(zip(keys, values, strict=True))
                label = "_".join(f"{k}={_short(v)}" for k, v in fields.items())
                variants.append(
                    VariantConfig.model_validate({**self.base, **fields, "name": label})
                )
        if not variants:
            variants.append(VariantConfig.model_validate({"name": "base", **self.base}))
        names = [v.name for v in variants]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate variant names in {self.name}: {names}")
        unknown = set(self.controls) - set(CONTROLS)
        if unknown:
            raise ValueError(f"unknown controls {sorted(unknown)}; choose from {CONTROLS}")
        return variants


def _short(value: Any) -> str:
    """Return a compact label for a grid value (decision rules by name)."""
    if isinstance(value, dict):
        return str(value.get("name", "")) + "".join(
            f"-{k}{v}" for k, v in value.items() if k != "name"
        )
    return str(value)


def load_experiment(path: Path) -> ExperimentConfig:
    """Load and validate an experiment YAML file."""
    return load_model(ExperimentConfig, path)
