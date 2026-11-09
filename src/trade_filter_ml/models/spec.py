"""Model registry entries and the Optuna search-space sampler driven by YAML configs.

A ``ModelSpec`` says how to build one model family's estimator and what it needs (scaling,
imputation, early stopping, a device). Hyperparameter defaults and search spaces live in
``configs/models/<name>.yaml`` so trying a new range never needs a code change.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from sklearn.base import ClassifierMixin

from trade_filter_ml.config import ComputeConfig, ModelConfig
from trade_filter_ml.registry import Registry

# Builds model-specific fit kwargs for early stopping from (X_val, y_val, w_val, rounds).
EarlyStopping = Callable[[Any, Any, Any, int], dict[str, Any]]

# Parameter value that the trainer replaces with the training rows' mean uniqueness (AFML ch. 4).
MEAN_UNIQUENESS = "mean_uniqueness"


@dataclass(frozen=True)
class ModelSpec:
    """How to build and fit one model family."""

    name: str
    build: Callable[[dict[str, Any], ComputeConfig], ClassifierMixin]
    needs_scaling: bool = False
    needs_imputation: bool = True
    early_stopping: EarlyStopping | None = None
    uses_device: bool = False
    # Libraries this model imports; used to keep torch and LightGBM in separate processes.
    libraries: tuple[str, ...] = ()


MODELS: Registry[ModelSpec] = Registry("model")


def register(spec: ModelSpec) -> ModelSpec:
    """Register ``spec`` under its name and return it."""
    return MODELS.register(spec.name)(spec)


def sample_params(trial: Any, cfg: ModelConfig) -> dict[str, Any]:
    """Return fixed parameters overridden by values sampled from the config's search space."""
    params = dict(cfg.params)
    for name, space in cfg.search_space.items():
        kind = space["type"]
        if kind == "float":
            params[name] = trial.suggest_float(
                name, space["low"], space["high"], log=space.get("log", False)
            )
        elif kind == "int":
            params[name] = trial.suggest_int(
                name, space["low"], space["high"], log=space.get("log", False)
            )
        elif kind == "categorical":
            params[name] = trial.suggest_categorical(name, space["choices"])
        else:
            raise ValueError(f"{cfg.name}.{name}: unknown search-space type {kind!r}")
    return params


def resolve_params(params: dict[str, Any], mean_uniqueness: float) -> dict[str, Any]:
    """Replace the ``mean_uniqueness`` placeholder with the training rows' value."""
    return {k: (mean_uniqueness if v == MEAN_UNIQUENESS else v) for k, v in params.items()}
