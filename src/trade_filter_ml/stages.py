"""Artifact identities shared by pipeline stages, so each stage can find its upstream outputs.

An artifact's payload lists everything that determines its content; the payload hash names the
file. Changing any config value, the data version or the period produces a new artifact instead of
silently reusing a stale one.
"""

from pathlib import Path
from typing import Any

from trade_filter_ml.artifacts import artifact_path
from trade_filter_ml.config import (
    BaseConfig,
    CostConfig,
    FeatureConfig,
    LabelingConfig,
    StrategyConfig,
    resolve_path,
)


def events_payload(
    base: BaseConfig, strategy: StrategyConfig, labeling: LabelingConfig, data_version: str
) -> dict[str, Any]:
    """Return the identity of one strategy's dev events."""
    return {
        "strategy": strategy.model_dump(mode="json"),
        "atr_window": labeling.atr_window,
        "data_version": data_version,
        "period": "dev",
        "start": base.dev_period.start,
        "end": base.dev_period.end,
    }


def labels_payload(
    events: dict[str, Any], labeling: LabelingConfig, costs: CostConfig
) -> dict[str, Any]:
    """Return the identity of the labels of one events artifact."""
    return {
        "events": events,
        "labeling": labeling.model_dump(mode="json"),
        "costs": costs.model_dump(mode="json"),
    }


def events_path(base: BaseConfig, name: str, payload: dict[str, Any]) -> Path:
    """Return the events artifact path for one strategy."""
    return artifact_path(resolve_path(base.paths.derived_dir), "events", name, payload)


def labels_path(base: BaseConfig, name: str, payload: dict[str, Any]) -> Path:
    """Return the labels artifact path for one strategy."""
    return artifact_path(resolve_path(base.paths.derived_dir), "labels", name, payload)


def dataset_payload(labels: dict[str, Any], features: FeatureConfig) -> dict[str, Any]:
    """Return the identity of one strategy's model-ready dataset."""
    return {"labels": labels, "features": features.model_dump(mode="json")}


def dataset_path(base: BaseConfig, name: str, payload: dict[str, Any]) -> Path:
    """Return the dataset artifact path for one strategy."""
    return artifact_path(resolve_path(base.paths.derived_dir), "datasets", name, payload)
