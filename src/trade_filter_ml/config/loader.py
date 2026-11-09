"""Loading YAML configs into typed models, locating the project root, and hashing configs."""

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel

from trade_filter_ml.config.schemas import (
    BaseConfig,
    FeatureConfig,
    LabelingConfig,
    ModelConfig,
    StrategyConfig,
)

ROOT_ENV_VAR = "TFML_ROOT"


def project_root() -> Path:
    """Return the project root: ``$TFML_ROOT`` if set, else the nearest parent with pyproject."""
    if env := os.environ.get(ROOT_ENV_VAR):
        return Path(env).resolve()
    for directory in (Path.cwd(), *Path.cwd().parents):
        if (directory / "pyproject.toml").exists() and (directory / "configs").is_dir():
            return directory
    raise FileNotFoundError(f"could not locate project root; set ${ROOT_ENV_VAR}")


def configs_dir() -> Path:
    """Return the ``configs/`` directory of the project."""
    return project_root() / "configs"


def resolve_path(path: Path) -> Path:
    """Resolve a config path relative to the project root unless it is absolute."""
    return path if path.is_absolute() else project_root() / path


def read_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML file that must contain a mapping."""
    with path.open() as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping, got {type(data).__name__}")
    return data


def load_model[M: BaseModel](model_cls: type[M], path: Path) -> M:
    """Validate the YAML file at ``path`` into ``model_cls``."""
    return model_cls.model_validate(read_yaml(path))


def load_base_config(path: Path | None = None) -> BaseConfig:
    """Load ``configs/base.yaml`` (or ``path``)."""
    return load_model(BaseConfig, path or configs_dir() / "base.yaml")


def load_labeling_config(path: Path | None = None) -> LabelingConfig:
    """Load ``configs/labeling.yaml`` (or ``path``)."""
    return load_model(LabelingConfig, path or configs_dir() / "labeling.yaml")


def load_feature_config(path: Path | None = None) -> FeatureConfig:
    """Load ``configs/features.yaml`` (or ``path``)."""
    return load_model(FeatureConfig, path or configs_dir() / "features.yaml")


def load_model_configs(directory: Path | None = None) -> dict[str, ModelConfig]:
    """Load every ``*.yaml`` in ``configs/models/``, keyed by model name."""
    directory = directory or configs_dir() / "models"
    configs = [load_model(ModelConfig, p) for p in sorted(directory.glob("*.yaml"))]
    return {c.name: c for c in configs}


def load_strategy_configs(directory: Path | None = None) -> dict[str, StrategyConfig]:
    """Load every ``*.yaml`` in ``configs/strategies/``, keyed by strategy name."""
    directory = directory or configs_dir() / "strategies"
    configs = [load_model(StrategyConfig, p) for p in sorted(directory.glob("*.yaml"))]
    by_name = {c.name: c for c in configs}
    if len(by_name) != len(configs):
        raise ValueError(f"duplicate strategy names in {directory}")
    return by_name


def config_hash(config: BaseModel, length: int = 12) -> str:
    """Return a short, stable content hash of a config, used to key cached artifacts."""
    payload = json.dumps(config.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()[:length]
