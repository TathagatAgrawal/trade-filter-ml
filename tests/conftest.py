"""Shared pytest fixtures."""

from pathlib import Path

import pytest

from trade_filter_ml.config import BaseConfig, PathsConfig, Period


@pytest.fixture
def tmp_config(tmp_path: Path) -> BaseConfig:
    """Return a base config whose data paths live under ``tmp_path``."""
    return BaseConfig(
        symbols=("SYN1USDT", "SYN2USDT"),
        dev_period=Period(start="2020-03-01", end="2021-01-01"),
        holdout_period=Period(start="2021-01-01", end="2021-06-01"),
        data={"download_start": "2020-01-01"},
        paths=PathsConfig(
            raw_dir=tmp_path / "raw",
            clean_dir=tmp_path / "clean",
            derived_dir=tmp_path / "derived",
            reports_dir=tmp_path / "reports",
            mlruns_dir=tmp_path / "mlruns",
            preregistration_file=tmp_path / "preregistration.md",
        ),
    )
