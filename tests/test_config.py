"""Tests for config schemas, the shipped YAML files, and config hashing."""

import pandas as pd
import pytest
from pydantic import ValidationError

from trade_filter_ml.config import (
    BaseConfig,
    CostConfig,
    Period,
    config_hash,
    load_base_config,
    load_labeling_config,
    load_strategy_configs,
)


def test_shipped_base_config_matches_brief() -> None:
    """``configs/base.yaml`` loads and encodes the brief's symbols, periods and costs."""
    base = load_base_config()
    assert base.symbols == ("BTCUSDT", "ETHUSDT", "BNBUSDT", "XRPUSDT", "SOLUSDT")
    assert base.bar == pd.Timedelta(hours=1)
    assert base.dev_period.end == base.holdout_period.start == pd.Timestamp("2025-01-01", tz="UTC")
    assert base.costs.round_trip == pytest.approx(14e-4)


def test_shipped_strategy_configs_hold_out_ema_cross_only() -> None:
    """All three strategies load and only the EMA crossover is held out."""
    strategies = load_strategy_configs()
    assert set(strategies) == {"donchian", "bb_rsi", "ema_cross"}
    assert {name for name, cfg in strategies.items() if cfg.held_out} == {"ema_cross"}


def test_shipped_labeling_config_matches_brief() -> None:
    """``configs/labeling.yaml`` encodes ±1.5 ATR(14) barriers and a 48-bar vertical barrier."""
    labeling = load_labeling_config()
    assert (labeling.pt_mult, labeling.sl_mult) == (1.5, 1.5)
    assert labeling.atr_window == 14
    assert labeling.vertical_bars == 48


def test_period_rejects_reversed_bounds() -> None:
    """A period whose start is not before its end is invalid."""
    with pytest.raises(ValidationError, match="must be before"):
        Period(start="2024-01-02", end="2024-01-01")


def test_period_parses_naive_dates_as_utc() -> None:
    """Naive dates in YAML are interpreted as UTC."""
    period = Period(start="2024-01-01", end="2024-02-01")
    assert period.start == pd.Timestamp("2024-01-01", tz="UTC")


def test_holdout_overlapping_dev_is_rejected() -> None:
    """The holdout may not start before the dev period ends."""
    with pytest.raises(ValidationError, match="holdout_period"):
        BaseConfig(
            symbols=("BTCUSDT",),
            dev_period=Period(start="2021-01-01", end="2023-01-01"),
            holdout_period=Period(start="2022-06-01", end="2024-01-01"),
        )


def test_unknown_keys_are_rejected() -> None:
    """Config models forbid unknown keys so typos fail loudly."""
    with pytest.raises(ValidationError):
        CostConfig.model_validate({"fee_bps": 5, "slipage_bps": 2})


def test_cost_multiplier_scales_round_trip() -> None:
    """The cost multiplier implements the 2x-cost check without code changes."""
    assert CostConfig(multiplier=2.0).round_trip == pytest.approx(2 * CostConfig().round_trip)


def test_config_hash_is_stable_and_content_sensitive() -> None:
    """Equal configs hash equally; any field change changes the hash."""
    assert config_hash(CostConfig()) == config_hash(CostConfig())
    assert config_hash(CostConfig()) != config_hash(CostConfig(fee_bps=6))
