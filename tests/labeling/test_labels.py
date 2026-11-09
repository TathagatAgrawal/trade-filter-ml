"""Meta-labels: returns after costs, the binary label, R-multiples and weights."""

import pandas as pd
import pytest

from tests.helpers import make_bars
from tests.labeling.test_barriers import BAR, CFG, TRENDING, hand_event
from trade_filter_ml.config import CostConfig
from trade_filter_ml.labeling.labels import label_events, outcome_mismatch
from trade_filter_ml.labeling.schema import validate_labels_schema

COSTS = CostConfig()  # 2 x (5 + 2) bps = 14 bps round trip


def test_target_hit_long_is_a_win_after_costs() -> None:
    """Target at 101.5 from 100: gross 1.5%, net 1.36%, R = 1.36% / 1.5% risk."""
    bars = make_bars(TRENDING, spread=0.1)
    row = label_events(hand_event(bars, 0, 1, 1.0), bars, CFG, COSTS, BAR).iloc[0]
    assert row["gross_return"] == pytest.approx(0.015)
    assert row["net_return"] == pytest.approx(0.015 - 0.0014)
    assert row["r_multiple"] == pytest.approx((0.015 - 0.0014) / 0.015)
    assert row["label"] == 1
    assert row["uniqueness"] == 1.0 and row["weight"] == 1.0


def test_costs_flip_a_tiny_gross_win_into_a_loss() -> None:
    """A vertical exit 0.05% up is a net loss after 0.14% costs, so its label is 0."""
    closes = [100.0] * 5 + [100.05] * 3  # holding bars 1-5; bar 5 closes at 100.05
    bars = make_bars(closes, spread=0.01)
    row = label_events(hand_event(bars, 0, 1, 1.0), bars, CFG, COSTS, BAR).iloc[0]
    assert row["exit_reason"] == "vertical"
    assert row["gross_return"] == pytest.approx(0.0005)
    assert row["net_return"] < 0 and row["label"] == 0


def test_short_vertical_exit_takes_the_sign_of_its_net_return() -> None:
    """A short whose price falls 1% by the vertical barrier is a win."""
    closes = [100.0, 100.0, 99.8, 99.6, 99.4, 99.2, 99.0, 99.0]
    bars = make_bars(closes, spread=0.01)
    row = label_events(hand_event(bars, 0, -1, 1.0), bars, CFG, COSTS, BAR).iloc[0]
    assert row["exit_reason"] == "vertical"
    assert row["gross_return"] == pytest.approx(0.008)  # entry 100, last close 99.2
    assert row["label"] == 1


def test_labels_satisfy_the_contract() -> None:
    """Labels pass schema validation (types, ranges, unique ids)."""
    bars = make_bars(TRENDING, spread=0.1)
    validate_labels_schema(label_events(hand_event(bars, 0, 1, 1.0), bars, CFG, COSTS, BAR))


def test_outcome_mismatch_counts_disagreements() -> None:
    """Mismatch rates are the share of shared events whose fields differ."""
    t = pd.Timestamp("2024-01-01", tz="UTC")
    a = pd.DataFrame(
        {"event_id": ["x", "y"], "label": [1, 0], "exit_reason": ["tp", "sl"], "t1": [t, t]}
    )
    b = a.assign(label=[1, 1], exit_reason=["tp", "vertical"])
    assert outcome_mismatch(a, b) == {"n": 2, "label": 0.5, "exit_reason": 0.5, "t1": 0.0}
