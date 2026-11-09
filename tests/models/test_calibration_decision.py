"""Calibrators and decision rules."""

import numpy as np
import pytest

from trade_filter_ml.calibration import CALIBRATORS, make_calibrator
from trade_filter_ml.config import DecisionConfig
from trade_filter_ml.decision import make_rule


def miscalibrated(n: int = 20000, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return raw probabilities, outcomes drawn with true probability raw**2, and weights."""
    rng = np.random.default_rng(seed)
    raw = rng.uniform(0.01, 0.99, n)
    y = (rng.uniform(size=n) < raw**2).astype(int)
    return raw, y, np.ones(n)


@pytest.mark.parametrize("name", ["platt", "isotonic"])
def test_calibrators_reduce_calibration_error(name: str) -> None:
    """Fitted on half the data, calibration moves the other half's probabilities toward truth."""
    raw, y, w = miscalibrated()
    calibrator = make_calibrator(name).fit(raw[:10000], y[:10000], w[:10000])
    calibrated = calibrator.transform(raw[10000:])
    truth = raw[10000:] ** 2
    assert np.abs(calibrated - truth).mean() < 0.5 * np.abs(raw[10000:] - truth).mean()
    assert np.all((calibrated >= 0) & (calibrated <= 1))


@pytest.mark.parametrize("name", ["none", "platt", "isotonic"])
def test_calibrators_preserve_order(name: str) -> None:
    """Calibration is monotone non-decreasing, so it never reorders trades."""
    raw, y, w = miscalibrated(2000)
    grid = np.linspace(0, 1, 101)
    out = make_calibrator(name).fit(raw, y, w).transform(grid)
    assert np.all(np.diff(out) >= -1e-12)


def test_identity_is_registered_as_none() -> None:
    """The ``none`` calibrator returns its input."""
    assert "none" in CALIBRATORS
    np.testing.assert_array_equal(
        make_calibrator("none").transform(np.array([0.2, 0.7])), [0.2, 0.7]
    )


def test_fixed_threshold() -> None:
    """Probabilities at or above the threshold are taken at full size."""
    take, size = make_rule(DecisionConfig(name="fixed_threshold", threshold=0.55)).decide(
        np.array([0.5, 0.55, 0.6])
    )
    np.testing.assert_array_equal(take, [False, True, True])
    np.testing.assert_array_equal(size, [0.0, 1.0, 1.0])


def test_top_quantile_learns_its_threshold_on_calibration_data() -> None:
    """With coverage 0.3 learned on one sample, about 30% of a fresh sample is taken."""
    rng = np.random.default_rng(0)
    rule = make_rule(DecisionConfig(name="top_quantile", coverage=0.3)).fit(rng.uniform(size=5000))
    take, _ = rule.decide(rng.uniform(size=5000))
    assert take.mean() == pytest.approx(0.3, abs=0.02)


def test_linear_size_ramp() -> None:
    """Size ramps from 0 at p_low=0.5 to 1 at p_high=0.7; zero size means skip."""
    rule = make_rule(DecisionConfig(name="linear_size", p_low=0.5, p_high=0.7))
    take, size = rule.decide(np.array([0.4, 0.5, 0.6, 0.7, 0.9]))
    np.testing.assert_allclose(size, [0.0, 0.0, 0.5, 1.0, 1.0])
    np.testing.assert_array_equal(take, [False, False, True, True, True])


def test_linear_size_rejects_an_empty_band() -> None:
    """``p_high`` must exceed ``p_low``."""
    with pytest.raises(ValueError, match="p_high"):
        make_rule(DecisionConfig(name="linear_size", p_low=0.6, p_high=0.6))
