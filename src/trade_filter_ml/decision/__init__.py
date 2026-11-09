"""Decision rules: turn calibrated probabilities into take/skip decisions and position sizes.

Rules that need a threshold estimated from data (top-quantile coverage) learn it on the
calibration slice, never on the test block they are applied to.
"""

from typing import Protocol

import numpy as np

from trade_filter_ml.config import DecisionConfig
from trade_filter_ml.registry import Registry


class DecisionRule(Protocol):
    """Map calibrated probabilities to ``(take, size)``."""

    def fit(self, proba: np.ndarray) -> "DecisionRule":
        """Learn any data-dependent threshold from calibration-slice probabilities."""
        ...

    def decide(self, proba: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return boolean take flags and sizes in [0, 1]."""
        ...


DECISION_RULES: Registry[type[DecisionRule]] = Registry("decision rule")


@DECISION_RULES.register("fixed_threshold")
class FixedThreshold:
    """Take trades whose probability is at least ``threshold``, at full size."""

    def __init__(self, cfg: DecisionConfig) -> None:
        """Store the threshold."""
        self.threshold = cfg.threshold

    def fit(self, proba: np.ndarray) -> "FixedThreshold":
        """Nothing to learn."""
        return self

    def decide(self, proba: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Take at full size above the threshold."""
        take = np.asarray(proba) >= self.threshold
        return take, take.astype(float)


@DECISION_RULES.register("top_quantile")
class TopQuantile:
    """Take the top ``coverage`` share of signals, with the cut-off learned on calibration data."""

    def __init__(self, cfg: DecisionConfig) -> None:
        """Store the target coverage."""
        self.coverage = cfg.coverage

    def fit(self, proba: np.ndarray) -> "TopQuantile":
        """Set the threshold at the ``1 - coverage`` quantile of calibration probabilities."""
        self.threshold_ = float(np.quantile(np.asarray(proba), 1 - self.coverage))
        return self

    def decide(self, proba: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Take at full size at or above the learned threshold."""
        take = np.asarray(proba) >= self.threshold_
        return take, take.astype(float)


@DECISION_RULES.register("linear_size")
class LinearSize:
    """Size linearly from 0 at ``p_low`` to 1 at ``p_high``; skip at or below ``p_low``."""

    def __init__(self, cfg: DecisionConfig) -> None:
        """Store the sizing band."""
        if cfg.p_high <= cfg.p_low:
            raise ValueError("p_high must exceed p_low")
        self.p_low, self.p_high = cfg.p_low, cfg.p_high

    def fit(self, proba: np.ndarray) -> "LinearSize":
        """Nothing to learn."""
        return self

    def decide(self, proba: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return sizes on the linear ramp; take wherever size is positive."""
        size = np.clip((np.asarray(proba) - self.p_low) / (self.p_high - self.p_low), 0.0, 1.0)
        return size > 0, size


def make_rule(cfg: DecisionConfig) -> DecisionRule:
    """Return a new decision rule for ``cfg``."""
    return DECISION_RULES.get(cfg.name)(cfg)  # type: ignore[call-arg]
