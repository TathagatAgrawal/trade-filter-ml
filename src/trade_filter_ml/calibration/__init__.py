"""Probability calibrators: none, Platt (logistic on the logit) and isotonic regression.

A calibrator is always fitted on a held-out calibration slice the model never trained on, with the
slice's sample weights, then applied to test predictions.
"""

from typing import Protocol

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from trade_filter_ml.registry import Registry

EPS = 1e-6


class Calibrator(Protocol):
    """Map raw model probabilities to calibrated probabilities."""

    def fit(self, proba: np.ndarray, y: np.ndarray, weight: np.ndarray) -> "Calibrator":
        """Learn the mapping on calibration-slice predictions."""
        ...

    def transform(self, proba: np.ndarray) -> np.ndarray:
        """Return calibrated probabilities."""
        ...


CALIBRATORS: Registry[type[Calibrator]] = Registry("calibrator")


@CALIBRATORS.register("none")
class Identity:
    """Leave probabilities unchanged."""

    def fit(self, proba: np.ndarray, y: np.ndarray, weight: np.ndarray) -> "Identity":
        """Do nothing."""
        return self

    def transform(self, proba: np.ndarray) -> np.ndarray:
        """Return ``proba`` unchanged."""
        return np.asarray(proba, dtype=float)


def _logit(p: np.ndarray) -> np.ndarray:
    """Return the log-odds of clipped probabilities as a column vector."""
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.asarray(np.log(p / (1 - p)).reshape(-1, 1))


@CALIBRATORS.register("platt")
class Platt:
    """Fit ``sigmoid(a * logit(p) + b)``; monotone, two parameters, robust on small slices."""

    def fit(self, proba: np.ndarray, y: np.ndarray, weight: np.ndarray) -> "Platt":
        """Fit the two-parameter logistic map."""
        self.model_ = LogisticRegression(C=1e6).fit(_logit(proba), y, sample_weight=weight)
        return self

    def transform(self, proba: np.ndarray) -> np.ndarray:
        """Return calibrated probabilities."""
        return np.asarray(self.model_.predict_proba(_logit(proba))[:, 1], dtype=float)


@CALIBRATORS.register("isotonic")
class Isotonic:
    """Fit a non-decreasing step function; flexible, needs a larger calibration slice."""

    def fit(self, proba: np.ndarray, y: np.ndarray, weight: np.ndarray) -> "Isotonic":
        """Fit the isotonic map, clipping out-of-range inputs."""
        self.model_ = IsotonicRegression(out_of_bounds="clip", y_min=EPS, y_max=1 - EPS)
        self.model_.fit(np.asarray(proba, dtype=float), y, sample_weight=weight)
        return self

    def transform(self, proba: np.ndarray) -> np.ndarray:
        """Return calibrated probabilities."""
        return np.asarray(self.model_.predict(np.asarray(proba, dtype=float)), dtype=float)


def make_calibrator(name: str) -> Calibrator:
    """Return a new calibrator by registry name."""
    return CALIBRATORS.get(name)()
