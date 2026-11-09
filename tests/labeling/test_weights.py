"""Concurrency and average-uniqueness weights checked by hand."""

import numpy as np
import pandas as pd
import pytest

from trade_filter_ml.labeling.weights import average_uniqueness, concurrency, sample_weights

BAR = pd.Timedelta(hours=1)
ORIGIN = pd.Timestamp("2024-01-01", tz="UTC")


def trades(spans: list[tuple[int, int]]) -> tuple[pd.Series, pd.Series]:
    """Return ``(t0, t1)`` for trades alive on inclusive bar ranges ``(first, last)``."""
    t0 = pd.Series([ORIGIN + first * BAR for first, _ in spans])
    t1 = pd.Series([ORIGIN + (last + 1) * BAR for _, last in spans])  # close of the last bar
    return t0, t1


def test_concurrency_counts_alive_trades() -> None:
    """Trades on bars 0-3 and 2-5 overlap on bars 2 and 3."""
    np.testing.assert_array_equal(
        concurrency(np.array([0, 2]), np.array([3, 5]), 6), [1, 1, 2, 2, 1, 1]
    )


def test_average_uniqueness_hand_example() -> None:
    """Each overlapping trade is unique on 2 of 4 bars and half-unique on 2: (1+1+.5+.5)/4 = .75.

    A third trade on bars 10-11 overlaps nothing, so its uniqueness is 1.
    """
    t0, t1 = trades([(0, 3), (2, 5), (10, 11)])
    np.testing.assert_allclose(average_uniqueness(t0, t1, BAR), [0.75, 0.75, 1.0])


def test_identical_trades_split_credit() -> None:
    """Three trades on the same bars are each one third unique."""
    t0, t1 = trades([(4, 7)] * 3)
    np.testing.assert_allclose(average_uniqueness(t0, t1, BAR), [1 / 3] * 3)


def test_sample_weights_normalize_to_mean_one() -> None:
    """Weights keep uniqueness proportions and average to 1, optionally scaled by |return|."""
    u = np.array([0.75, 0.75, 1.0])
    np.testing.assert_allclose(sample_weights(u, np.zeros(3)), u * 3 / u.sum())
    by_ret = sample_weights(u, np.array([0.01, -0.03, 0.02]), by_return=True)
    assert by_ret.mean() == pytest.approx(1.0)
    assert by_ret[1] > by_ret[0]


@pytest.mark.isolated
def test_matches_fynance_uniqueness_weights() -> None:
    """Our normalized weights equal fynance's AFML implementation on the same spans."""
    from fynance.features.labels import uniqueness_weights

    spans = [(0, 3), (2, 5), (10, 11), (4, 7), (4, 9)]
    t0, t1 = trades(spans)
    ours = sample_weights(average_uniqueness(t0, t1, BAR), np.zeros(len(spans)))
    theirs = uniqueness_weights(
        np.array([a for a, _ in spans]), np.array([b for _, b in spans]), T=12
    )
    np.testing.assert_allclose(ours, theirs)
