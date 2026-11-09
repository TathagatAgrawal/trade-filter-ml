"""Splitters checked against the reference purge on synthetic overlapping labels."""

from math import comb

import numpy as np
import pandas as pd
import pytest

from trade_filter_ml.config import SplitterConfig
from trade_filter_ml.validation.purge import leaks, merged_intervals, purge_and_embargo
from trade_filter_ml.validation.schedule import calibration_split, retrain_dates
from trade_filter_ml.validation.splitters import SPLITTERS, CombinatorialPurgedCV

EMBARGO = pd.Timedelta("48h")
H = pd.Timedelta("1h")


@pytest.fixture(scope="module")
def labels() -> tuple[pd.Series, pd.Series, pd.Series]:
    """Return sorted signal times and overlapping label intervals of 1-48 hours."""
    rng = np.random.default_rng(0)
    n = 3000
    hours = np.sort(rng.integers(0, 24 * 700, n))
    signal = pd.Series(pd.Timestamp("2021-01-01", tz="UTC") + pd.to_timedelta(hours, unit="h"))
    t0 = signal + H
    t1 = t0 + pd.to_timedelta(rng.integers(1, 49, n), unit="h")
    return signal, t0, t1


def test_merged_intervals() -> None:
    """Overlapping and touching-free intervals merge into disjoint blocks."""
    starts, ends = merged_intervals(np.array([5, 0, 2, 10]), np.array([7, 3, 4, 12]))
    np.testing.assert_array_equal(starts, [0, 5, 10])
    np.testing.assert_array_equal(ends, [4, 7, 12])


def test_reference_purge_by_hand() -> None:
    """Test label [10h, 20h): rows overlapping it, or starting within 48h after it, are removed."""
    base = pd.Timestamp("2024-01-01", tz="UTC")
    t0 = pd.Series([base + h * H for h in (0, 5, 10, 15, 30, 67, 68, 90)])
    t1 = pd.Series([base + h * H for h in (5, 11, 20, 25, 40, 70, 75, 95)])
    # Row 0 ends at 5h (no overlap); 1 overlaps; 2 is the test row; 3 overlaps;
    # 4 starts 10h after the test ends (embargoed); 5 starts at 67h (embargoed, < 68h);
    # 6 starts exactly at 68h (embargo is half-open: kept); 7 is far away.
    kept = purge_and_embargo(np.array([0, 1, 3, 4, 5, 6, 7]), np.array([2]), t0, t1, EMBARGO)
    np.testing.assert_array_equal(kept, [0, 6, 7])


@pytest.mark.parametrize("name", ["purged_kfold", "cpcv", "walk_forward"])
def test_no_split_leaks(name: str, labels: tuple[pd.Series, ...]) -> None:
    """No training row overlaps a test label or starts inside a post-test embargo."""
    signal, t0, t1 = labels
    cfg = SplitterConfig(name=name, n_splits=6, first_test_start="2021-07-01", min_train_events=100)
    folds = list(SPLITTERS.get(name)(cfg).split(t0, t1, signal))
    assert folds
    assert all(leaks(train, test, t0, t1, EMBARGO) == 0 for train, test in folds)
    assert all(len(np.intersect1d(train, test)) == 0 for train, test in folds)


@pytest.mark.parametrize("name", ["purged_kfold", "cpcv"])
def test_purgedcv_matches_reference_up_to_embargo_boundary(
    name: str, labels: tuple[pd.Series, ...]
) -> None:
    """Purgedcv keeps a subset of the reference training rows, differing only at the boundary.

    purgedcv's embargo is inclusive at ``test_end + embargo``; the reference is half-open.
    """
    signal, t0, t1 = labels
    cfg = SplitterConfig(name=name, n_splits=6)
    n = len(t0)
    for train, test in SPLITTERS.get(name)(cfg).split(t0, t1, signal):
        reference = purge_and_embargo(np.setdiff1d(np.arange(n), test), test, t0, t1, EMBARGO)
        assert set(train) <= set(reference)
        extra = np.setdiff1d(reference, train)
        ends = sorted(t1.iloc[test])
        assert all(any(t0.iloc[i] == e + EMBARGO for e in ends) for i in extra)


def test_cpcv_fold_and_path_counts(labels: tuple[pd.Series, ...]) -> None:
    """CPCV with N=6, k=2 yields C(6,2)=15 folds and C(5,1)=5 backtest paths."""
    signal, t0, t1 = labels
    splitter = CombinatorialPurgedCV(SplitterConfig(name="cpcv", n_splits=6, n_test_groups=2))
    assert len(list(splitter.split(t0, t1, signal))) == comb(6, 2)
    assert splitter.n_paths() == 5


def test_walk_forward_trains_only_on_resolved_events(labels: tuple[pd.Series, ...]) -> None:
    """Each fold trains on events exited before T - embargo and tests on [T, next T)."""
    signal, t0, t1 = labels
    cfg = SplitterConfig(name="walk_forward", retrain_freq="QS", first_test_start="2021-07-01")
    splitter = SPLITTERS.get("walk_forward")(cfg)
    blocks = splitter.blocks(signal)
    for (train, test), (begin, end) in zip(splitter.split(t0, t1, signal), blocks, strict=False):
        assert t1.iloc[train].max() < begin - EMBARGO
        assert signal.iloc[test].min() >= begin and signal.iloc[test].max() < end


def test_unsorted_rows_are_rejected(labels: tuple[pd.Series, ...]) -> None:
    """Splitters refuse rows that are not in signal-time order."""
    signal, t0, t1 = labels
    with pytest.raises(ValueError, match="sorted"):
        list(SPLITTERS.get("purged_kfold")(SplitterConfig()).split(t0, t1, signal[::-1]))


def test_retrain_dates_are_quarter_starts_at_midnight() -> None:
    """Default schedule starts one year after the first event, on quarter boundaries."""
    times = pd.Series(pd.to_datetime(["2020-09-01 03:00", "2024-12-31 22:00"], utc=True))
    dates = retrain_dates(times, "QS")
    assert dates[0] == pd.Timestamp("2021-10-01", tz="UTC")
    assert dates[-1] == pd.Timestamp("2025-01-01", tz="UTC")
    assert all(d.hour == 0 and d.month in (1, 4, 7, 10) for d in dates)


def test_calibration_split_is_recent_and_purged(labels: tuple[pd.Series, ...]) -> None:
    """The calibration slice is the latest 20% of rows; fitting rows exit an embargo before it."""
    signal, _, t1 = labels
    train = np.arange(len(signal))
    fit, calibration = calibration_split(signal, t1, train, 0.2, EMBARGO)
    assert abs(len(calibration) / len(train) - 0.2) < 0.01
    start = signal.iloc[calibration].min()
    assert signal.iloc[fit].max() < start
    assert t1.iloc[fit].max() < start - EMBARGO
