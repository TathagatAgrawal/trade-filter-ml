"""Reference purge and embargo on calendar time, shared by every splitter and its tests.

A label lives on ``[t0, t1)``. Purging removes training rows whose label interval overlaps any test
label interval; the embargo also removes training rows that start within ``embargo`` after a test
block ends, because their features overlap the test period's information. Both act on calendar time
across all symbols: trades on different pairs in the same hours share the same market shocks.
"""

import numpy as np
import pandas as pd


def merged_intervals(t0: np.ndarray, t1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Merge half-open intervals ``[t0, t1)`` (int64 nanoseconds) into disjoint sorted blocks."""
    if len(t0) == 0:
        return np.empty(0, np.int64), np.empty(0, np.int64)
    order = np.argsort(t0, kind="stable")
    starts, ends = t0[order], t1[order]
    running_end = np.maximum.accumulate(ends)
    new_block = np.concatenate([[True], starts[1:] >= running_end[:-1]])
    block = np.cumsum(new_block) - 1
    block_starts = starts[new_block]
    block_ends = np.zeros(block_starts.size, dtype=np.int64)
    np.maximum.at(block_ends, block, ends)
    return block_starts, block_ends


def _ns(times: pd.Series) -> np.ndarray:
    """Return timestamps as int64 nanoseconds."""
    return pd.DatetimeIndex(times).as_unit("ns").asi8


def purge_and_embargo(
    train: np.ndarray,
    test: np.ndarray,
    t0: pd.Series,
    t1: pd.Series,
    embargo: pd.Timedelta,
) -> np.ndarray:
    """Return ``train`` without rows overlapping test labels or starting in a post-test embargo."""
    start, end = _ns(t0), _ns(t1)
    block_start, block_end = merged_intervals(start[test], end[test])
    if block_start.size == 0:
        return train
    s, e = start[train], end[train]
    # Index of the last test block starting before each train row ends.
    j = np.searchsorted(block_start, e, side="left") - 1
    has_block = j >= 0
    j = np.clip(j, 0, None)
    overlaps = has_block & (s < block_end[j]) & (e > block_start[j])
    # Embargo: a train row starting in [block_end, block_end + embargo) of any test block.
    k = np.searchsorted(block_end, s, side="right") - 1
    after_block = k >= 0
    k = np.clip(k, 0, None)
    embargoed = after_block & (s >= block_end[k]) & (s < block_end[k] + embargo.value)
    return np.asarray(train[~(overlaps | embargoed)])


def leaks(
    train: np.ndarray, test: np.ndarray, t0: pd.Series, t1: pd.Series, embargo: pd.Timedelta
) -> int:
    """Count train rows that overlap a test label or start inside a post-test embargo."""
    return int(len(train) - len(purge_and_embargo(train, test, t0, t1, embargo)))
