"""Concurrency and average-uniqueness sample weights for overlapping trades (AFML ch. 4).

A trade is *alive* on every bar from its entry bar to its exit bar inclusive. Concurrency counts
alive trades per bar on one calendar grid shared by all symbols in scope, because trades on
different pairs in the same hours share the same market shocks. A trade's average uniqueness is
the mean of ``1 / concurrency`` over its alive bars; the sum of uniqueness is the effective sample
size.
"""

import numpy as np
import pandas as pd


def alive_positions(
    t0: pd.Series, t1: pd.Series, bar: pd.Timedelta
) -> tuple[np.ndarray, np.ndarray, int]:
    """Map entry and exit times to inclusive bar positions on a common grid; return grid length."""
    origin = t0.min()
    start = ((t0 - origin) // bar).to_numpy(dtype=np.int64)
    end = ((t1 - bar - origin) // bar).to_numpy(dtype=np.int64)  # t1 is the exit bar's close
    if (end < start).any():
        raise ValueError("every trade must exit at or after its entry bar")
    return start, end, int(end.max()) + 1


def concurrency(start: np.ndarray, end: np.ndarray, length: int) -> np.ndarray:
    """Return the number of alive trades at each grid position."""
    diff = np.zeros(length + 1, dtype=np.int64)
    np.add.at(diff, start, 1)
    np.add.at(diff, end + 1, -1)
    return np.cumsum(diff)[:length]


def average_uniqueness(t0: pd.Series, t1: pd.Series, bar: pd.Timedelta) -> np.ndarray:
    """Return each trade's mean of 1 / concurrency over its alive bars, in (0, 1]."""
    if len(t0) == 0:
        return np.empty(0)
    start, end, length = alive_positions(t0, t1, bar)
    counts = concurrency(start, end, length)
    inverse = np.where(counts > 0, 1.0 / np.maximum(counts, 1), 0.0)
    prefix = np.concatenate([[0.0], np.cumsum(inverse)])
    mean = (prefix[end + 1] - prefix[start]) / (end - start + 1)
    # Prefix-sum differences can drift a few ulps past 1 for trades that never overlap.
    return np.asarray(np.clip(mean, np.finfo(float).tiny, 1.0))


def sample_weights(
    uniqueness: np.ndarray, net_return: np.ndarray, *, by_return: bool = False
) -> np.ndarray:
    """Return weights proportional to uniqueness (optionally × |return|), normalized to mean 1."""
    raw = uniqueness * (np.abs(net_return) if by_return else 1.0)
    raw = np.maximum(raw, 1e-12)
    return raw * (len(raw) / raw.sum())
