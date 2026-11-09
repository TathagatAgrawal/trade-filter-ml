"""Event splitters: purged K-fold, combinatorial purged CV and calendar walk-forward.

Every splitter takes each row's label interval ``[t0, t1)`` and yields integer ``(train, test)``
index arrays. Rows must be sorted by signal time. K-fold and CPCV wrap purgedcv (its splitters take
per-row prediction and evaluation times); the walk-forward is in-house because the brief defines it
by calendar retrain dates: train only on events that exited before ``T - embargo``, test on the
events signaled in ``[T, next T)``. All are checked against :mod:`.purge` on synthetic overlaps.
"""

from collections.abc import Iterator
from itertools import pairwise
from typing import Protocol

import numpy as np
import pandas as pd

from trade_filter_ml.config import SplitterConfig
from trade_filter_ml.registry import Registry
from trade_filter_ml.validation.schedule import retrain_dates

Split = tuple[np.ndarray, np.ndarray]


class EventSplitter(Protocol):
    """Yield ``(train, test)`` index arrays from per-row label intervals."""

    def split(self, t0: pd.Series, t1: pd.Series, signal_time: pd.Series) -> Iterator[Split]:
        """Yield purged, embargoed train/test index arrays."""
        ...


SPLITTERS: Registry[type[EventSplitter]] = Registry("splitter")


def _check_sorted(signal_time: pd.Series) -> None:
    """Require rows ordered by signal time (contiguous test folds assume it)."""
    if not signal_time.is_monotonic_increasing:
        raise ValueError("rows must be sorted by signal_time")


@SPLITTERS.register("purged_kfold")
class PurgedKFold:
    """K contiguous test folds; training rows purged and embargoed around each (purgedcv)."""

    def __init__(self, cfg: SplitterConfig) -> None:
        """Store the configuration."""
        self.cfg = cfg

    def split(self, t0: pd.Series, t1: pd.Series, signal_time: pd.Series) -> Iterator[Split]:
        """Yield K purged folds."""
        import purgedcv

        _check_sorted(signal_time)
        cv = purgedcv.PurgedKFold(
            self.cfg.n_splits,
            prediction_times=t0.reset_index(drop=True),
            evaluation_times=t1.reset_index(drop=True),
            embargo=pd.Timedelta(self.cfg.embargo),
        )
        for train, test in cv.split(np.zeros((len(t0), 1))):
            yield np.asarray(train), np.asarray(test)


@SPLITTERS.register("cpcv")
class CombinatorialPurgedCV:
    """All C(N, k) choices of k test groups out of N blocks; yields many backtest paths."""

    def __init__(self, cfg: SplitterConfig) -> None:
        """Store the configuration."""
        self.cfg = cfg
        self._cv: object | None = None

    def split(self, t0: pd.Series, t1: pd.Series, signal_time: pd.Series) -> Iterator[Split]:
        """Yield every combinatorial purged fold."""
        import purgedcv

        _check_sorted(signal_time)
        cv = purgedcv.CombinatorialPurgedCV(
            self.cfg.n_splits,
            self.cfg.n_test_groups,
            prediction_times=t0.reset_index(drop=True),
            evaluation_times=t1.reset_index(drop=True),
            embargo=pd.Timedelta(self.cfg.embargo),
        )
        self._cv = cv
        for train, test in cv.split(np.zeros((len(t0), 1))):
            yield np.asarray(train), np.asarray(test)

    def n_paths(self) -> int:
        """Return the number of backtest paths: C(N-1, k-1)."""
        from math import comb

        return comb(self.cfg.n_splits - 1, self.cfg.n_test_groups - 1)


@SPLITTERS.register("walk_forward")
class CalendarWalkForward:
    """Expanding-window walk-forward on calendar retrain dates."""

    def __init__(self, cfg: SplitterConfig) -> None:
        """Store the configuration."""
        self.cfg = cfg

    def blocks(self, signal_time: pd.Series) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
        """Return ``(T, next T)`` test windows covering the rows after the first retrain date."""
        start = pd.Timestamp(self.cfg.first_test_start) if self.cfg.first_test_start else None
        dates = retrain_dates(signal_time, self.cfg.retrain_freq, start)
        return list(pairwise(dates))

    def split(self, t0: pd.Series, t1: pd.Series, signal_time: pd.Series) -> Iterator[Split]:
        """Yield one fold per retrain date with enough resolved training events."""
        _check_sorted(signal_time)
        embargo = pd.Timedelta(self.cfg.embargo)
        times = pd.DatetimeIndex(signal_time)
        exits = pd.DatetimeIndex(t1)
        for begin, end in self.blocks(signal_time):
            train = np.flatnonzero(exits < begin - embargo)
            test = np.flatnonzero((times >= begin) & (times < end))
            if len(test) and len(train) >= self.cfg.min_train_events:
                yield train, test
