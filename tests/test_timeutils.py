"""Tests for the shared time conventions."""

import numpy as np
import pandas as pd
import pytest

from trade_filter_ml.timeutils import ensure_utc, entry_time, in_period, utc

BAR = pd.Timedelta(hours=1)


def test_entry_is_next_bar_open() -> None:
    """A signal on a bar fills at the next bar's open, never at the signal bar."""
    signal = utc("2024-03-01 10:00")
    assert entry_time(signal, BAR) == utc("2024-03-01 11:00")


def test_in_period_is_half_open() -> None:
    """Period masks include the start and exclude the end."""
    times = pd.date_range("2024-01-01", periods=4, freq="h", tz="UTC")
    mask = in_period(times, times[1], times[3])
    np.testing.assert_array_equal(mask, [False, True, True, False])


def test_ensure_utc_rejects_naive_and_converts_aware() -> None:
    """Naive timestamps are rejected; aware ones are converted to UTC."""
    with pytest.raises(ValueError, match="timezone-aware"):
        ensure_utc(pd.date_range("2024-01-01", periods=2, freq="h"))
    berlin = pd.date_range("2024-01-01 01:00", periods=1, freq="h", tz="Europe/Berlin")
    assert ensure_utc(berlin)[0] == utc("2024-01-01 00:00")
