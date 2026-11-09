"""Time conventions shared by every module.

Bars are indexed by their UTC open time. A signal on the bar opening at ``t`` is known at that
bar's close (``t + bar``) and fills at the next bar's open, which is also ``t + bar``. Periods are
half-open intervals ``[start, end)``.
"""

from datetime import datetime

import numpy as np
import pandas as pd


def ensure_utc(times: pd.DatetimeIndex | pd.Series) -> pd.DatetimeIndex:
    """Return ``times`` as a UTC ``DatetimeIndex``, rejecting naive timestamps."""
    index = pd.DatetimeIndex(times)
    if index.tz is None:
        raise ValueError("timestamps must be timezone-aware; got naive datetimes")
    return index.tz_convert("UTC")


def utc(value: str | datetime | pd.Timestamp) -> pd.Timestamp:
    """Parse ``value`` as a UTC timestamp; naive inputs are interpreted as UTC."""
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def bar_close_time(open_time: pd.Timestamp, bar: pd.Timedelta) -> pd.Timestamp:
    """Return the close time of the bar opening at ``open_time``."""
    return open_time + bar


def entry_time(signal_time: pd.Timestamp, bar: pd.Timedelta) -> pd.Timestamp:
    """Return the open time of the bar a signal on ``signal_time`` fills at (the next bar)."""
    return signal_time + bar


def in_period(
    times: pd.DatetimeIndex | pd.Series, start: pd.Timestamp, end: pd.Timestamp
) -> np.ndarray:
    """Return a boolean mask of ``times`` falling in the half-open interval ``[start, end)``."""
    index = ensure_utc(times)
    return np.asarray((index >= start) & (index < end))


def position_of(times: pd.DatetimeIndex, t: pd.Timestamp) -> int:
    """Return the integer position of ``t`` in sorted ``times``, raising if it is absent."""
    i = int(times.searchsorted(t))
    if i >= len(times) or times[i] != t:
        raise KeyError(f"{t} not found in index")
    return i
