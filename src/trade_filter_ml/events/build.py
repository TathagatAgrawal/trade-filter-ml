"""Turn strategy signal states into signal events.

For each symbol: compute the strategy's state, decide which bars fire (``edge``: the state turns
on or flips side; ``level``: every non-zero bar), and drop bars that cannot produce an honest
trade: inside the warm-up, on a synthesized gap bar or a zero-volume (halted) bar, or whose next
bar, where the entry fills, is missing, synthesized or halted. Entry is the next bar's open, never
the signal bar's close. Only signals whose bar opens in ``[start, end)`` are kept.
"""

import hashlib

import numpy as np
import pandas as pd

from trade_filter_ml import indicators
from trade_filter_ml.config import StrategyConfig
from trade_filter_ml.data.schema import TIME_DTYPE
from trade_filter_ml.events.schema import EVENT_COLUMNS, validate_events_schema
from trade_filter_ml.strategies import Strategy, build_strategy


def event_id(strategy: str, symbol: str, signal_time: pd.Timestamp) -> str:
    """Return a deterministic id for one event."""
    key = f"{strategy}|{symbol}|{signal_time.isoformat()}"
    return hashlib.sha1(key.encode()).hexdigest()[:16]


def firing_mask(state: pd.Series, fire_on: str) -> np.ndarray:
    """Return which bars fire under the ``edge`` or ``level`` policy."""
    values = state.to_numpy()
    if fire_on == "level":
        return np.asarray(values != 0)
    previous = np.concatenate([[0], values[:-1]])
    return np.asarray((values != 0) & (values != previous))


def tradable_mask(bars: pd.DataFrame) -> np.ndarray:
    """Return which bars are real, traded bars (not gap-filled, not zero-volume)."""
    return (~bars["is_filled"] & (bars["volume"] > 0)).to_numpy()


def symbol_events(
    strategy: Strategy,
    cfg: StrategyConfig,
    bars: pd.DataFrame,
    *,
    atr_window: int,
    bar: pd.Timedelta,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    """Build the events of one strategy on one symbol's bars (sorted, single symbol)."""
    bars = bars.reset_index(drop=True)
    symbol = str(bars["symbol"].iloc[0])
    state = strategy.signal_state(bars)
    atr = indicators.atr(bars["high"], bars["low"], bars["close"], atr_window).to_numpy()

    n = len(bars)
    times = bars["open_time"]
    tradable = tradable_mask(bars)
    next_tradable = np.concatenate([tradable[1:], [False]])
    next_contiguous = np.concatenate([(times.diff().iloc[1:] == bar).to_numpy(), [False]])
    in_window = ((times >= start) & (times < end)).to_numpy()
    after_warmup = np.arange(n) >= max(strategy.warmup_bars, atr_window)

    keep = (
        firing_mask(state, cfg.fire_on)
        & tradable
        & next_tradable
        & next_contiguous
        & in_window
        & after_warmup
        & np.isfinite(atr)
        & (atr > 0)
    )
    idx = np.flatnonzero(keep)
    signal_times = times.iloc[idx].reset_index(drop=True)
    events = pd.DataFrame(
        {
            "event_id": [event_id(cfg.name, symbol, t) for t in signal_times],
            "strategy": cfg.name,
            "symbol": symbol,
            "signal_time": signal_times.astype(TIME_DTYPE),
            "t0": times.iloc[idx + 1].reset_index(drop=True).astype(TIME_DTYPE),
            "side": state.to_numpy()[idx].astype(np.int8),
            "entry_price": bars["open"].to_numpy()[idx + 1].astype(float),
            "atr_at_signal": atr[idx].astype(float),
        }
    )
    return events


def build_events(
    bars: pd.DataFrame,
    cfg: StrategyConfig,
    *,
    atr_window: int,
    bar: pd.Timedelta,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    """Build validated events of one strategy across every symbol in ``bars``."""
    strategy = build_strategy(cfg)
    frames = [
        symbol_events(
            strategy,
            cfg,
            group.sort_values("open_time"),
            atr_window=atr_window,
            bar=bar,
            start=start,
            end=end,
        )
        for _, group in bars.groupby("symbol", sort=True)
    ]
    events = pd.concat(frames, ignore_index=True)[list(EVENT_COLUMNS)]
    events = events.sort_values(["signal_time", "symbol"], ignore_index=True)
    return validate_events_schema(events)
