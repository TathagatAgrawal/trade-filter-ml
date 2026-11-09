"""Tests for turning strategy states into events: firing policy, fill timing and exclusions."""

import pandas as pd
import pytest

from tests.helpers import make_bars
from tests.strategies.test_strategies import DONCHIAN_CLOSES
from trade_filter_ml.config import StrategyConfig
from trade_filter_ml.events.build import build_events, event_id
from trade_filter_ml.events.schema import validate_events_schema

BAR = pd.Timedelta(hours=1)
EDGE = StrategyConfig(name="donchian", params={"window": 3}, fire_on="edge")
LEVEL = StrategyConfig(name="donchian", params={"window": 3}, fire_on="level")
ALL_TIME = (pd.Timestamp("2000-01-01", tz="UTC"), pd.Timestamp("2100-01-01", tz="UTC"))


def events_for(
    bars: pd.DataFrame, cfg: StrategyConfig = EDGE, window: tuple = ALL_TIME
) -> pd.DataFrame:  # type: ignore[type-arg]
    """Build events with a short ATR window over the given time window."""
    return build_events(bars, cfg, atr_window=2, bar=BAR, start=window[0], end=window[1])


def signal_bars(events: pd.DataFrame, bars: pd.DataFrame) -> list[int]:
    """Return the bar positions at which events were signaled."""
    position = {t: i for i, t in enumerate(bars["open_time"])}
    return [position[t] for t in events["signal_time"]]


def test_edge_fires_when_state_turns_on_or_flips() -> None:
    """Edge firing emits the hand-worked Donchian signals at bars 4, 6 and 10 only."""
    bars = make_bars(DONCHIAN_CLOSES)
    events = events_for(bars)
    assert signal_bars(events, bars) == [4, 6, 10]
    assert list(events["side"]) == [1, -1, -1]


def test_level_fires_on_every_active_bar() -> None:
    """Level firing also emits bar 11, where the short condition still holds."""
    bars = make_bars(DONCHIAN_CLOSES)
    assert signal_bars(events_for(bars, LEVEL), bars) == [4, 6, 10, 11]


def test_entry_fills_at_next_bar_open() -> None:
    """``t0`` is the next bar's open time and the entry price is its open, not the signal close."""
    bars = make_bars(DONCHIAN_CLOSES)
    first = events_for(bars).iloc[0]
    assert first["t0"] == bars["open_time"].iloc[5]
    assert first["entry_price"] == bars["open"].iloc[5]
    assert (
        first["entry_price"] != bars["close"].iloc[4]
        or bars["open"].iloc[5] == bars["close"].iloc[4]
    )
    assert first["t0"] - first["signal_time"] == BAR


def test_atr_is_taken_at_the_signal_bar() -> None:
    """``atr_at_signal`` is the ATR value at the signal bar, not the entry bar."""
    from trade_filter_ml import indicators

    bars = make_bars(DONCHIAN_CLOSES)
    atr = indicators.atr(bars["high"], bars["low"], bars["close"], 2)
    assert events_for(bars).iloc[0]["atr_at_signal"] == pytest.approx(atr.iloc[4])


def test_signal_on_last_bar_is_dropped() -> None:
    """A signal with no next bar to fill at is not an event."""
    bars = make_bars(DONCHIAN_CLOSES[:11])  # ends on the bar-10 short signal
    assert signal_bars(events_for(bars), bars) == [4, 6]


@pytest.mark.parametrize("bar_index", [4, 5])
def test_filled_signal_or_entry_bar_is_dropped(bar_index: int) -> None:
    """A gap-filled signal bar (4) or entry bar (5) removes the bar-4 event."""
    bars = make_bars(DONCHIAN_CLOSES)
    bars.loc[bar_index, "is_filled"] = True
    assert 4 not in signal_bars(events_for(bars), bars)


def test_zero_volume_signal_bar_is_dropped() -> None:
    """A halted (zero-volume) signal bar does not produce an event."""
    bars = make_bars(DONCHIAN_CLOSES)
    bars.loc[6, ["volume", "taker_buy_base", "taker_buy_quote", "quote_volume"]] = 0.0
    assert 6 not in signal_bars(events_for(bars), bars)


def test_time_window_filters_on_signal_bar() -> None:
    """Only signals whose bar opens inside ``[start, end)`` are kept."""
    bars = make_bars(DONCHIAN_CLOSES)
    window = (bars["open_time"].iloc[5], bars["open_time"].iloc[10])
    assert signal_bars(events_for(bars, window=window), bars) == [6]


def test_warmup_bars_never_fire() -> None:
    """Signals inside the strategy warm-up are suppressed."""
    bars = make_bars(DONCHIAN_CLOSES)
    cfg = StrategyConfig(name="donchian", params={"window": 3})
    events = build_events(bars, cfg, atr_window=6, bar=BAR, start=ALL_TIME[0], end=ALL_TIME[1])
    assert signal_bars(events, bars) == [6, 10]


def test_multiple_symbols_and_ids() -> None:
    """Events are built per symbol, sorted by time, with deterministic unique ids."""
    a = make_bars(DONCHIAN_CLOSES, symbol="AUSDT")
    b = make_bars(DONCHIAN_CLOSES, symbol="BUSDT")
    events = events_for(pd.concat([a, b], ignore_index=True))
    assert len(events) == 6
    assert events["event_id"].is_unique
    first = events.iloc[0]
    assert first["event_id"] == event_id("donchian", first["symbol"], first["signal_time"])
    validate_events_schema(events)
