"""Triple-barrier outcomes checked on hand-worked trades, for both backends."""

import numpy as np
import pandas as pd
import pytest

from tests.helpers import make_bars
from trade_filter_ml.config import LabelingConfig
from trade_filter_ml.labeling.barriers import reference_outcome, reference_outcomes

BAR = pd.Timedelta(hours=1)
CFG = LabelingConfig(backend="reference", vertical_bars=5)


def arrays(*rows: tuple[float, float, float, float]) -> tuple[np.ndarray, ...]:
    """Turn ``(open, high, low, close)`` rows into four arrays."""
    o, h, lo, c = (np.array(col, dtype=float) for col in zip(*rows, strict=True))
    return o, h, lo, c


# A long entered at 100 with barriers ±2: target 102, stop 98.
@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        # Target touched by bar 2's high (102.5): exit at the target price.
        (
            [(100, 101, 99.5, 100.5), (100.5, 101.5, 100, 101), (101, 102.5, 100.5, 102)],
            (2, "tp", 102.0),
        ),
        # Stop touched by bar 1's low (97.9): exit at the stop price.
        (
            [(100, 101, 99.5, 100.5), (100.5, 100.8, 97.9, 98.5), (98.5, 99, 98, 98.8)],
            (1, "sl", 98.0),
        ),
        # Neither touched: exit at the last close.
        (
            [(100, 101, 99.5, 100.5), (100.5, 101.5, 99, 101), (101, 101.8, 100, 100.7)],
            (2, "vertical", 100.7),
        ),
        # Bar 1 opens at 97, already through the stop: fill at the open, not the stop.
        ([(100, 101, 99.5, 99.8), (97, 98, 96.5, 97.5), (97.5, 99, 97, 98.5)], (1, "sl", 97.0)),
    ],
    ids=["target", "stop", "vertical", "gap-through-stop"],
)
def test_reference_long_trades(rows: list, expected: tuple) -> None:  # type: ignore[type-arg]
    """Hand-worked long trades resolve to the expected bar, reason and price."""
    assert reference_outcome(1, 100.0, 2.0, 2.0, *arrays(*rows), "stop_first") == expected


def test_reference_short_trade_mirrors_barriers() -> None:
    """A short entered at 100 takes profit at 98 when the low reaches it."""
    rows = [(100, 100.5, 99, 99.5), (99.5, 100, 97.9, 98.2)]
    assert reference_outcome(-1, 100.0, 2.0, 2.0, *arrays(*rows), "stop_first") == (1, "tp", 98.0)


def test_tie_rule_decides_bars_touching_both_barriers() -> None:
    """A bar spanning 97.5-102.5 touches both barriers; the tie rule picks the outcome."""
    rows = [(100, 102.5, 97.5, 100)]
    assert reference_outcome(1, 100.0, 2.0, 2.0, *arrays(*rows), "stop_first") == (0, "sl", 98.0)
    assert reference_outcome(1, 100.0, 2.0, 2.0, *arrays(*rows), "target_first") == (0, "tp", 102.0)


def test_asymmetric_barriers() -> None:
    """Target and stop widths are independent (target 103, stop 99)."""
    rows = [(100, 102.5, 99.5, 102)]
    assert reference_outcome(1, 100.0, 3.0, 1.0, *arrays(*rows), "stop_first") == (
        0,
        "vertical",
        102.0,
    )


def hand_event(bars: pd.DataFrame, signal: int, side: int, atr: float) -> pd.DataFrame:
    """Return one event signaled on bar ``signal`` and entered at the next bar's open."""
    return pd.DataFrame(
        {
            "event_id": ["e1"],
            "strategy": ["donchian"],
            "symbol": [bars["symbol"].iloc[0]],
            "signal_time": [bars["open_time"].iloc[signal]],
            "t0": [bars["open_time"].iloc[signal + 1]],
            "side": np.array([side], dtype=np.int8),
            "entry_price": [bars["open"].iloc[signal + 1]],
            "atr_at_signal": [atr],
        }
    )


# Closes after the bar-0 signal; with spread 0.1 the first bar whose high reaches 101.5 is bar 4.
TRENDING = [100, 100, 100.5, 101, 103, 103, 103, 103]


def test_reference_outcomes_report_exit_bar_close_time() -> None:
    """``t1`` is the close time of the exit bar (bar 4 opens at 04:00, closes at 05:00)."""
    bars = make_bars(TRENDING, spread=0.1)
    out = reference_outcomes(hand_event(bars, 0, 1, 1.0), bars, CFG, BAR)
    assert out.iloc[0]["exit_reason"] == "tp"
    assert out.iloc[0]["exit_price"] == pytest.approx(101.5)
    assert out.iloc[0]["t1"] == bars["open_time"].iloc[4] + BAR


def test_events_without_a_full_window_are_dropped() -> None:
    """An event whose 5-bar holding window runs past the data is not labeled."""
    bars = make_bars(TRENDING, spread=0.1)
    assert reference_outcomes(hand_event(bars, 3, 1, 1.0), bars, CFG, BAR).empty


@pytest.mark.isolated
def test_fynance_backend_uses_closes() -> None:
    """The fynance backend exits at bar 4's close (103 vs signal close 100: +3% > 1.5%)."""
    from trade_filter_ml.labeling.barriers import fynance_outcomes

    bars = make_bars(TRENDING, spread=0.1)
    out = fynance_outcomes(
        hand_event(bars, 0, 1, 1.0), bars, CFG.model_copy(update={"backend": "fynance"}), BAR
    )
    row = out.iloc[0]
    assert (row["exit_reason"], row["exit_price"]) == ("tp", 103.0)
    assert row["t1"] == bars["open_time"].iloc[4] + BAR


@pytest.mark.isolated
def test_fynance_backend_maps_short_outcomes() -> None:
    """For a short, the price rising through the upper barrier is a stop, not a target."""
    from trade_filter_ml.labeling.barriers import fynance_outcomes

    bars = make_bars(TRENDING, spread=0.1)
    out = fynance_outcomes(
        hand_event(bars, 0, -1, 1.0), bars, CFG.model_copy(update={"backend": "fynance"}), BAR
    )
    assert out.iloc[0]["exit_reason"] == "sl"


@pytest.mark.isolated
def test_fynance_backend_rejects_asymmetric_barriers() -> None:
    """The library scales both barriers by one volatility, so asymmetric widths are refused."""
    from trade_filter_ml.labeling.barriers import fynance_outcomes

    bars = make_bars(TRENDING, spread=0.1)
    cfg = LabelingConfig(backend="fynance", vertical_bars=5, pt_mult=2.0, sl_mult=1.0)
    with pytest.raises(ValueError, match="pt_mult == sl_mult"):
        fynance_outcomes(hand_event(bars, 0, 1, 1.0), bars, cfg, BAR)
