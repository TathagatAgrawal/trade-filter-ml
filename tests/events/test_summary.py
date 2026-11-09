"""Tests for event-count summaries and the artifact store."""

from pathlib import Path

import pandas as pd

from tests.events.test_build import events_for
from tests.helpers import make_bars
from tests.strategies.test_strategies import DONCHIAN_CLOSES
from trade_filter_ml.artifacts import artifact_path, read_artifact, stable_hash, write_artifact
from trade_filter_ml.events.summary import count_table, strategy_totals, to_markdown


def sample_events() -> pd.DataFrame:
    """Return events on two symbols from the hand-checked Donchian series."""
    a = make_bars(DONCHIAN_CLOSES, symbol="AUSDT")
    b = make_bars(DONCHIAN_CLOSES, symbol="BUSDT")
    return events_for(pd.concat([a, b], ignore_index=True))


def test_count_table_splits_by_side_and_year() -> None:
    """Counts per strategy and symbol add up, split into long/short and per-year columns."""
    table = count_table(sample_events())
    row = table.loc[("donchian", "AUSDT")]
    assert (row["events"], row["long"], row["short"], row["2024"]) == (3, 1, 2, 3)


def test_strategy_totals_flag_the_target() -> None:
    """A strategy with a handful of events is flagged as missing the per-strategy target."""
    totals = strategy_totals(sample_events())
    assert totals.loc["donchian", "events"] == 6
    assert not totals.loc["donchian", "meets_target"]
    assert "Per-strategy target" in to_markdown(sample_events(), "Test")


def test_artifact_round_trip_and_key_stability(tmp_path: Path) -> None:
    """Artifacts round-trip, and their key ignores dict ordering but not content."""
    assert stable_hash({"a": 1, "b": 2}) == stable_hash({"b": 2, "a": 1})
    assert stable_hash({"a": 1}) != stable_hash({"a": 2})
    events = sample_events()
    path = write_artifact(events, artifact_path(tmp_path, "events", "donchian", {"x": 1}), {"x": 1})
    pd.testing.assert_frame_equal(read_artifact(path), events)
    assert path.with_suffix(".json").exists()
