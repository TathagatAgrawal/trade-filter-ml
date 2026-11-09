"""Tests for the data-quality checks."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from trade_filter_ml.data.validate import longest_run, validate_bars, write_report
from trade_filter_ml.synthetic import SyntheticConfig, generate

BAR = pd.Timedelta(hours=1)


@pytest.fixture(scope="module")
def bars() -> pd.DataFrame:
    """Return a small, clean synthetic bars frame."""
    return generate(SyntheticConfig(n_bars=500, symbols=("AUSDT", "BUSDT"))).bars


def checks(report_issues: list) -> set[tuple[str, str]]:  # type: ignore[type-arg]
    """Return the ``(severity, check)`` pairs of a report's issues."""
    return {(i.severity, i.check) for i in report_issues}


def test_clean_bars_pass(bars: pd.DataFrame) -> None:
    """Well-formed bars produce no issues."""
    report = validate_bars(bars, BAR, label="dev")
    assert report.ok and report.issues == []
    assert [s.symbol for s in report.summaries] == ["AUSDT", "BUSDT"]


def test_inconsistent_ohlc_is_an_error(bars: pd.DataFrame) -> None:
    """A high below the close is a structural error."""
    broken = bars.copy()
    broken.loc[3, "high"] = broken.loc[3, "close"] * 0.5
    report = validate_bars(broken, BAR, label="dev")
    assert not report.ok
    assert ("error", "ohlc") in checks(report.issues)


def test_gaps_and_zero_volume_are_warnings(bars: pd.DataFrame) -> None:
    """Filled bars and real zero-volume bars are reported as warnings, not errors."""
    frame = bars.copy()
    frame.loc[10:12, "is_filled"] = True
    frame.loc[20, "volume"] = 0.0
    frame.loc[20, "taker_buy_base"] = 0.0
    report = validate_bars(frame, BAR, label="dev")
    assert report.ok
    assert {("warning", "gaps"), ("warning", "zero_volume")} <= checks(report.issues)
    assert report.summaries[0].longest_gap_bars == 3


def test_holdout_report_withholds_extreme_return_timestamps(bars: pd.DataFrame) -> None:
    """Extreme returns are counted in both modes but timestamped only with ``detail``."""
    frame = bars.copy()
    frame.loc[50, ["open", "high", "low", "close"]] = frame.loc[50, "close"] * 2
    detailed = validate_bars(frame, BAR, label="dev", detail=True)
    withheld = validate_bars(frame, BAR, label="holdout", detail=False)
    msg_dev = next(i.message for i in detailed.issues if i.check == "extreme_returns")
    msg_hold = next(i.message for i in withheld.issues if i.check == "extreme_returns")
    assert str(frame.loc[50, "open_time"]) in msg_dev
    assert "withheld" in msg_hold and str(frame.loc[50, "open_time"]) not in msg_hold


def test_longest_run() -> None:
    """The longest run of True values is measured correctly."""
    assert longest_run(np.array([False, True, True, False, True])) == 2
    assert longest_run(np.zeros(4, dtype=bool)) == 0


def test_write_report_creates_json_and_markdown(bars: pd.DataFrame, tmp_path: Path) -> None:
    """Reports are written as both JSON and Markdown."""
    json_path, md_path = write_report(validate_bars(bars, BAR, label="dev"), tmp_path)
    assert json_path.exists() and md_path.read_text().startswith("# Data quality: dev")
