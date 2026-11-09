"""Tests for cleaning raw kline archives into contract-conforming bars."""

import json
from pathlib import Path

import pandas as pd
import pytest

from tests.helpers import HOUR_MS, kline_row, write_archive
from trade_filter_ml.data.binance import symbol_dir
from trade_filter_ml.data.clean import (
    bars_path,
    clean,
    clean_symbol,
    manifest_path,
    parse_timestamps,
)
from trade_filter_ml.data.schema import validate_bars_schema

BAR = pd.Timedelta(hours=1)
DEC_2024_MS = 1733011200000  # 2024-12-01 00:00 UTC
JAN_2025_MS = 1735689600000  # 2025-01-01 00:00 UTC


def archive_path(raw: Path, symbol: str, frequency: str, key: str) -> Path:
    """Return the raw-store path of one archive."""
    return symbol_dir(raw, symbol, "1h") / frequency / f"{symbol}-1h-{key}.zip"


def test_parse_timestamps_handles_milliseconds_and_microseconds() -> None:
    """Pre-2025 millisecond and 2025+ microsecond values map to the right UTC instants."""
    raw = pd.Series([DEC_2024_MS, JAN_2025_MS * 1000])
    parsed = parse_timestamps(raw)
    assert list(parsed) == [
        pd.Timestamp("2024-12-01", tz="UTC"),
        pd.Timestamp("2025-01-01", tz="UTC"),
    ]


def test_clean_symbol_fills_gaps_and_marks_them(tmp_path: Path) -> None:
    """A missing hour is synthesized flat at the previous close with zero volume."""
    rows = [kline_row(DEC_2024_MS, 100.0), kline_row(DEC_2024_MS + 2 * HOUR_MS, 110.0)]
    path = write_archive(archive_path(tmp_path, "BTCUSDT", "monthly", "2024-12"), rows)
    bars, stats = clean_symbol("BTCUSDT", [(path, 0)], BAR)
    validate_bars_schema(bars)
    assert list(bars["is_filled"]) == [False, True, False]
    gap = bars.iloc[1]
    prev_close = bars.iloc[0]["close"]
    assert (gap["open"], gap["high"], gap["low"], gap["close"]) == (prev_close,) * 4
    assert gap["volume"] == 0 and gap["n_trades"] == 0
    assert stats.n_filled == 1


def test_clean_symbol_spans_the_timestamp_unit_change(tmp_path: Path) -> None:
    """Bars across the 2024/2025 boundary (ms then µs files) form one continuous grid."""
    last_dec = JAN_2025_MS - HOUR_MS
    dec = write_archive(
        archive_path(tmp_path, "BTCUSDT", "monthly", "2024-12"), [kline_row(last_dec)]
    )
    jan = write_archive(
        archive_path(tmp_path, "BTCUSDT", "monthly", "2025-01"),
        [kline_row(JAN_2025_MS, micros=True)],
    )
    bars, stats = clean_symbol("BTCUSDT", [(dec, 0), (jan, 0)], BAR)
    assert list(bars["open_time"]) == [
        pd.Timestamp("2024-12-31 23:00", tz="UTC"),
        pd.Timestamp("2025-01-01 00:00", tz="UTC"),
    ]
    assert stats.n_filled == 0


def test_monthly_wins_over_conflicting_daily(tmp_path: Path) -> None:
    """Identical overlaps are dropped; on conflicts the monthly archive's values are kept."""
    monthly = write_archive(
        archive_path(tmp_path, "BTCUSDT", "monthly", "2024-12"),
        [kline_row(DEC_2024_MS, 100.0), kline_row(DEC_2024_MS + HOUR_MS, 101.0)],
    )
    daily = write_archive(
        archive_path(tmp_path, "BTCUSDT", "daily", "2024-12-01"),
        [kline_row(DEC_2024_MS, 100.0), kline_row(DEC_2024_MS + HOUR_MS, 999.0)],
    )
    bars, stats = clean_symbol("BTCUSDT", [(monthly, 0), (daily, 1)], BAR)
    assert len(bars) == 2
    assert bars.iloc[1]["open"] == pytest.approx(101.0)
    assert stats.n_exact_duplicates == 1
    assert stats.n_conflicting_duplicates == 1


def test_header_row_is_tolerated(tmp_path: Path) -> None:
    """Archives with a CSV header parse the same as headerless ones."""
    path = write_archive(
        archive_path(tmp_path, "BTCUSDT", "monthly", "2024-12"),
        [kline_row(DEC_2024_MS)],
        header=True,
    )
    bars, _ = clean_symbol("BTCUSDT", [(path, 0)], BAR)
    assert bars.iloc[0]["open_time"] == pd.Timestamp("2024-12-01", tz="UTC")


def test_misaligned_bars_are_rejected(tmp_path: Path) -> None:
    """A bar not starting on the hour is a hard error."""
    path = write_archive(
        archive_path(tmp_path, "BTCUSDT", "monthly", "2024-12"), [kline_row(DEC_2024_MS + 1)]
    )
    with pytest.raises(ValueError, match="not aligned"):
        clean_symbol("BTCUSDT", [(path, 0)], BAR)


def test_clean_writes_versioned_output_and_refuses_overwrite(tmp_path: Path) -> None:
    """``clean`` writes bars and a manifest, and only overwrites with ``force``."""
    raw, out = tmp_path / "raw", tmp_path / "clean"
    for symbol in ("AAAUSDT", "BBBUSDT"):
        write_archive(
            archive_path(raw, symbol, "monthly", "2024-12"),
            [kline_row(DEC_2024_MS), kline_row(DEC_2024_MS + HOUR_MS)],
        )
    manifest = clean(("AAAUSDT", "BBBUSDT"), "1h", raw, out)
    bars = pd.read_parquet(bars_path(out, "1h"))
    validate_bars_schema(bars)
    assert len(bars) == manifest["n_rows"] == 4
    assert manifest["data_version"].startswith("v1-")
    assert len(manifest["sources"]) == 2
    assert json.loads(manifest_path(out).read_text())["output_sha256"] == manifest["output_sha256"]
    with pytest.raises(FileExistsError):
        clean(("AAAUSDT", "BBBUSDT"), "1h", raw, out)
    clean(("AAAUSDT", "BBBUSDT"), "1h", raw, out, force=True)
