"""Data-quality checks on cleaned bars, reported per symbol and period.

Structural problems (schema violations, unsorted or misaligned timestamps, inconsistent OHLC,
taker volume above total volume) are errors. Gaps, zero-volume bars and extreme returns are
warnings. For the holdout period only counts are reported, never timestamps of extreme returns,
so the quality report leaks nothing about holdout price behavior beyond data completeness.
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pandera.errors

from trade_filter_ml.data.schema import validate_bars_schema

Severity = Literal["error", "warning"]


@dataclass(frozen=True)
class Issue:
    """One failed check."""

    severity: Severity
    symbol: str
    check: str
    message: str
    count: int = 0


@dataclass(frozen=True)
class SymbolSummary:
    """Headline statistics for one symbol within the validated period."""

    symbol: str
    n_bars: int
    first_open_time: str
    last_open_time: str
    n_filled: int
    longest_gap_bars: int
    n_zero_volume: int
    n_extreme_returns: int


@dataclass
class QualityReport:
    """All issues and summaries for one validation run."""

    label: str
    summaries: list[SymbolSummary] = field(default_factory=list)
    issues: list[Issue] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """Return whether no errors (warnings allowed) were found."""
        return not any(i.severity == "error" for i in self.issues)

    def to_markdown(self) -> str:
        """Render the report as a Markdown document."""
        lines = [
            f"# Data quality: {self.label}",
            "",
            f"Status: {'OK' if self.ok else 'ERRORS'}",
            "",
        ]
        lines += [
            "| Symbol | Bars | First | Last | Filled | Longest gap | Zero volume | Extreme returns "
            "|",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        lines += [
            f"| {s.symbol} | {s.n_bars} | {s.first_open_time} | {s.last_open_time} | {s.n_filled} "
            f"| {s.longest_gap_bars} | {s.n_zero_volume} | {s.n_extreme_returns} |"
            for s in self.summaries
        ]
        if self.issues:
            lines += ["", "## Issues", ""]
            lines += [
                f"- **{i.severity}** `{i.symbol}` {i.check}: {i.message}" for i in self.issues
            ]
        return "\n".join(lines) + "\n"


def longest_run(mask: np.ndarray) -> int:
    """Return the length of the longest run of ``True`` values in a boolean array."""
    if not mask.any():
        return 0
    padded = np.concatenate([[0], mask.astype(np.int8), [0]])
    edges = np.flatnonzero(np.diff(padded))
    return int((edges[1::2] - edges[::2]).max())


def _check_symbol(
    frame: pd.DataFrame, symbol: str, bar: pd.Timedelta, outlier: float, detail: bool
) -> tuple[SymbolSummary, list[Issue]]:
    """Run all checks for one symbol's bars."""
    issues: list[Issue] = []
    times = frame["open_time"]

    def add(severity: Severity, check: str, message: str, count: int = 0) -> None:
        """Record an issue for this symbol."""
        issues.append(Issue(severity, symbol, check, message, count))

    if not times.is_monotonic_increasing or times.duplicated().any():
        add("error", "ordering", "open_time is not strictly increasing")
    steps = times.diff().dropna()
    if (steps != bar).any():
        add("error", "grid", f"{int((steps != bar).sum())} steps differ from {bar}")
    if ((times.dt.floor(bar)) != times).any():
        add("error", "alignment", f"open_time not aligned to {bar}")

    o, h, lo, c = (frame[k].to_numpy() for k in ("open", "high", "low", "close"))
    bad_ohlc = (lo > np.minimum(o, c)) | (h < np.maximum(o, c)) | (lo > h)
    if bad_ohlc.any():
        add("error", "ohlc", "low/high inconsistent with open/close", int(bad_ohlc.sum()))
    bad_taker = (frame["taker_buy_base"] > frame["volume"] * (1 + 1e-9)).to_numpy()
    if bad_taker.any():
        add("error", "taker_volume", "taker buy volume exceeds total volume", int(bad_taker.sum()))

    filled = frame["is_filled"].to_numpy()
    longest = longest_run(filled)
    if filled.any():
        add("warning", "gaps", f"{int(filled.sum())} filled bars; longest gap {longest} bars")
    zero_volume = ((frame["volume"] == 0) & ~frame["is_filled"]).to_numpy()
    if zero_volume.any():
        add("warning", "zero_volume", "real bars with zero volume", int(zero_volume.sum()))

    log_ret = np.log(frame["close"]).diff().abs().to_numpy()
    extreme = np.nan_to_num(log_ret) > outlier
    if extreme.any():
        where = (
            ", ".join(str(t) for t in times[extreme].head(10))
            if detail
            else "timestamps withheld for holdout"
        )
        add("warning", "extreme_returns", f"|log return| > {outlier}: {where}", int(extreme.sum()))

    summary = SymbolSummary(
        symbol=symbol,
        n_bars=len(frame),
        first_open_time=str(times.iloc[0]) if len(frame) else "",
        last_open_time=str(times.iloc[-1]) if len(frame) else "",
        n_filled=int(filled.sum()),
        longest_gap_bars=longest,
        n_zero_volume=int(zero_volume.sum()),
        n_extreme_returns=int(extreme.sum()),
    )
    return summary, issues


def validate_bars(
    bars: pd.DataFrame,
    bar: pd.Timedelta,
    *,
    label: str,
    outlier_log_return: float = 0.25,
    detail: bool = True,
) -> QualityReport:
    """Run all data-quality checks on ``bars`` and return the report."""
    report = QualityReport(label=label)
    try:
        validate_bars_schema(bars)
    except pandera.errors.SchemaError as exc:
        report.issues.append(Issue("error", "*", "schema", str(exc).splitlines()[0]))
    for symbol, frame in bars.groupby("symbol", sort=True):
        summary, issues = _check_symbol(
            frame.reset_index(drop=True), str(symbol), bar, outlier_log_return, detail
        )
        report.summaries.append(summary)
        report.issues.extend(issues)
    return report


def write_report(report: QualityReport, out_dir: Path) -> tuple[Path, Path]:
    """Write the report as JSON and Markdown; return both paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / report.label
    json_path, md_path = stem.with_suffix(".json"), stem.with_suffix(".md")
    payload = {"label": report.label, "ok": report.ok, **asdict(report)}
    json_path.write_text(json.dumps(payload, indent=2))
    md_path.write_text(report.to_markdown())
    return json_path, md_path
