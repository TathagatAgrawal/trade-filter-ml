"""Signal counts per strategy, symbol, year and side, checked against the brief's targets."""

import pandas as pd

# Brief: at least 1,500 dev events per strategy and 10,000 across all strategy-instrument pairs.
MIN_EVENTS_PER_STRATEGY = 1_500
MIN_EVENTS_TOTAL = 10_000


def count_table(events: pd.DataFrame) -> pd.DataFrame:
    """Return event counts by strategy and symbol, with long/short and per-year columns."""
    frame = events.assign(
        year=events["signal_time"].dt.year,
        side_name=events["side"].map({1: "long", -1: "short"}),
    )
    by_side = pd.crosstab([frame["strategy"], frame["symbol"]], frame["side_name"])
    by_year = pd.crosstab([frame["strategy"], frame["symbol"]], frame["year"])
    by_year.columns = [str(c) for c in by_year.columns]
    table = by_side.join(by_year)
    table.insert(0, "events", by_side.sum(axis=1))
    return table


def strategy_totals(events: pd.DataFrame) -> pd.DataFrame:
    """Return per-strategy totals, long share, and whether the per-strategy target is met."""
    totals = events.groupby("strategy").agg(
        events=("event_id", "size"), long_share=("side", lambda s: float((s == 1).mean()))
    )
    totals["meets_target"] = totals["events"] >= MIN_EVENTS_PER_STRATEGY
    return totals


def to_markdown(events: pd.DataFrame, title: str) -> str:
    """Render the count tables and target checks as Markdown."""
    totals = strategy_totals(events)
    n_total = int(totals["events"].sum())
    lines = [
        f"# {title}",
        "",
        f"Total events: {n_total} (target across all strategies and instruments: "
        f">= {MIN_EVENTS_TOTAL}; this report covers only the strategies listed).",
        "",
        "## Per strategy",
        "",
        totals.to_markdown(floatfmt=".2f"),
        "",
        f"Per-strategy target: >= {MIN_EVENTS_PER_STRATEGY} dev events.",
        "",
        "## By strategy and symbol",
        "",
        count_table(events).to_markdown(),
        "",
    ]
    return "\n".join(lines)
