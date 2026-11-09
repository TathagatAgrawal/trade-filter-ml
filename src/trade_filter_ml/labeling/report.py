"""Dataset size and balance report per strategy, required before any modeling."""

import pandas as pd


def label_summary(events: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Return raw count, effective sample size, class balance and exit mix per strategy."""
    joined = events[["event_id", "strategy"]].merge(labels, on="event_id")
    grouped = joined.groupby("strategy")
    summary = pd.DataFrame(
        {
            "events": grouped.size(),
            "effective_n": grouped["uniqueness"].sum(),
            "mean_uniqueness": grouped["uniqueness"].mean(),
            "positive_rate": grouped["label"].mean(),
        }
    )
    exits = pd.crosstab(joined["strategy"], joined["exit_reason"], normalize="index")
    exits.columns = [f"exit_{c}" for c in exits.columns]
    return summary.join(exits)


def to_markdown(summary: pd.DataFrame, mismatch: dict[str, dict[str, float]], title: str) -> str:
    """Render the label summary and backend mismatch rates as Markdown."""
    lines = [
        f"# {title}",
        "",
        "Effective n is the sum of average uniqueness, the number of independent trades the "
        "overlapping sample is worth.",
        "",
        summary.to_markdown(floatfmt=".3f"),
        "",
        "## Backend agreement (fynance close-based vs reference path-aware)",
        "",
        "| Strategy | Events compared | Label differs | Exit reason differs | Exit time differs |",
        "| --- | --- | --- | --- | --- |",
    ]
    lines += [
        f"| {name} | {m['n']} | {m['label']:.1%} | {m['exit_reason']:.1%} | {m['t1']:.1%} |"
        for name, m in mismatch.items()
    ]
    return "\n".join(lines) + "\n"
