"""Write an experiment's results: summary, criteria, PBO/DSR, SHAP stability, equity curves."""

from pathlib import Path

import pandas as pd

from trade_filter_ml.features.selection import importance_stability

SUMMARY_COLUMNS = (
    "coverage",
    "unfiltered_expectancy_r",
    "ml_expectancy_r",
    "expectancy_diff",
    "expectancy_diff_low",
    "expectancy_diff_high",
    "random_percentile",
    "rule_expectancy_r",
    "expectancy_diff_2x",
    "unfiltered_sharpe",
    "ml_sharpe",
    "ml_max_drawdown",
    "unfiltered_max_drawdown",
    "cal_auc",
    "cal_log_loss",
    "ece",
    "permutation_auc",
    "feature_shift_auc",
    "cpcv_path_share",
    "deflated_sharpe",
    "tuning_score",
    "n_trials",
)


def summary_table(rows: dict[tuple[str, str], dict[str, float]]) -> pd.DataFrame:
    """Return one row per (scope, variant) with the headline columns that exist."""
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index = pd.MultiIndex.from_tuples(table.index, names=["scope", "variant"])
    return table[[c for c in SUMMARY_COLUMNS if c in table.columns]]


def criteria_table(criteria: dict[tuple[str, str], dict[str, bool | None]]) -> pd.DataFrame:
    """Return pass/fail/not-evaluated marks per (scope, variant)."""
    marks = {True: "pass", False: "FAIL", None: "n/a"}
    table = pd.DataFrame.from_dict(
        {k: {c: marks[v] for c, v in row.items()} for k, row in criteria.items()}, orient="index"
    )
    table.index = pd.MultiIndex.from_tuples(table.index, names=["scope", "variant"])
    return table


def plot_equity(daily: dict[str, pd.Series], title: str, path: Path) -> None:
    """Plot cumulative P&L curves on shared axes and save as PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5))
    for name, series in daily.items():
        ax.plot(series.index, series.cumsum(), label=name, linewidth=1.2)
    ax.axhline(0, color="grey", linewidth=0.6)
    ax.set_title(title)
    ax.set_ylabel("cumulative P&L (fraction of capital, not compounded)")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def write_report(
    out_dir: Path,
    title: str,
    description: str,
    summary: pd.DataFrame,
    criteria: pd.DataFrame,
    scope_stats: pd.DataFrame,
    shap: dict[tuple[str, str], pd.DataFrame],
    notes: list[str],
) -> Path:
    """Write ``summary.md`` plus CSVs into ``out_dir``; return the Markdown path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_dir / "summary.csv")
    criteria.to_csv(out_dir / "criteria.csv")
    scope_stats.to_csv(out_dir / "scope_stats.csv")
    lines = [
        f"# {title}",
        "",
        description,
        "",
        "Expectancy in R per trade; differences are ML minus unfiltered with stationary-bootstrap "
        "intervals; random percentile places the ML filter in the distribution of random filters "
        "at equal coverage; controls (permutation, feature shift) should show AUC near 0.5 or a "
        "drop.",
        "",
        "## Results",
        "",
        summary.T.to_markdown(floatfmt=".3f"),
        "",
        "## Pre-registered criteria",
        "",
        criteria.to_markdown(),
        "",
        "## Per-scope statistics",
        "",
        scope_stats.to_markdown(floatfmt=".3f"),
        "",
    ]
    for (scope, variant), frame in shap.items():
        stability = importance_stability(frame).head(15)
        stability.to_csv(out_dir / f"shap_{scope}_{variant}.csv")
        lines += [
            f"## SHAP stability: {scope} / {variant}",
            "",
            stability.to_markdown(floatfmt=".4f"),
            "",
        ]
    if notes:
        lines += ["## Notes", "", *[f"- {n}" for n in notes], ""]
    path = out_dir / "summary.md"
    path.write_text("\n".join(lines))
    return path
