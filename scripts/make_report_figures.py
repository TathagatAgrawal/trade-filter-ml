"""Build the experiment report's figures and result tables from the latest saved experiment runs.

Reads ``reports/experiments/<name>/<latest>/`` (summary.csv, predictions, SHAP) and the dev
datasets in ``data/derived/datasets``; writes PNGs to ``reports/figures`` and copies each
experiment's summary into ``reports/results``. It recomputes nothing that the runner reported
except quantities the report needs in another shape (cumulative R, random-filter draws, per-strategy
splits of the pooled model, the gross/net decomposition).

Usage: ``uv run python scripts/make_report_figures.py``
"""

import json
import shutil
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

from trade_filter_ml.backtest.ledger import build_ledger
from trade_filter_ml.evaluation.controls import random_filters, unfiltered
from trade_filter_ml.evaluation.stats import bootstrap_difference, daily_frame, expectancy

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "reports" / "experiments"
FIGURES = ROOT / "reports" / "figures"
RESULTS = ROOT / "reports" / "results"
ROUND_TRIP = 0.0014
STRATEGIES = {"donchian": "Donchian breakout", "bb_rsi": "Bollinger + RSI fade"}

# Reference palette (validated: first three slots pass all-pairs CVD checks in light mode).
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK_2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
DIVERGING = ["#1c5cab", "#86b6ef", "#f0efec", "#f0a3a2", "#c33a3a"]


def style() -> None:
    """Apply recessive axes, hairline grids and text inks to every figure."""
    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "font.family": "sans-serif",
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK_2,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlecolor": INK,
            "axes.edgecolor": AXIS,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelcolor": INK_2,
            "ytick.labelcolor": INK_2,
            "lines.linewidth": 2.0,
            "legend.frameon": False,
            "legend.fontsize": 9,
        }
    )


def latest(name: str) -> Path:
    """Return the newest run directory of an experiment."""
    return sorted((RUNS / name).iterdir())[-1]


def summary(name: str) -> pd.DataFrame:
    """Return an experiment's summary indexed by (scope, variant)."""
    return pd.read_csv(latest(name) / "summary.csv", index_col=[0, 1])


def dataset(strategy: str, scope: str = "dev") -> pd.DataFrame:
    """Return the newest dataset of a strategy for ``scope`` ("dev", or "full" from the final run).

    The scope is read from each artifact's JSON sidecar: dev datasets drop events whose 48-bar
    window crosses the dev end, so they are not the same as the dev rows of a full dataset.
    """
    candidates = []
    for path in (ROOT / "data/derived/datasets").glob(f"{strategy}-*.parquet"):
        payload = json.loads(path.with_suffix(".json").read_text())["payload"]
        found = payload["labels"]["events"].get("scope", "dev")
        shifted = payload["features"].get("shift_bars", 0)
        if found == scope and shifted == 0:
            candidates.append(path)
    return pd.read_parquet(max(candidates, key=lambda p: p.stat().st_mtime))


def oos(strategy: str, run: Path, variant: str, scope: str | None = None) -> pd.DataFrame:
    """Return a strategy's out-of-sample rows joined with a variant's predictions."""
    predictions = pd.read_parquet(run / f"predictions_{scope or strategy}_{variant}.parquet")
    data_scope = "full" if run.parent.name == "final" else "dev"
    return dataset(strategy, data_scope).merge(predictions, on="event_id")


def save(fig: plt.Figure, name: str) -> None:
    """Save a figure as PNG and close it."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def lift_interval(rows: pd.DataFrame, seed: int = 42) -> tuple[float, float, float]:
    """Return the expectancy lift (taken minus all) with a stationary-bootstrap 95% interval."""
    cols_e = ["event_id", "strategy", "symbol", "t0", "side"]
    cols_l = ["event_id", "t1", "net_return", "r_multiple"]
    start, end = rows["signal_time"].min().floor("D"), rows["t1"].max().ceil("D")
    ml = build_ledger(rows[cols_e], rows[cols_l], rows[["event_id", "take", "size"]], "ml")
    base = build_ledger(rows[cols_e], rows[cols_l], unfiltered(rows["event_id"]), "all")
    a, b = daily_frame(ml, 0.005, start, end), daily_frame(base, 0.005, start, end)
    interval = bootstrap_difference(a, b, expectancy, n_boot=1000, seed=seed)
    return interval.estimate, interval.low, interval.high


def fig_baseline() -> pd.DataFrame:
    """Figure 1: average R per trade before and after costs, unfiltered, whole dev period."""
    rows = []
    for key, label in STRATEGIES.items():
        table = dataset(key)
        net = table["r_multiple"]
        gross = net + ROUND_TRIP / table["risk"]
        rows.append(
            {
                "strategy": label,
                "trades": len(table),
                "gross_r": gross.mean(),
                "cost_r": (gross - net).mean(),
                "net_r": net.mean(),
                "win_rate": table["label"].mean(),
            }
        )
    frame = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    y = np.arange(len(frame))
    ax.barh(y + 0.2, frame["gross_r"], height=0.36, color=BLUE, label="before costs")
    ax.barh(y - 0.2, frame["net_r"], height=0.36, color=ORANGE, label="after costs")
    for i, r in frame.iterrows():
        ax.text(
            r["gross_r"] + (0.004 if r["gross_r"] >= 0 else -0.004),
            i + 0.2,
            f"{r['gross_r']:+.3f} R",
            va="center",
            ha="left" if r["gross_r"] >= 0 else "right",
            color=INK_2,
            fontsize=9,
        )
        ax.text(
            r["net_r"] - 0.004,
            i - 0.2,
            f"{r['net_r']:+.3f} R",
            va="center",
            ha="right",
            color=INK_2,
            fontsize=9,
        )
    ax.axvline(0, color=AXIS, linewidth=1)
    ax.set_yticks(y, frame["strategy"])
    ax.set_xlim(-0.24, 0.06)
    ax.set_xlabel("average result per trade, in R (1 R = the amount risked)")
    ax.set_title("Unfiltered strategies: about breakeven before costs, losing after")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper left")
    save(fig, "fig1_baseline_costs.png")
    return frame


def dot_interval(
    ax: plt.Axes, labels: list[str], est: np.ndarray, low: np.ndarray, high: np.ndarray, color: str
) -> None:
    """Draw estimates with 95% intervals as dots and whiskers, one row per label."""
    y = np.arange(len(labels))[::-1]
    ax.hlines(y, low, high, color=color, linewidth=2)
    ax.plot(est, y, "o", color=color, markersize=8, markeredgecolor=SURFACE, markeredgewidth=1.5)
    for yi, e in zip(y, est, strict=True):
        ax.text(e, yi + 0.22, f"{e:+.3f}", ha="center", va="bottom", fontsize=8, color=INK_2)
    ax.axvline(0, color=MUTED, linewidth=1, linestyle="--")
    ax.set_yticks(y, labels)
    ax.grid(axis="y", visible=False)


MODEL_NAMES = {
    "base_rate": "Base rate",
    "logreg_l1": "L1 logistic",
    "random_forest": "Random forest",
    "lightgbm": "LightGBM",
    "mlp": "Small MLP",
}


def fig_e1(e1: pd.DataFrame) -> None:
    """Figures 2-7: E1 lift, AUC vs controls, equity, random filters, calibration, SHAP."""
    run = latest("e1_model_family")
    models = list(MODEL_NAMES)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True)
    for ax, (key, label) in zip(axes, STRATEGIES.items(), strict=True):
        rows = e1.loc[key].loc[models]
        dot_interval(
            ax,
            [MODEL_NAMES[m] for m in models],
            rows["expectancy_diff"].to_numpy(),
            rows["expectancy_diff_low"].to_numpy(),
            rows["expectancy_diff_high"].to_numpy(),
            BLUE,
        )
        ax.set_title(label)
        ax.set_xlabel("change in average R per trade vs taking every trade")
    fig.suptitle(
        "E1: how much each model improves the average trade (dots) with 95% intervals (lines)",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    save(fig, "fig2_e1_lift.png")

    learners = ["random_forest", "lightgbm", "mlp"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharex=True)
    series = [
        ("cal_auc", "real labels", BLUE),
        ("permutation_auc", "shuffled labels (control)", ORANGE),
        ("feature_shift_auc", "features one bar stale (control)", AQUA),
    ]
    for ax, (key, label) in zip(axes, STRATEGIES.items(), strict=True):
        rows = e1.loc[key].loc[learners]
        y = np.arange(len(learners))[::-1]
        for offset, (col, name, color) in zip((0.22, 0.0, -0.22), series, strict=True):
            ax.plot(rows[col], y + offset, "o", color=color, markersize=8, label=name)
            for yi, v in zip(y + offset, rows[col], strict=True):
                ax.text(v + 0.002, yi, f"{v:.3f}", va="center", fontsize=8, color=INK_2)
        ax.axvline(0.5, color=MUTED, linewidth=1, linestyle="--")
        ax.set_yticks(y, [MODEL_NAMES[m] for m in learners])
        ax.set_xlim(0.48, 0.56)
        ax.set_title(label)
        ax.set_xlabel("AUC (0.5 = coin flip)")
        ax.grid(axis="y", visible=False)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(
        "E1: ranking skill is small; for Bollinger + RSI the controls score about as high",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "fig3_e1_auc_controls.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, (key, label) in zip(axes, STRATEGIES.items(), strict=True):
        base = oos(key, run, "random_forest").sort_values("t1")
        ax.plot(base["t1"], base["r_multiple"].cumsum(), color=MUTED, label="take every trade")
        for model, color in (("random_forest", BLUE), ("lightgbm", ORANGE)):
            rows = oos(key, run, model).sort_values("t1")
            taken = rows[rows["take"]]
            ax.plot(
                taken["t1"],
                (taken["r_multiple"] * taken["size"]).cumsum(),
                color=color,
                label=f"{MODEL_NAMES[model]} filter",
            )
        ax.axhline(0, color=AXIS, linewidth=1)
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.set_title(label)
        ax.set_ylabel("cumulative R")
    axes[0].legend(loc="lower left")
    fig.suptitle(
        "E1: filtering cuts cumulative losses by 40-70%, but neither strategy becomes profitable",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    save(fig, "fig4_e1_equity.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for ax, (key, label) in zip(axes, STRATEGIES.items(), strict=True):
        rows = oos(key, run, "random_forest")
        coverage = rows["take"].mean()
        r = rows["r_multiple"].to_numpy()
        draws = np.array(
            [
                r[d["take"].to_numpy()].mean()
                for d in random_filters(rows["event_id"], coverage, 2000, 42)
            ]
        )
        ax.hist(
            draws,
            bins=40,
            color=AXIS,
            edgecolor=SURFACE,
            linewidth=0.5,
            label="2,000 random filters",
        )
        actual = r[rows["take"].to_numpy()].mean()
        ax.axvline(actual, color=BLUE, linewidth=2.5, label="random forest filter")
        ax.text(
            actual, ax.get_ylim()[1] * 0.92, f" {actual:+.3f} R", color=INK_2, fontsize=9, va="top"
        )
        ax.set_title(f"{label} (keeps {coverage:.0%} of trades)")
        ax.set_xlabel("average R per trade of the trades kept")
        ax.grid(axis="x", visible=False)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(
        "E1: the model's choice beats every random choice of the same number of trades",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "fig5_e1_random_filters.png")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, (key, label) in zip(axes, STRATEGIES.items(), strict=True):
        rows = oos(key, run, "lightgbm")
        bins = pd.qcut(rows["proba_cal"], 8, duplicates="drop")
        grouped = rows.groupby(bins, observed=True).agg(
            p=("proba_cal", "mean"), hit=("label", "mean"), n=("label", "size")
        )
        ax.plot(
            [0.3, 0.7],
            [0.3, 0.7],
            color=MUTED,
            linewidth=1,
            linestyle="--",
            label="perfect calibration",
        )
        ax.plot(grouped["p"], grouped["hit"], "o-", color=BLUE, markersize=8, label="LightGBM")
        ax.set_xlim(0.3, 0.7)
        ax.set_ylim(0.3, 0.7)
        ax.set_title(label)
        ax.set_xlabel("predicted chance of a winning trade")
    axes[0].set_ylabel("actual share of winning trades")
    axes[0].legend(loc="upper left")
    fig.suptitle(
        "E1: predicted chances are roughly right but spread too wide",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    save(fig, "fig6_e1_calibration.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, (key, label) in zip(axes, STRATEGIES.items(), strict=True):
        shap = pd.read_csv(run / f"shap_{key}_lightgbm.csv", index_col=0).head(10)[::-1]
        ax.barh([n.replace("__", ": ") for n in shap.index], shap["mean"], color=BLUE, height=0.6)
        ax.set_title(label)
        ax.set_xlabel("average influence on the prediction (mean |SHAP|)")
        ax.grid(axis="y", visible=False)
    fig.suptitle(
        "E1: what LightGBM looks at most (top 10 features)", fontsize=11, fontweight="bold"
    )
    fig.tight_layout()
    save(fig, "fig7_e1_shap.png")


def two_series_intervals(
    ax: plt.Axes, labels: list[str], series: list[tuple[str, str, np.ndarray]]
) -> None:
    """Draw up to two (name, color, rows of [est, low, high]) dot-interval series on shared rows."""
    y = np.arange(len(labels))[::-1]
    offsets = (0.15, -0.15) if len(series) == 2 else (0.0,)
    for (name, color, values), offset in zip(series, offsets, strict=True):
        ax.hlines(y + offset, values[:, 1], values[:, 2], color=color, linewidth=2)
        ax.plot(
            values[:, 0],
            y + offset,
            "o",
            color=color,
            markersize=8,
            markeredgecolor=SURFACE,
            markeredgewidth=1.5,
            label=name,
        )
        for yi, e, hi in zip(y + offset, values[:, 0], values[:, 2], strict=True):
            ax.text(hi + 0.002, yi, f"{e:+.3f}", ha="left", va="center", fontsize=8, color=INK_2)
    ax.axvline(0, color=MUTED, linewidth=1, linestyle="--")
    ax.set_yticks(y, labels)
    ax.grid(axis="y", visible=False)


def intervals(frame: pd.DataFrame) -> np.ndarray:
    """Return [estimate, low, high] rows from summary columns."""
    return frame[["expectancy_diff", "expectancy_diff_low", "expectancy_diff_high"]].to_numpy()


def fig_e2(e2: pd.DataFrame) -> None:
    """Figure 8: lift as feature groups are added."""
    steps = ["g1_classic", "g2_vol_trend", "g3_volume", "g4_state", "g5_all"]
    labels = [
        "classic indicators",
        "+ volatility, trend/noise",
        "+ volume and flow",
        "+ strategy state",
        "all 44 features",
    ]
    fig, ax = plt.subplots(figsize=(8, 4))
    two_series_intervals(
        ax,
        labels,
        [
            (STRATEGIES[k], c, intervals(e2.loc[k].loc[steps]))
            for k, c in (("donchian", BLUE), ("bb_rsi", ORANGE))
        ],
    )
    ax.set_xlabel("change in average R per trade vs taking every trade")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    ax.set_title("E2: lift as feature groups are added one step at a time (LightGBM)")
    save(fig, "fig8_e2_feature_groups.png")


def fig_e3() -> pd.DataFrame:
    """Figure 9: each strategy's own model vs one model pooled across strategies."""
    run = latest("e3_training_scope")
    rows = []
    for key in STRATEGIES:
        own = oos(key, run, "per_strategy")
        pooled = oos(key, run, "pooled", scope="pooled")
        rows.append(
            {
                "strategy": key,
                "own": lift_interval(own),
                "pooled": lift_interval(pooled),
                "own_coverage": own["take"].mean(),
                "pooled_coverage": pooled["take"].mean(),
            }
        )
    fig, ax = plt.subplots(figsize=(8, 3))
    two_series_intervals(
        ax,
        [STRATEGIES[r["strategy"]] for r in rows],
        [
            ("one model per strategy", BLUE, np.array([r["own"] for r in rows])),
            ("one pooled model", ORANGE, np.array([r["pooled"] for r in rows])),
        ],
    )
    ax.set_xlabel("change in average R per trade vs taking every trade")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2)
    ax.set_title("E3: separate models vs one model shared by both strategies")
    save(fig, "fig9_e3_scope.png")
    return pd.DataFrame(
        [
            {
                "strategy": r["strategy"],
                "scope": scope,
                "lift": r[scope][0],
                "low": r[scope][1],
                "high": r[scope][2],
                "coverage": r[f"{scope}_coverage"],
            }
            for r in rows
            for scope in ("own", "pooled")
        ]
    )


def fig_e4(e4: pd.DataFrame) -> pd.DataFrame:
    """Figure 10: calibrator x decision rule heatmap of lift per strategy."""
    frame = e4.reset_index()
    frame["calibrator"] = frame["variant"].str.extract(r"calibrator=(\w+?)_decision")[0]
    frame["decision"] = frame["variant"].str.extract(r"decision=(\w+?)-")[0]
    cal_order, dec_order = (
        ["none", "platt", "isotonic"],
        ["fixed_threshold", "top_quantile", "linear_size"],
    )
    dec_labels = ["fixed threshold\n(p >= 0.5)", "top half\nof signals", "size grows\nwith p"]
    limit = float(np.nanmax(np.abs(frame["expectancy_diff"]))) or 0.01
    cmap = mpl.colors.LinearSegmentedColormap.from_list("div", DIVERGING[::-1])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, (key, label) in zip(axes, STRATEGIES.items(), strict=True):
        sub = frame[frame["scope"] == key]
        grid = sub.pivot_table(
            index="calibrator", columns="decision", values="expectancy_diff"
        ).loc[cal_order, dec_order]
        low = sub.pivot_table(
            index="calibrator", columns="decision", values="expectancy_diff_low"
        ).loc[cal_order, dec_order]
        cover = sub.pivot_table(index="calibrator", columns="decision", values="coverage").loc[
            cal_order, dec_order
        ]
        ax.imshow(grid.to_numpy(), cmap=cmap, vmin=-limit, vmax=limit)
        for i in range(3):
            for j in range(3):
                mark = " *" if low.iloc[i, j] > 0 else ""
                ax.text(
                    j,
                    i,
                    f"{grid.iloc[i, j]:+.3f}{mark}\nkeeps {cover.iloc[i, j]:.0%}",
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    # White ink on the darkest third of the scale, where black text fades.
                    color="#ffffff" if abs(grid.iloc[i, j]) > 0.6 * limit else INK,
                )
        ax.set_xticks(range(3), dec_labels, fontsize=8.5)
        ax.set_yticks(range(3), ["no calibration", "Platt", "isotonic"])
        ax.grid(False)
        ax.set_title(label)
    fig.suptitle(
        "E4: lift in R per trade by calibration and decision rule (* = 95% interval above zero)",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    save(fig, "fig10_e4_decision_rules.png")
    return frame


def fig_e5(e5: pd.DataFrame) -> pd.DataFrame:
    """Figure 11: lift by tuning objective and trial budget."""
    frame = e5.reset_index()
    frame["metric"] = frame["variant"].str.extract(r"tuning_metric=(\w+?)_n_trials")[0]
    frame["trials"] = frame["variant"].str.extract(r"n_trials=(\d+)")[0].astype(int)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    budgets = [25, 100, 300]
    for ax, (key, label) in zip(axes, STRATEGIES.items(), strict=True):
        for (metric, name, color), dx in zip(
            (
                ("log_loss", "tuned on log loss", BLUE),
                ("precision_at_coverage", "tuned on precision", ORANGE),
            ),
            (-0.08, 0.08),
            strict=True,
        ):
            rows = (
                frame[(frame["scope"] == key) & (frame["metric"] == metric)]
                .set_index("trials")
                .loc[budgets]
            )
            x = np.arange(3) + dx
            ax.errorbar(
                x,
                rows["expectancy_diff"],
                yerr=[
                    rows["expectancy_diff"] - rows["expectancy_diff_low"],
                    rows["expectancy_diff_high"] - rows["expectancy_diff"],
                ],
                fmt="o",
                color=color,
                markersize=8,
                capsize=0,
                linewidth=2,
                label=name,
            )
        ax.axhline(0, color=MUTED, linewidth=1, linestyle="--")
        ax.set_xticks(range(3), [f"{b} trials" for b in budgets])
        ax.set_title(label)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("change in average R per trade")
    axes[0].legend(loc="upper left")
    fig.suptitle("E5: more tuning trials give no consistent gain", fontsize=11, fontweight="bold")
    fig.tight_layout()
    save(fig, "fig11_e5_tuning_budget.png")
    return frame[
        [
            "scope",
            "metric",
            "trials",
            "cal_log_loss",
            "cal_auc",
            "expectancy_diff",
            "expectancy_diff_low",
            "expectancy_diff_high",
            "coverage",
        ]
    ]


def e5_inner_outer() -> pd.DataFrame:
    """Return each E5 job's best inner-CV score next to the same metric out of sample."""
    from sklearn.metrics import log_loss

    from trade_filter_ml.tuning.search import precision_at_coverage

    run = latest("e5_tuning_budget")
    rows = []
    for key in STRATEGIES:
        for metric in ("log_loss", "precision_at_coverage"):
            for trials in (25, 100, 300):
                variant = f"tuning_metric={metric}_n_trials={trials}"
                values = pd.read_csv(run / f"trials_{key}_{variant}.csv")["value"].dropna()
                inner = values.min() if metric == "log_loss" else values.max()
                rows_ = oos(key, run, variant)
                y, p, w = (
                    rows_["label"].to_numpy(),
                    rows_["proba_raw"].to_numpy(),
                    rows_["weight"].to_numpy(),
                )
                outer = (
                    log_loss(y, np.clip(p, 1e-7, 1 - 1e-7), sample_weight=w)
                    if metric == "log_loss"
                    else precision_at_coverage(y, p, w, 0.5)
                )
                rows.append(
                    {
                        "strategy": key,
                        "objective": metric,
                        "trials": trials,
                        "inner_best": inner,
                        "outer": outer,
                        "gap": outer - inner,
                    }
                )
    return pd.DataFrame(rows)


FINAL_STRATEGIES = {**STRATEGIES, "ema_cross": "EMA crossover (held out)"}


def fig_final() -> pd.DataFrame:
    """Figures 12-14: holdout lift vs development, equal-risk equity curves, random filters."""
    run = latest("final")
    final = summary("final")
    dev = summary("e4_decision_rule")
    dev_variant = "calibrator=platt_decision=linear_size-p_low0.5-p_high0.65"
    keys = list(FINAL_STRATEGIES)

    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    y = np.arange(len(keys))[::-1]
    rows = final.xs("final", level="variant").loc[keys]
    ax.hlines(y, rows["expectancy_diff_low"], rows["expectancy_diff_high"], color=BLUE, linewidth=2)
    ax.plot(
        rows["expectancy_diff"],
        y,
        "o",
        color=BLUE,
        markersize=8,
        markeredgecolor=SURFACE,
        markeredgewidth=1.5,
        label="holdout 2025-26 (95% interval)",
    )
    for yi, (key, r) in zip(y, rows.iterrows(), strict=True):
        ax.text(
            r["expectancy_diff_high"] + 0.004,
            yi,
            f"{r['expectancy_diff']:+.3f}",
            va="center",
            fontsize=8,
            color=INK_2,
        )
        if key in STRATEGIES:
            d = dev.loc[(key, dev_variant), "expectancy_diff"]
            ax.plot(
                d,
                yi + 0.25,
                "D",
                color=ORANGE,
                markersize=7,
                label="development 2021-24" if key == "donchian" else None,
            )
    ax.axvline(0, color=MUTED, linewidth=1, linestyle="--")
    ax.set_yticks(y, [FINAL_STRATEGIES[k] for k in keys])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("change in average R per unit of risk vs taking every trade")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    ax.set_title("Holdout: every estimate is positive, but every interval includes zero")
    save(fig, "fig12_final_lift.png")

    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    stats = []
    for ax, key in zip(axes, keys, strict=True):
        rows_ = oos(key, run, "final").sort_values("t1")
        n, risk = len(rows_), rows_["size"].sum()
        ax.plot(rows_["t1"], rows_["r_multiple"].cumsum(), color=MUTED, label="take every trade")
        taken = rows_[rows_["take"]]
        ax.plot(
            taken["t1"],
            (taken["r_multiple"] * taken["size"]).cumsum() * n / risk,
            color=BLUE,
            label="filter, scaled to the same total risk",
        )
        ax.axhline(0, color=AXIS, linewidth=1)
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        ax.set_title(FINAL_STRATEGIES[key])
        ax.set_ylabel("cumulative R")
        stats.append(
            {
                "strategy": key,
                "signals": n,
                "taken": int(rows_["take"].sum()),
                "risk_deployed": risk / n,
            }
        )
    axes[0].legend(loc="lower left")
    fig.suptitle(
        "Holdout: the filter loses less per unit of risk, but still loses",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    save(fig, "fig13_final_equity.png")

    fig, axes = plt.subplots(1, 3, figsize=(14, 3.4))
    for ax, key in zip(axes, keys, strict=True):
        rows_ = oos(key, run, "final")
        coverage = rows_["take"].mean()
        r = rows_["r_multiple"].to_numpy()
        draws = np.array(
            [
                r[d["take"].to_numpy()].mean()
                for d in random_filters(rows_["event_id"], coverage, 2000, 42)
            ]
        )
        taken = rows_[rows_["take"]]
        actual = float((taken["r_multiple"] * taken["size"]).sum() / taken["size"].sum())
        ax.hist(
            draws,
            bins=40,
            color=AXIS,
            edgecolor=SURFACE,
            linewidth=0.5,
            label="2,000 random filters",
        )
        ax.axvline(actual, color=BLUE, linewidth=2.5, label="model filter")
        official = final.loc[(key, "final"), "random_percentile"]
        ax.set_title(f"{FINAL_STRATEGIES[key]}\nbeats {official:.1f}% (criterion: 95%)")
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(5))
        ax.set_xlabel("average R per unit of risk of the trades kept")
        ax.grid(axis="x", visible=False)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle(
        "Holdout: the filter against random filters keeping the same share of trades",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "fig14_final_random_filters.png")
    return pd.DataFrame(stats)


def copy_results(names: list[str]) -> None:
    """Copy each experiment's latest summary into reports/results."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    for name in names:
        run = latest(name)
        shutil.copy(run / "summary.md", RESULTS / f"{name}.md")
        shutil.copy(run / "summary.csv", RESULTS / f"{name}.csv")


if __name__ == "__main__":
    style()
    baseline = fig_baseline()
    print(baseline.round(4).to_string(index=False))
    fig_e1(summary("e1_model_family"))
    if (RUNS / "e2_feature_groups").exists():
        fig_e2(summary("e2_feature_groups"))
    if (RUNS / "e3_training_scope").exists():
        print(fig_e3().round(4).to_string(index=False))
    if (RUNS / "e4_decision_rule").exists():
        fig_e4(summary("e4_decision_rule"))
    if (RUNS / "e5_tuning_budget").exists():
        print(fig_e5(summary("e5_tuning_budget")).round(4).to_string(index=False))
        print(e5_inner_outer().round(4).to_string(index=False))
    if (RUNS / "final").exists():
        print(fig_final().round(3).to_string(index=False))
    names = [p.name for p in sorted(RUNS.iterdir()) if p.name.startswith(("e", "final"))]
    copy_results(names)
    print("figures:", sorted(p.name for p in FIGURES.glob("*.png")))
