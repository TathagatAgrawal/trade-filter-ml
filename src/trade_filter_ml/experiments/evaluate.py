"""Evaluate one finished job against its baselines and controls, on its out-of-sample events.

Every comparison uses the same events (those the walk-forward predicted), the same ledger and the
same sizing rule. Higher costs are applied by re-pricing the same decisions: each trade's R falls
by the extra round-trip cost divided by its initial risk.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from trade_filter_ml.backtest.ledger import build_ledger, equity_curve, max_drawdown
from trade_filter_ml.config import BaseConfig
from trade_filter_ml.evaluation.controls import (
    percentile_of,
    random_filters,
    rule_filter,
    unfiltered,
)
from trade_filter_ml.evaluation.criteria import evaluate_criteria
from trade_filter_ml.evaluation.metrics import model_metrics, trade_metrics
from trade_filter_ml.evaluation.stats import bootstrap_difference, daily_frame, expectancy, sharpe
from trade_filter_ml.experiments.config import ExperimentConfig
from trade_filter_ml.experiments.worker import JobResult

EVENT_COLS = ["event_id", "strategy", "symbol", "t0", "side"]
LABEL_COLS = ["event_id", "t1", "net_return", "r_multiple"]


@dataclass
class Evaluation:
    """Metrics of one job plus the daily series used for PBO, DSR and equity plots."""

    metrics: dict[str, float]
    criteria: dict[str, bool | None]
    daily: dict[str, pd.Series]  # filter name -> daily P&L


def repriced(table: pd.DataFrame, extra_round_trip: float) -> pd.DataFrame:
    """Return ``table`` with returns and R re-priced for an additional round-trip cost."""
    if extra_round_trip == 0:
        return table
    out = table.copy()
    out["net_return"] = out["net_return"] - extra_round_trip
    out["r_multiple"] = out["r_multiple"] - extra_round_trip / out["risk"]
    return out


def _ledger(table: pd.DataFrame, decisions: pd.DataFrame, name: str) -> pd.DataFrame:
    """Build a ledger for ``decisions`` over the rows of ``table``."""
    return build_ledger(table[EVENT_COLS], table[LABEL_COLS], decisions, name)


def _decisions(predictions: pd.DataFrame) -> pd.DataFrame:
    """Return the take/size decisions from a predictions table."""
    return predictions[["event_id", "take", "size"]]


def _auc(table: pd.DataFrame, predictions: pd.DataFrame | None) -> float:
    """Return the weighted AUC of calibrated predictions on ``table``'s labels (NaN if absent)."""
    if predictions is None or predictions.empty:
        return float("nan")
    joined = table[["event_id", "label", "weight"]].merge(
        predictions[["event_id", "proba_cal"]], on="event_id"
    )
    return model_metrics(
        joined["label"].to_numpy(), joined["proba_cal"].to_numpy(), joined["weight"].to_numpy()
    )["auc"]


def evaluate_job(
    result: JobResult, table: pd.DataFrame, cfg: ExperimentConfig, base: BaseConfig
) -> Evaluation:
    """Return metrics, criteria and daily series for one job."""
    oos = table[table["event_id"].isin(result.predictions["event_id"])].reset_index(drop=True)
    oos = oos.merge(result.predictions, on="event_id")
    start, end = oos["signal_time"].min().floor("D"), oos["t1"].max().ceil("D")
    risk = base.backtest.risk_per_trade
    decisions = _decisions(oos)
    coverage = float(decisions["take"].mean())
    metrics: dict[str, float] = {"oos_events": float(len(oos)), "coverage": coverage}

    ledgers = {
        "ml": _ledger(oos, decisions, "ml"),
        "unfiltered": _ledger(oos, unfiltered(oos["event_id"]), "unfiltered"),
    }
    if "rule" in cfg.controls:
        ledgers["rule"] = _ledger(oos, rule_filter(oos, cfg.rule), "rule")
    frames = {name: daily_frame(ledger, risk, start, end) for name, ledger in ledgers.items()}
    for name, ledger in ledgers.items():
        trades = trade_metrics(ledger)
        metrics |= {f"{name}_{k}": v for k, v in trades.items()}
        metrics[f"{name}_sharpe"] = sharpe(frames[name], base.backtest.periods_per_year)
        metrics[f"{name}_max_drawdown"] = max_drawdown(equity_curve(frames[name]["pnl"]))

    boot = cfg.bootstrap
    lift = bootstrap_difference(
        frames["ml"],
        frames["unfiltered"],
        expectancy,
        block_days=boot.block_days,
        n_boot=boot.n_boot,
        level=boot.level,
        seed=cfg.seed,
    )
    metrics |= {
        "expectancy_diff": lift.estimate,
        "expectancy_diff_low": lift.low,
        "expectancy_diff_high": lift.high,
    }
    sharpe_lift = bootstrap_difference(
        frames["ml"],
        frames["unfiltered"],
        lambda f: sharpe(f, base.backtest.periods_per_year),
        block_days=boot.block_days,
        n_boot=boot.n_boot,
        level=boot.level,
        seed=cfg.seed,
    )
    metrics |= {
        "sharpe_diff": sharpe_lift.estimate,
        "sharpe_diff_low": sharpe_lift.low,
        "sharpe_diff_high": sharpe_lift.high,
    }

    if "random" in cfg.controls:
        r = oos["r_multiple"].to_numpy()
        draws = np.array(
            [
                r[d["take"].to_numpy()].mean()
                for d in random_filters(oos["event_id"], coverage, cfg.random_draws, cfg.seed)
            ]
        )
        metrics["random_expectancy_median"] = float(np.median(draws))
        metrics["random_percentile"] = percentile_of(metrics["ml_expectancy_r"], draws)

    for multiplier in cfg.cost_multipliers:
        if multiplier == 1.0:
            continue
        extra = base.costs.round_trip * (multiplier - 1.0)
        priced = repriced(oos, extra)
        ml = trade_metrics(_ledger(priced, decisions, "ml"))["expectancy_r"]
        un = trade_metrics(_ledger(priced, unfiltered(priced["event_id"]), "unfiltered"))[
            "expectancy_r"
        ]
        metrics[f"ml_expectancy_r_{multiplier:g}x"] = ml
        metrics[f"expectancy_diff_{multiplier:g}x"] = ml - un

    for kind, column in (("raw", "proba_raw"), ("cal", "proba_cal")):
        model = model_metrics(
            oos["label"].to_numpy(),
            oos[column].to_numpy(),
            oos["weight"].to_numpy(),
            coverage or 0.5,
        )
        metrics |= {f"{kind}_{k}": v for k, v in model.items()}
    metrics["ece"] = metrics["cal_ece"]
    metrics["permutation_auc"] = _auc(oos, result.permuted_predictions)
    metrics["feature_shift_auc"] = _auc(oos, result.shifted_predictions)
    if result.cpcv_gaps is not None:
        finite = result.cpcv_gaps[np.isfinite(result.cpcv_gaps)]
        metrics["cpcv_path_share"] = float(np.mean(finite > 0)) if len(finite) else float("nan")
        metrics["cpcv_paths"] = float(len(finite))
    metrics["tuning_score"] = result.tuning_score
    metrics["n_trials"] = float(len(result.trials))
    metrics["seconds"] = result.seconds
    criteria = evaluate_criteria(metrics, cfg.criteria)
    return Evaluation(metrics, criteria, {name: f["pnl"] for name, f in frames.items()})
