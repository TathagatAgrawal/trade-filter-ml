"""Evaluation metrics, controls, statistics, criteria and explanations."""

import numpy as np
import pandas as pd
import pytest

from trade_filter_ml.config import ComputeConfig, load_model_configs
from trade_filter_ml.evaluation.controls import (
    RuleFilterConfig,
    percentile_of,
    random_filters,
    rule_filter,
    unfiltered,
)
from trade_filter_ml.evaluation.criteria import CriteriaConfig, evaluate_criteria
from trade_filter_ml.evaluation.explain import mean_abs_shap
from trade_filter_ml.evaluation.metrics import expected_calibration_error, model_metrics
from trade_filter_ml.evaluation.stats import (
    bootstrap_difference,
    deflated_sharpe,
    expectancy,
    pbo,
)
from trade_filter_ml.experiments.evaluate import repriced
from trade_filter_ml.models import zoo  # noqa: F401
from trade_filter_ml.models.pipeline import fit_model
from trade_filter_ml.models.spec import MODELS


def test_expected_calibration_error_by_hand() -> None:
    """Bins at 0.2 (observed 0.5) and 0.8 (observed 1.0), half the weight each: 0.5*0.3+0.5*0.2."""
    y = np.array([0, 1, 1, 1])
    proba = np.array([0.2, 0.2, 0.8, 0.8])
    assert expected_calibration_error(y, proba, np.ones(4)) == pytest.approx(0.25)


def test_model_metrics_on_a_perfect_ranker() -> None:
    """A perfectly separating score has AUC 1 and reports every metric."""
    y = np.array([0, 0, 1, 1])
    metrics = model_metrics(y, np.array([0.1, 0.2, 0.8, 0.9]), np.ones(4), coverage=0.5)
    assert metrics["auc"] == 1.0
    assert metrics["precision_at_coverage"] == 1.0
    assert {"pr_auc", "log_loss", "brier", "ece", "base_rate"} <= set(metrics)


def test_unfiltered_and_rule_filters() -> None:
    """Unfiltered takes all; the rule takes ADX > 20 and skips missing values."""
    table = pd.DataFrame({"event_id": ["a", "b", "c"], "trend_noise__adx": [25.0, 15.0, np.nan]})
    assert unfiltered(table["event_id"])["take"].all()
    rule = rule_filter(table, RuleFilterConfig())
    assert rule["take"].tolist() == [True, False, False]


def test_random_filters_keep_the_requested_coverage() -> None:
    """Each random draw takes exactly round(coverage * n) events."""
    ids = pd.Series([f"e{i}" for i in range(100)])
    draws = list(random_filters(ids, 0.3, 5, seed=0))
    assert all(d["take"].sum() == 30 for d in draws)
    assert not draws[0]["take"].equals(draws[1]["take"])


def test_percentile_of() -> None:
    """Values below count fully, ties count half."""
    assert percentile_of(3.0, np.array([1.0, 2.0, 3.0, 4.0])) == pytest.approx(62.5)


def daily(r_per_day: np.ndarray) -> pd.DataFrame:
    """Return a daily frame with one trade per day and the given R."""
    days = pd.date_range("2024-01-01", periods=len(r_per_day), freq="D", tz="UTC")
    return pd.DataFrame({"pnl": r_per_day * 0.01, "r_sum": r_per_day, "n": 1.0}, index=days)


def test_bootstrap_difference_detects_a_real_lift_and_not_a_fake_one() -> None:
    """A +0.3 R per-trade lift is significant; comparing a series with itself is not."""
    rng = np.random.default_rng(0)
    base = rng.normal(0, 1, 400)
    same = bootstrap_difference(daily(base), daily(base), expectancy, n_boot=300)
    lifted = bootstrap_difference(daily(base + 0.3), daily(base), expectancy, n_boot=300)
    assert same.estimate == 0 and not same.excludes_zero
    assert lifted.estimate == pytest.approx(0.3) and lifted.excludes_zero


def test_deflated_sharpe_falls_with_more_trials() -> None:
    """The same returns are less convincing after a larger search."""
    rng = np.random.default_rng(1)
    returns = rng.normal(0.001, 0.01, 1000)
    trial_sharpes = rng.normal(1.0, 0.5, 20)
    few = deflated_sharpe(returns, 2, trial_sharpes, 365)
    many = deflated_sharpe(returns, 500, trial_sharpes, 365)
    assert 0 <= many < few <= 1


def test_pbo_is_a_probability_and_needs_two_variants() -> None:
    """PBO of noise is in [0, 1]; a single variant has no PBO."""
    rng = np.random.default_rng(2)
    noise = pd.DataFrame(rng.normal(0, 1, (400, 4)))
    assert 0 <= pbo(noise) <= 1
    assert np.isnan(pbo(noise.iloc[:, :1]))


def test_criteria_pass_fail_and_not_evaluated() -> None:
    """Each criterion passes, fails, or is not evaluated when its input is missing."""
    result = {
        "expectancy_diff_low": 0.02,
        "random_percentile": 90.0,
        "ml_max_drawdown": 1.2,
        "unfiltered_max_drawdown": 1.0,
        "expectancy_diff_2x": 0.01,
        "ece": 0.03,
    }
    verdict = evaluate_criteria(result, CriteriaConfig())
    assert verdict == {
        "expectancy_lift": True,
        "beats_random": False,
        "drawdown_ok": True,
        "holds_at_2x_costs": True,
        "cpcv_paths": None,
        "calibrated": True,
    }


def test_repricing_lowers_r_by_extra_cost_over_risk() -> None:
    """An extra 0.14% cost on a trade risking 1% lowers its R by 0.14."""
    table = pd.DataFrame({"net_return": [0.01], "r_multiple": [1.0], "risk": [0.01]})
    out = repriced(table, 0.0014)
    assert out["r_multiple"].iloc[0] == pytest.approx(0.86)
    assert out["net_return"].iloc[0] == pytest.approx(0.0086)


@pytest.mark.parametrize("name", ["constant", "logreg_l2", "random_forest", "lightgbm"])
def test_shap_ranks_the_informative_feature_first(name: str) -> None:
    """Mean |SHAP| is non-negative per feature and highest for the feature driving the label."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(600, 3)), columns=["signal", "noise1", "noise2"])
    y = pd.Series((X["signal"] + rng.normal(0, 0.5, 600) > 0).astype(int))
    params = dict(load_model_configs()[name].params)
    params.update({k: 50 for k in ("n_estimators",) if k in params})
    model = fit_model(
        MODELS.get(name), params, ComputeConfig(n_jobs=2), X, y, pd.Series(np.ones(600))
    )
    importance = mean_abs_shap(model, X)
    assert (importance >= 0).all() and list(importance.index) == list(X.columns)
    if name != "constant":
        assert importance.idxmax() == "signal"
