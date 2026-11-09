"""Experiment configs, tracking, and end-to-end runs on synthetic worlds with known answers."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from trade_filter_ml.config import TrainingConfig, TuningConfig, configs_dir
from trade_filter_ml.data.access import DataAccessError
from trade_filter_ml.experiments.config import ExperimentConfig, VariantConfig, load_experiment
from trade_filter_ml.experiments.runner import run_experiment
from trade_filter_ml.tracking import DirtyTreeError, MlflowTracker, RunContext


def test_grid_expands_to_the_cartesian_product() -> None:
    """A 3 x 2 grid over ``base`` yields six named variants that inherit the base model."""
    cfg = ExperimentConfig(
        name="x",
        base={"model": "logreg_l2"},
        grid={"calibrator": ["none", "platt", "isotonic"], "n_trials": [5, 10]},
    )
    variants = cfg.expand_variants()
    assert len(variants) == 6
    assert {v.model for v in variants} == {"logreg_l2"}
    assert variants[0].name == "calibrator=none_n_trials=5"


def test_duplicate_variants_and_unknown_controls_are_rejected() -> None:
    """Variant names must be unique and controls must exist."""
    with pytest.raises(ValueError, match="duplicate"):
        ExperimentConfig(name="x", variants=({"name": "a"}, {"name": "a"})).expand_variants()
    with pytest.raises(ValueError, match="unknown controls"):
        ExperimentConfig(name="x", controls=("unfiltered", "astrology")).expand_variants()
    with pytest.raises(ValidationError):
        VariantConfig(name="a", calibrator="beta")  # type: ignore[arg-type]


def test_variant_overrides_training_and_tuning() -> None:
    """A variant's calibrator, scope, metric and budget override the experiment defaults."""
    variant = VariantConfig(name="v", calibrator="platt", scope="pooled", n_trials=7)
    assert variant.training(TrainingConfig()).calibrator == "platt"
    assert variant.training(TrainingConfig()).scope == "pooled"
    assert variant.tuning(TuningConfig()).n_trials == 7


def test_every_shipped_experiment_config_is_valid() -> None:
    """All configs in configs/experiments expand without error."""
    paths = sorted((configs_dir() / "experiments").glob("*.yaml"))
    assert {p.stem for p in paths} >= {
        "e1_model_family",
        "e2_feature_groups",
        "e3_training_scope",
        "e4_decision_rule",
        "e5_tuning_budget",
        "final",
        "smoke_null",
        "smoke_planted",
    }
    for path in paths:
        assert load_experiment(path).expand_variants()


def test_tracked_runs_refuse_a_dirty_tree(monkeypatch: pytest.MonkeyPatch) -> None:
    """Provenance capture refuses uncommitted changes unless explicitly allowed."""
    import trade_filter_ml.tracking as tracking

    monkeypatch.setattr(tracking, "code_version", lambda: "abc123-dirty")
    kwargs = dict(data_version="v1", config_hash="h", seed=0, device="cpu", final_run=False)
    with pytest.raises(DirtyTreeError):
        RunContext.capture(**kwargs)  # type: ignore[arg-type]
    context = RunContext.capture(**kwargs, allow_dirty=True)  # type: ignore[arg-type]
    assert context.code_version == "abc123-dirty"
    assert "data_access" in context.tags()


def test_mlflow_tracker_records_nested_runs(tmp_path: Path) -> None:
    """Parent and nested runs land in the local store with their params and metrics."""
    import mlflow

    tracker = MlflowTracker("test-exp", tmp_path / "mlflow.db", tmp_path / "mlruns")
    with tracker.run("parent", {"kind": "test"}):
        tracker.log_params({"experiment": "test-exp"})
        with tracker.run("child", {"scope": "donchian"}, nested=True):
            tracker.log_metrics({"auc": 0.55, "bad": float("nan")})
    runs = mlflow.search_runs(experiment_names=["test-exp"])
    assert len(runs) == 2
    assert runs["metrics.auc"].dropna().tolist() == [0.55]


def smoke_config(world: str) -> ExperimentConfig:
    """Return a scaled-down smoke experiment on a synthetic world."""
    cfg = load_experiment(configs_dir() / "experiments" / f"smoke_{world}.yaml")
    return cfg.model_copy(
        update={
            "variants": ({"name": "logreg_l2", "model": "logreg_l2"},),
            "tuning": cfg.tuning.model_copy(update={"n_trials": 1}),
            "controls": ("unfiltered", "random", "rule", "permutation"),
            "cpcv": None,
            "shap": False,
            "random_draws": 100,
            "bootstrap": cfg.bootstrap.model_copy(update={"n_boot": 200}),
        }
    )


@pytest.mark.slow
def test_planted_world_is_found_and_controls_fail(tmp_path: Path) -> None:
    """Positive control: the planted edge yields significant lift; permuted labels yield none."""
    out = run_experiment(smoke_config("planted"), out_root=tmp_path, track=False, allow_dirty=True)
    row = out.summary.iloc[0]
    assert row["expectancy_diff_low"] > 0
    assert row["random_percentile"] >= 95
    assert row["cal_auc"] > 0.55
    assert row["permutation_auc"] < 0.56
    assert (out.out_dir / "summary.md").exists()
    assert (out.out_dir / "equity_donchian.png").exists()


@pytest.mark.slow
def test_null_world_shows_no_lift(tmp_path: Path) -> None:
    """Negative control: with no structure, the lift interval includes zero."""
    out = run_experiment(smoke_config("null"), out_root=tmp_path, track=False, allow_dirty=True)
    row = out.summary.iloc[0]
    assert row["expectancy_diff_low"] <= 0 <= row["expectancy_diff_high"]
    assert abs(row["cal_auc"] - 0.5) < 0.05


def test_final_run_is_refused_without_preregistration() -> None:
    """The final config cannot reach holdout data before preregistration.md is committed."""
    if (configs_dir().parent / "preregistration.md").exists():
        pytest.skip("preregistration.md exists; the final run may legitimately proceed")
    cfg = load_experiment(configs_dir() / "experiments" / "final.yaml")
    with pytest.raises(DataAccessError):
        run_experiment(cfg, track=False, allow_dirty=True)
