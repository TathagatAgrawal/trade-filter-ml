"""Run an experiment end to end: data, spawned jobs, evaluation, statistics, report, tracking.

The runner itself never imports a model library. Each (scope, variant) job runs in a fresh
process started with ``spawn`` and ``max_tasks_per_child=1``, so torch and LightGBM never share a
process. Real data goes through the guarded pipeline (the holdout only in a final run); synthetic
data lets the whole machinery be checked against a known answer.
"""

import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from trade_filter_ml.config import (
    BaseConfig,
    FeatureConfig,
    config_hash,
    load_base_config,
    load_feature_config,
    load_labeling_config,
    load_model_configs,
    load_strategy_configs,
    project_root,
    resolve_path,
)
from trade_filter_ml.data.access import check_holdout_access
from trade_filter_ml.dataset.build import pooled_dataset
from trade_filter_ml.evaluation.stats import deflated_sharpe, pbo
from trade_filter_ml.experiments.config import ExperimentConfig, VariantConfig, load_experiment
from trade_filter_ml.experiments.evaluate import Evaluation, evaluate_job
from trade_filter_ml.experiments.report import (
    criteria_table,
    plot_equity,
    summary_table,
    write_report,
)
from trade_filter_ml.experiments.worker import Job, JobResult, run_job
from trade_filter_ml.features.build import columns_in_groups, feature_columns
from trade_filter_ml.tracking import MlflowTracker, NullTracker, RunContext, Tracker

Tables = dict[str, tuple[pd.DataFrame, pd.DataFrame | None]]


@dataclass
class ExperimentOutput:
    """Where the results went and the headline numbers."""

    out_dir: Path
    summary: pd.DataFrame
    criteria: pd.DataFrame
    scope_stats: pd.DataFrame
    results: dict[tuple[str, str], JobResult]


def _synthetic_tables(cfg: ExperimentConfig, base: BaseConfig, features: FeatureConfig) -> Tables:
    """Build per-strategy datasets on the configured synthetic market."""
    from trade_filter_ml.config import StrategyConfig
    from trade_filter_ml.pipeline import build_strategy_dataset
    from trade_filter_ml.synthetic import generate

    world = "null" if cfg.data == "synthetic_null" else "planted"
    synthetic = cfg.synthetic.model_copy(update={"world": world})
    bars = generate(synthetic).bars
    params = {**features.params, "cross_asset": {"market_symbol": synthetic.symbols[0]}}
    features = features.model_copy(update={"params": params})
    start, end = bars["open_time"].min(), bars["open_time"].max() + base.bar
    labeling = load_labeling_config()
    tables: Tables = {}
    for name in cfg.strategies:
        kwargs = dict(labeling=labeling, costs=base.costs, bar=base.bar, start=start, end=end)
        table = build_strategy_dataset(
            bars, StrategyConfig(name=name), features=features, **kwargs
        ).dataset
        shifted = None
        if "feature_shift" in cfg.controls:
            shifted_cfg = features.model_copy(update={"shift_bars": 1})
            shifted = build_strategy_dataset(
                bars, StrategyConfig(name=name), features=shifted_cfg, **kwargs
            ).dataset
        tables[name] = (table, shifted)
    return tables


def _real_tables(cfg: ExperimentConfig, base: BaseConfig, features: FeatureConfig) -> Tables:
    """Load (or build) per-strategy datasets from real data through the access guards."""
    from trade_filter_ml.data.access import load_bars
    from trade_filter_ml.pipeline import load_or_build_dataset

    labeling = load_labeling_config()
    strategies = load_strategy_configs()
    scope = "full" if cfg.final_run else "dev"
    bars = load_bars(base, "holdout" if cfg.final_run else "dev", final_run=cfg.final_run)
    tables: Tables = {}
    for name in cfg.strategies:
        kwargs = dict(scope=scope, final_run=cfg.final_run, bars=bars)
        table = load_or_build_dataset(base, strategies[name], labeling, features, **kwargs)  # type: ignore[arg-type]
        shifted = None
        if "feature_shift" in cfg.controls:
            shifted_cfg = features.model_copy(update={"shift_bars": 1})
            shifted = load_or_build_dataset(base, strategies[name], labeling, shifted_cfg, **kwargs)  # type: ignore[arg-type]
        tables[name] = (table, shifted)
    return tables


def _features_for(table: pd.DataFrame, variant: VariantConfig) -> list[str]:
    """Return the feature columns a variant uses (pooled scopes always keep the strategy flags)."""
    if variant.feature_groups is None:
        return feature_columns(table)
    groups = list(variant.feature_groups)
    if variant.scope == "pooled":
        groups.append("strategy")
    return columns_in_groups(table, groups)


def build_jobs(cfg: ExperimentConfig, base: BaseConfig, tables: Tables) -> list[Job]:
    """Expand variants × scopes into worker jobs."""
    models = load_model_configs()
    training = cfg.training
    if cfg.final_run:
        splitter = training.splitter.model_copy(
            update={"first_test_start": str(base.holdout_period.start.date())}
        )
        training = training.model_copy(update={"splitter": splitter})
    pooled: tuple[pd.DataFrame, pd.DataFrame | None] | None = None
    jobs = []
    for variant in cfg.expand_variants():
        if variant.scope == "pooled":
            if pooled is None:
                shifted_tables = {k: s for k, (_, s) in tables.items() if s is not None}
                pooled = (
                    pooled_dataset({k: t for k, (t, _) in tables.items()}, base.bar),
                    pooled_dataset(shifted_tables, base.bar)
                    if len(shifted_tables) == len(tables)
                    else None,
                )
            scopes = {"pooled": pooled}
        else:
            scopes = tables
        for scope, (table, shifted) in scopes.items():
            jobs.append(
                Job(
                    scope=scope,
                    variant=variant.name,
                    model=models[variant.model],
                    table=table,
                    features=_features_for(table, variant),
                    training=variant.training(training),
                    tuning=variant.tuning(cfg.tuning),
                    tuning_window=cfg.tuning_window,
                    compute=base.compute,
                    seed=cfg.seed,
                    permutation="permutation" in cfg.controls,
                    shifted_table=shifted,
                    cpcv=cfg.cpcv,
                    shap=cfg.shap,
                )
            )
    return jobs


def run_jobs(jobs: list[Job], parallel: int) -> list[JobResult]:
    """Run each job in its own spawned process (``parallel`` at a time), preserving order."""
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=max(1, parallel), mp_context=context, max_tasks_per_child=1
    ) as pool:
        return list(pool.map(run_job, jobs))


def _scope_statistics(
    evaluations: dict[tuple[str, str], Evaluation], total_trials: int, periods_per_year: int
) -> pd.DataFrame:
    """Add deflated Sharpe per job and return PBO per scope across its variants."""
    rows = {}
    for scope in sorted({s for s, _ in evaluations}):
        keys = [k for k in evaluations if k[0] == scope]
        sharpes = np.array([evaluations[k].metrics["ml_sharpe"] for k in keys])
        for k in keys:
            evaluations[k].metrics["deflated_sharpe"] = deflated_sharpe(
                evaluations[k].daily["ml"].to_numpy(), total_trials, sharpes, periods_per_year
            )
        daily = pd.DataFrame({k[1]: evaluations[k].daily["ml"] for k in keys}).fillna(0.0)
        rows[scope] = {"variants": len(keys), "total_trials": total_trials, "pbo": pbo(daily)}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("scope")


def plan_experiment(cfg: ExperimentConfig, base: BaseConfig | None = None) -> pd.DataFrame:
    """Load data and build every job without training; return one row per job."""
    from trade_filter_ml.experiments.worker import tuning_rows

    base = base or load_base_config()
    features = load_feature_config()
    tables = (
        _real_tables(cfg, base, features)
        if cfg.data == "real"
        else _synthetic_tables(cfg, base, features)
    )
    rows = []
    for job in build_jobs(cfg, base, tables):
        tune_rows = tuning_rows(job.table, job.training, job.tuning_window)
        rows.append(
            {
                "scope": job.scope,
                "variant": job.variant,
                "model": job.model.name,
                "rows": len(job.table),
                "features": len(job.features),
                "tuning_rows": len(tune_rows),
                "tuning_until": tune_rows["signal_time"].max() if len(tune_rows) else None,
                "trials": job.tuning.n_trials if job.model.search_space else 1,
                "controls": ",".join(c for c in cfg.controls),
            }
        )
    return pd.DataFrame(rows)


def run_experiment(
    cfg: ExperimentConfig,
    *,
    base: BaseConfig | None = None,
    out_root: Path | None = None,
    track: bool = True,
    allow_dirty: bool = False,
) -> ExperimentOutput:
    """Run ``cfg`` and write its report; return the output location and tables."""
    base = base or load_base_config()
    features = load_feature_config()
    synthetic = cfg.data != "real"
    if synthetic and cfg.final_run:
        raise ValueError("a final run must use real data")
    if cfg.final_run:
        # Refuse before touching any data, including the cleaning manifest.
        check_holdout_access(True, project_root(), resolve_path(base.paths.preregistration_file))
    data_version = f"{cfg.data}-seed{cfg.synthetic.seed}" if synthetic else _real_data_version(base)
    context = RunContext.capture(
        data_version=data_version,
        config_hash=config_hash(cfg),
        seed=cfg.seed,
        device=base.compute.device,
        final_run=cfg.final_run,
        allow_dirty=allow_dirty,
    )
    tables = (
        _synthetic_tables(cfg, base, features) if synthetic else _real_tables(cfg, base, features)
    )
    jobs = build_jobs(cfg, base, tables)
    results = run_jobs(jobs, base.compute.parallel_jobs)

    evaluations: dict[tuple[str, str], Evaluation] = {}
    for job, result in zip(jobs, results, strict=True):
        evaluations[(job.scope, job.variant)] = evaluate_job(result, job.table, cfg, base)
    total_trials = int(sum(len(r.trials) for r in results))
    scope_stats = _scope_statistics(evaluations, total_trials, base.backtest.periods_per_year)
    summary = summary_table({k: e.metrics for k, e in evaluations.items()})
    criteria = criteria_table({k: e.criteria for k, e in evaluations.items()})

    stamp = pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%SZ")
    out_dir = (out_root or resolve_path(base.paths.reports_dir) / "experiments") / cfg.name / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    notes = [f"{r.scope}/{r.variant}: {n}" for r in results for n in r.notes]
    for scope in scope_stats.index:
        keys = [k for k in evaluations if k[0] == scope]
        curves = {"unfiltered": evaluations[keys[0]].daily["unfiltered"]}
        if "rule" in evaluations[keys[0]].daily:
            curves["rule"] = evaluations[keys[0]].daily["rule"]
        curves |= {f"ml:{k[1]}": evaluations[k].daily["ml"] for k in keys}
        plot_equity(curves, f"{cfg.name}: {scope}", out_dir / f"equity_{scope}.png")
    for result in results:
        stem = f"{result.scope}_{result.variant}"
        result.predictions.to_parquet(out_dir / f"predictions_{stem}.parquet", index=False)
        result.trials.to_csv(out_dir / f"trials_{stem}.csv", index=False)
    (out_dir / "context.json").write_text(json.dumps(context.tags(), indent=2))
    (out_dir / "config.json").write_text(cfg.model_dump_json(indent=2))
    shap = {(r.scope, r.variant): r.shap for r in results if r.shap is not None}
    report = write_report(
        out_dir, cfg.name, cfg.description, summary, criteria, scope_stats, shap, notes
    )

    tracker: Tracker = (
        MlflowTracker(cfg.name, project_root() / "mlflow.db", resolve_path(base.paths.mlruns_dir))
        if track
        else NullTracker()
    )
    with tracker.run(f"{cfg.name}-{stamp}", context.tags()):
        tracker.log_params({"experiment": cfg.name, "config_hash": context.config_hash})
        tracker.log_artifact(report)
        for (scope, variant), evaluation in evaluations.items():
            result = results[[(j.scope, j.variant) for j in jobs].index((scope, variant))]
            with tracker.run(
                f"{scope}/{variant}", {"scope": scope, "variant": variant}, nested=True
            ):
                tracker.log_params(
                    {"model": result.model, "device": result.device, **result.best_params}
                )
                tracker.log_metrics(evaluation.metrics)
    return ExperimentOutput(
        out_dir,
        summary,
        criteria,
        scope_stats,
        dict(zip(((j.scope, j.variant) for j in jobs), results, strict=True)),
    )


def _real_data_version(base: BaseConfig) -> str:
    """Return the cleaned-data version id."""
    from trade_filter_ml.data.access import data_version

    return data_version(base)


def run_experiment_file(path: Path, **kwargs: object) -> ExperimentOutput:
    """Load an experiment YAML and run it."""
    return run_experiment(load_experiment(path), **kwargs)  # type: ignore[arg-type]


__all__ = [
    "ExperimentOutput",
    "build_jobs",
    "plan_experiment",
    "run_experiment",
    "run_experiment_file",
]
