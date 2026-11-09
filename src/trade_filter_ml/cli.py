"""Command-line entry point (``trade-filter-ml``); pipeline commands are added per phase."""

import json
import logging
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer

from trade_filter_ml import __version__
from trade_filter_ml.config import (
    StrategyConfig,
    config_hash,
    load_base_config,
    load_feature_config,
    load_labeling_config,
    load_strategy_configs,
    resolve_path,
)

app = typer.Typer(help="Meta-labeling pipeline for deterministic trading strategies.")


@app.callback()
def main(verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False) -> None:
    """Configure logging for every command."""
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(__version__)


@app.command("show-config")
def show_config() -> None:
    """Validate all configs and print them with their content hashes."""
    base = load_base_config()
    labeling = load_labeling_config()
    strategies = load_strategy_configs()
    sections = {
        "base": base,
        "labeling": labeling,
        **{f"strategy:{name}": cfg for name, cfg in strategies.items()},
    }
    for title, cfg in sections.items():
        typer.echo(f"# {title} [{config_hash(cfg)}]")
        typer.echo(json.dumps(cfg.model_dump(mode="json"), indent=2))


@app.command()
def download() -> None:
    """Download raw Binance kline archives for all symbols, through the holdout end."""
    from trade_filter_ml.data.binance import download as run_download

    cfg = load_base_config()
    report = run_download(
        cfg.symbols,
        cfg.bar_size,
        cfg.data.download_start,
        cfg.holdout_period.end,
        resolve_path(cfg.paths.raw_dir),
        max_workers=cfg.data.max_workers,
    )
    typer.echo(
        f"downloaded={report.count('downloaded')} cached={report.count('cached')} "
        f"unavailable={report.count('unavailable')}"
    )
    for f in report.unavailable():
        typer.echo(f"  unavailable: {f.frequency} {f.filename}")


@app.command()
def clean(force: Annotated[bool, typer.Option(help="Rebuild an existing version")] = False) -> None:
    """Clean raw archives into versioned bars Parquet with a manifest."""
    from trade_filter_ml.data.clean import clean as run_clean

    cfg = load_base_config()
    manifest = run_clean(
        cfg.symbols,
        cfg.bar_size,
        resolve_path(cfg.paths.raw_dir),
        resolve_path(cfg.paths.clean_dir),
        force=force,
    )
    typer.echo(f"data_version={manifest['data_version']} rows={manifest['n_rows']}")
    for s in manifest["symbols"]:
        typer.echo(
            f"  {s['symbol']}: {s['first_open_time']} .. {s['last_open_time']} "
            f"filled={s['n_filled']} dup={s['n_exact_duplicates']} "
            f"conflicts={s['n_conflicting_duplicates']}"
        )


@app.command("validate-data")
def validate_data() -> None:
    """Write data-quality reports for the dev and holdout periods; exit 1 on errors."""
    from trade_filter_ml.data.access import read_bars_unguarded
    from trade_filter_ml.data.validate import validate_bars, write_report

    cfg = load_base_config()
    bars = read_bars_unguarded(cfg)
    out_dir = resolve_path(cfg.paths.reports_dir) / "data_quality"
    periods = {
        "dev": (cfg.dev_period, True),
        "holdout": (cfg.holdout_period, False),
    }
    failed = False
    for label, (period, detail) in periods.items():
        mask = (bars["open_time"] >= period.start) & (bars["open_time"] < period.end)
        report = validate_bars(
            bars[mask],
            cfg.bar,
            label=label,
            outlier_log_return=cfg.data.outlier_log_return,
            detail=detail,
        )
        _, md_path = write_report(report, out_dir)
        n_warn = sum(i.severity == "warning" for i in report.issues)
        typer.echo(f"{label}: {'OK' if report.ok else 'ERRORS'} ({n_warn} warnings) -> {md_path}")
        failed |= not report.ok
    if failed:
        raise typer.Exit(code=1)


@app.command()
def events() -> None:
    """Build dev-period events for every development strategy and write count reports."""
    from trade_filter_ml.artifacts import write_artifact
    from trade_filter_ml.data.access import check_strategy_access, data_version, load_bars
    from trade_filter_ml.events.build import build_events
    from trade_filter_ml.events.summary import strategy_totals, to_markdown
    from trade_filter_ml.stages import events_path, events_payload

    cfg = load_base_config()
    labeling = load_labeling_config()
    bars = load_bars(cfg, "dev")
    version = data_version(cfg)
    frames = []
    for name, strategy_cfg in _dev_strategies().items():
        check_strategy_access(strategy_cfg, final_run=False)
        built = build_events(
            bars,
            strategy_cfg,
            atr_window=labeling.atr_window,
            bar=cfg.bar,
            start=cfg.dev_period.start,
            end=cfg.dev_period.end,
        )
        payload = events_payload(cfg, strategy_cfg, labeling, version)
        path = write_artifact(built, events_path(cfg, name, payload), payload)
        typer.echo(f"{name}: {len(built)} events -> {path}")
        frames.append(built)
    combined = pd.concat(frames, ignore_index=True)
    out = resolve_path(cfg.paths.reports_dir) / "events"
    out.mkdir(parents=True, exist_ok=True)
    (out / "dev_counts.md").write_text(to_markdown(combined, "Dev-period signal events"))
    typer.echo(strategy_totals(combined).to_string())


def _dev_strategies() -> dict[str, StrategyConfig]:
    """Return the development strategies, announcing the held-out ones that are skipped."""
    strategies = {}
    for name, strategy_cfg in load_strategy_configs().items():
        if strategy_cfg.held_out:
            typer.echo(f"{name}: held out, skipped")
        else:
            strategies[name] = strategy_cfg
    return strategies


@app.command()
def label(
    vbt_sample: Annotated[int, typer.Option(help="Events replayed through vectorbt")] = 1000,
) -> None:
    """Label dev events with the configured backend, cross-check, and write the label report."""
    from trade_filter_ml.artifacts import read_artifact, write_artifact
    from trade_filter_ml.backtest.vectorbt_adapter import cross_check
    from trade_filter_ml.data.access import data_version, load_bars
    from trade_filter_ml.labeling.labels import label_events, outcome_mismatch
    from trade_filter_ml.labeling.report import label_summary, to_markdown
    from trade_filter_ml.stages import events_path, events_payload, labels_path, labels_payload

    cfg = load_base_config()
    labeling = load_labeling_config()
    other = labeling.model_copy(
        update={"backend": "reference" if labeling.backend == "fynance" else "fynance"}
    )
    bars = load_bars(cfg, "dev")
    version = data_version(cfg)
    all_events, all_labels, mismatch, vbt_rows = [], [], {}, []
    for name, strategy_cfg in _dev_strategies().items():
        ev_payload = events_payload(cfg, strategy_cfg, labeling, version)
        events = read_artifact(events_path(cfg, name, ev_payload))
        labels = label_events(events, bars, labeling, cfg.costs, cfg.bar)
        payload = labels_payload(ev_payload, labeling, cfg.costs)
        path = write_artifact(labels, labels_path(cfg, name, payload), payload)
        alt = label_events(events, bars, other, cfg.costs, cfg.bar)
        reference = alt if other.backend == "reference" else labels
        mismatch[name] = outcome_mismatch(labels, alt)
        check = cross_check(
            events, bars, reference, labeling, sample_size=vbt_sample, seed=cfg.seed
        )
        vbt_rows.append(
            f"| {name} | {int(check['n'])} | {check['gross_sign_differs']:.1%} | "
            f"{check['median_abs_return_gap']:.2e} |"
        )
        typer.echo(f"{name}: {len(labels)} labels ({labeling.backend}) -> {path}")
        all_events.append(events)
        all_labels.append(labels)
    summary = label_summary(pd.concat(all_events), pd.concat(all_labels))
    report = to_markdown(summary, mismatch, f"Dev labels ({labeling.backend} backend)")
    report += (
        "\n## vectorbt replay vs reference labels (gross, before costs)\n\n"
        "| Strategy | Trades replayed | Return sign differs | Median abs return gap |\n"
        "| --- | --- | --- | --- |\n" + "\n".join(vbt_rows) + "\n"
    )
    out = resolve_path(cfg.paths.reports_dir) / "labels"
    out.mkdir(parents=True, exist_ok=True)
    (out / "dev.md").write_text(report)
    typer.echo(summary.to_string(float_format=lambda v: f"{v:.3f}"))


@app.command()
def baseline() -> None:
    """Report the unfiltered dev baseline per strategy, at 1x and 2x costs, for both backends."""
    from trade_filter_ml.artifacts import read_artifact
    from trade_filter_ml.backtest.baseline import baseline_metrics, to_markdown
    from trade_filter_ml.data.access import data_version, load_bars
    from trade_filter_ml.labeling.labels import label_events
    from trade_filter_ml.stages import events_path, events_payload

    cfg = load_base_config()
    labeling = load_labeling_config()
    bars = load_bars(cfg, "dev")
    version = data_version(cfg)
    rows: dict[tuple[str, str], dict[str, float]] = {}
    for name, strategy_cfg in _dev_strategies().items():
        events = read_artifact(
            events_path(cfg, name, events_payload(cfg, strategy_cfg, labeling, version))
        )
        for backend in ("fynance", "reference"):
            for multiplier in (1.0, 2.0):
                costs = cfg.costs.model_copy(update={"multiplier": multiplier})
                lab = labeling.model_copy(update={"backend": backend})
                labels = label_events(events, bars, lab, costs, cfg.bar)
                rows[(name, f"{backend}, {multiplier:g}x costs")] = baseline_metrics(
                    events, labels, cfg.backtest, cfg.dev_period.start, cfg.dev_period.end
                )
    note = (
        f"Every dev event taken at full size; each trade risks {cfg.backtest.risk_per_trade:.1%} "
        f"of capital at its stop; P&L booked at exit, not compounded. Round-trip cost at 1x is "
        f"{cfg.costs.round_trip:.2%}. Expectancy and win/loss averages are in R (net return / "
        "initial risk). Configured label backend: "
        f"{labeling.backend}."
    )
    out = resolve_path(cfg.paths.reports_dir) / "baseline"
    out.mkdir(parents=True, exist_ok=True)
    text = to_markdown(rows, "Unfiltered dev baseline", note)
    (out / "dev.md").write_text(text)
    typer.echo(text)


@app.command()
def dataset() -> None:
    """Build features and the model-ready dev dataset for every development strategy."""
    from trade_filter_ml.artifacts import read_artifact, write_artifact
    from trade_filter_ml.data.access import data_version, load_bars
    from trade_filter_ml.dataset.build import build_dataset, to_markdown
    from trade_filter_ml.features.build import build_features
    from trade_filter_ml.stages import (
        dataset_path,
        dataset_payload,
        events_path,
        events_payload,
        labels_path,
        labels_payload,
    )
    from trade_filter_ml.strategies import build_strategy

    cfg = load_base_config()
    labeling = load_labeling_config()
    feature_cfg = load_feature_config()
    bars = load_bars(cfg, "dev")
    version = data_version(cfg)
    tables = {}
    for name, strategy_cfg in _dev_strategies().items():
        ev_payload = events_payload(cfg, strategy_cfg, labeling, version)
        lab_payload = labels_payload(ev_payload, labeling, cfg.costs)
        events = read_artifact(events_path(cfg, name, ev_payload))
        labels = read_artifact(labels_path(cfg, name, lab_payload))
        strategies = {name: build_strategy(strategy_cfg)}
        features = build_features(events, bars, labels, strategies, feature_cfg, cfg.bar)
        table = build_dataset(events, labels, features, "dev")
        payload = dataset_payload(lab_payload, feature_cfg)
        path = write_artifact(table, dataset_path(cfg, name, payload), payload)
        typer.echo(f"{name}: {len(table)} rows x {table.shape[1]} columns -> {path}")
        tables[name] = table
    out = resolve_path(cfg.paths.reports_dir) / "dataset"
    out.mkdir(parents=True, exist_ok=True)
    report = to_markdown(tables, "Dev dataset")
    (out / "dev.md").write_text(report)
    typer.echo(report)


@app.command()
def synth(
    world: Annotated[str, typer.Option(help="null or planted")] = "planted",
    out: Annotated[Path | None, typer.Option(help="Output directory")] = None,
) -> None:
    """Generate a synthetic market and write its bars and ground-truth regimes."""
    from trade_filter_ml.synthetic import SyntheticConfig, generate

    if world not in ("null", "planted"):
        raise typer.BadParameter("world must be 'null' or 'planted'")
    data = generate(SyntheticConfig(world=world))  # type: ignore[arg-type]
    out_dir = out or resolve_path(Path("data/synthetic") / world)
    out_dir.mkdir(parents=True, exist_ok=True)
    data.bars.to_parquet(out_dir / "bars_1h.parquet", index=False)
    data.regimes.to_frame().to_parquet(out_dir / "regimes.parquet")
    typer.echo(f"wrote {len(data.bars)} bars to {out_dir}")
