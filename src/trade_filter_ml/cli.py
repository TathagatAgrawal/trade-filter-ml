"""Command-line entry point (``trade-filter-ml``); pipeline commands are added per phase."""

import json

import typer

from trade_filter_ml import __version__
from trade_filter_ml.config import (
    config_hash,
    load_base_config,
    load_labeling_config,
    load_strategy_configs,
)

app = typer.Typer(help="Meta-labeling pipeline for deterministic trading strategies.")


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
