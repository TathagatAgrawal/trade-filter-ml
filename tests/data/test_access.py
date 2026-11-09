"""Tests for the holdout and held-out-strategy guards on data access."""

import subprocess
from pathlib import Path

import pandas as pd
import pytest

from trade_filter_ml.config import BaseConfig, StrategyConfig
from trade_filter_ml.data import access
from trade_filter_ml.data.access import (
    DataAccessError,
    check_strategy_access,
    load_bars,
)
from trade_filter_ml.data.clean import bars_path
from trade_filter_ml.synthetic import SyntheticConfig, generate


def git(root: Path, *args: str) -> None:
    """Run a git command in ``root``, failing the test on error."""
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


@pytest.fixture
def project(tmp_path: Path, tmp_config: BaseConfig, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Create a git project in ``tmp_path`` with synthetic cleaned bars spanning dev and holdout."""
    monkeypatch.setenv("TFML_ROOT", str(tmp_path))
    synthetic = SyntheticConfig(symbols=tmp_config.symbols, start="2020-01-01", n_bars=24 * 520)
    path = bars_path(tmp_path / "clean", tmp_config.bar_size)
    path.parent.mkdir(parents=True)
    generate(synthetic).bars.to_parquet(path, index=False)
    (tmp_path / ".gitignore").write_text("clean/\n")
    git(tmp_path, "init", "-q")
    git(
        tmp_path,
        "-c",
        "user.email=t@t",
        "-c",
        "user.name=t",
        "commit",
        "-q",
        "--allow-empty",
        "-m",
        "init",
    )
    access.ACCESS_LOG.clear()
    return tmp_path


def commit_preregistration(root: Path) -> None:
    """Write and commit ``preregistration.md`` along with everything else in the tree."""
    (root / "preregistration.md").write_text("final config: ...\n")
    git(root, "add", "-A")
    git(root, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "prereg")


def test_dev_bars_end_before_holdout_and_include_warmup(
    project: Path, tmp_config: BaseConfig
) -> None:
    """Dev bars stop at the dev end and keep history before the dev start for warm-up."""
    bars = load_bars(tmp_config, "dev")
    assert bars["open_time"].max() < tmp_config.dev_period.end
    assert bars["open_time"].min() < tmp_config.dev_period.start
    assert access.ACCESS_LOG[-1] == access.AccessRecord("bars", "dev", False)


def test_dev_bars_can_be_filtered_by_symbol(project: Path, tmp_config: BaseConfig) -> None:
    """Requesting a subset of symbols returns only those."""
    bars = load_bars(tmp_config, "dev", symbols=("SYN1USDT",))
    assert set(bars["symbol"]) == {"SYN1USDT"}


def test_holdout_requires_final_run(project: Path, tmp_config: BaseConfig) -> None:
    """Holdout bars are refused outside a final run, even with a preregistration."""
    commit_preregistration(project)
    with pytest.raises(DataAccessError, match="final_run"):
        load_bars(tmp_config, "holdout")


def test_holdout_requires_committed_preregistration(project: Path, tmp_config: BaseConfig) -> None:
    """A final run without a committed preregistration is refused."""
    (project / "preregistration.md").write_text("draft\n")
    with pytest.raises(DataAccessError, match="committed"):
        load_bars(tmp_config, "holdout", final_run=True)


def test_holdout_requires_clean_tree(project: Path, tmp_config: BaseConfig) -> None:
    """Uncommitted changes after preregistration block holdout access."""
    commit_preregistration(project)
    (project / "preregistration.md").write_text("edited after commit\n")
    with pytest.raises(DataAccessError, match="clean"):
        load_bars(tmp_config, "holdout", final_run=True)


def test_holdout_allowed_after_preregistration(project: Path, tmp_config: BaseConfig) -> None:
    """With a committed preregistration and clean tree, a final run sees holdout bars."""
    commit_preregistration(project)
    bars = load_bars(tmp_config, "holdout", final_run=True)
    assert bars["open_time"].max() >= tmp_config.holdout_period.start
    assert bars["open_time"].max() < tmp_config.holdout_period.end
    assert access.ACCESS_LOG[-1] == access.AccessRecord("bars", "holdout", True)


def test_held_out_strategy_only_in_final_run() -> None:
    """A held-out strategy is refused outside a final run; development strategies pass."""
    held_out = StrategyConfig(name="ema_cross", held_out=True)
    with pytest.raises(DataAccessError, match="held out"):
        check_strategy_access(held_out, final_run=False)
    check_strategy_access(held_out, final_run=True)
    check_strategy_access(StrategyConfig(name="donchian"), final_run=False)


def test_missing_clean_data_has_helpful_error(
    tmp_config: BaseConfig, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Loading before cleaning points the user at the clean command."""
    monkeypatch.setenv("TFML_ROOT", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="trade-filter-ml clean"):
        load_bars(tmp_config, "dev")
    assert pd.Timestamp(0, tz="UTC") < tmp_config.dev_period.start
