"""Guarded access to cleaned bars: the only way pipeline code should read market data.

Two rules are enforced here rather than left to discipline:

- Holdout bars are returned only for a final run, and only once ``preregistration.md`` is
  committed and the working tree is clean, so the commit timestamp proves the configuration was
  frozen before the holdout was seen.
- Strategies marked ``held_out`` (the EMA crossover) may only be used in a final run.

Dev bars are every bar before ``dev_period.end``, including history before ``dev_period.start``,
which serves only as indicator warm-up. Events whose labels would need bars past the dev end are
dropped downstream rather than labeled with holdout data.
"""

import json
import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pandas as pd

from trade_filter_ml.config import BaseConfig, StrategyConfig, project_root, resolve_path
from trade_filter_ml.data.clean import bars_path, manifest_path
from trade_filter_ml.data.schema import validate_bars_schema

log = logging.getLogger(__name__)

DataPeriod = Literal["dev", "holdout"]


class DataAccessError(PermissionError):
    """Raised when code requests data it is not allowed to see in this run."""


@dataclass(frozen=True)
class AccessRecord:
    """One data access, kept so the run record can show whether the holdout was touched."""

    what: str
    period: str
    final_run: bool


ACCESS_LOG: list[AccessRecord] = []


def _git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """Run a git command in ``root`` without raising on non-zero exit."""
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=False)


def preregistration_committed(root: Path, prereg: Path) -> bool:
    """Return whether ``prereg`` is tracked by git and the working tree has no changes."""
    rel = prereg.relative_to(root) if prereg.is_absolute() else prereg
    if not (root / rel).exists():
        return False
    if _git(root, "ls-files", "--error-unmatch", str(rel)).returncode != 0:
        return False
    status = _git(root, "status", "--porcelain")
    return status.returncode == 0 and status.stdout.strip() == ""


def check_holdout_access(final_run: bool, root: Path, prereg: Path) -> None:
    """Raise unless this is a final run with a committed preregistration and a clean tree."""
    if not final_run:
        raise DataAccessError("holdout data is only available with final_run=True")
    if not preregistration_committed(root, prereg):
        raise DataAccessError(
            f"holdout requires {prereg} to be committed and the working tree to be clean"
        )


def check_strategy_access(strategy: StrategyConfig, final_run: bool) -> None:
    """Raise if a held-out strategy is requested outside a final run."""
    if strategy.held_out and not final_run:
        raise DataAccessError(f"strategy {strategy.name!r} is held out until the final run")


def data_version(cfg: BaseConfig) -> str:
    """Return the version id of the cleaned data, from the cleaning manifest."""
    path = manifest_path(resolve_path(cfg.paths.clean_dir))
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `trade-filter-ml clean` first")
    return str(json.loads(path.read_text())["data_version"])


def read_bars_unguarded(cfg: BaseConfig) -> pd.DataFrame:
    """Read every cleaned bar, bypassing the guards; for data validation only, never modeling."""
    path = bars_path(resolve_path(cfg.paths.clean_dir), cfg.bar_size)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `trade-filter-ml clean` first")
    return validate_bars_schema(pd.read_parquet(path))


def load_bars(
    cfg: BaseConfig,
    period: DataPeriod,
    *,
    symbols: tuple[str, ...] | None = None,
    final_run: bool = False,
) -> pd.DataFrame:
    """Return bars for ``period`` (all history before its end), enforcing the holdout guard."""
    if period == "holdout":
        root = project_root()
        check_holdout_access(final_run, root, resolve_path(cfg.paths.preregistration_file))
        end = cfg.holdout_period.end
    else:
        end = cfg.dev_period.end
    bars = read_bars_unguarded(cfg)
    keep = bars["open_time"] < end
    if symbols is not None:
        keep &= bars["symbol"].isin(symbols)
    ACCESS_LOG.append(AccessRecord("bars", period, final_run))
    log.info("loaded %s bars (final_run=%s)", period, final_run)
    return bars[keep].reset_index(drop=True)
