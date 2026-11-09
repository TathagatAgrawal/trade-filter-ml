"""Shared pytest fixtures."""

import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from trade_filter_ml.config import BaseConfig, PathsConfig, Period

# Set in the child interpreter that runs an isolated test, so the test runs normally there.
ISOLATED_CHILD_ENV = "TFML_ISOLATED_CHILD"


@pytest.hookimpl(tryfirst=True)
def pytest_pyfunc_call(pyfuncitem: pytest.Function) -> bool | None:
    """Run ``@pytest.mark.isolated`` tests in a fresh Python interpreter.

    Anything the test imports (torch, via fynance or the MLP) then never reaches the main pytest
    process, where it would break LightGBM. A fresh interpreter rather than ``fork``: on macOS a
    forked child of a process that has loaded system frameworks aborts as soon as it touches Metal
    (``torch.backends.mps.is_available()``). The child's output is attached to any failure.
    """
    if pyfuncitem.get_closest_marker("isolated") is None or os.environ.get(ISOLATED_CHILD_ENV):
        return None
    result = subprocess.run(
        [sys.executable, "-m", "pytest", pyfuncitem.nodeid, "-q", "-p", "no:cacheprovider"],
        cwd=pyfuncitem.config.rootpath,
        env={**os.environ, ISOLATED_CHILD_ENV: "1"},
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        output = (result.stdout + result.stderr)[-6000:]
        pytest.fail(f"isolated test failed in its child interpreter:\n{output}", pytrace=False)
    return True


@pytest.fixture(autouse=True)
def _torch_stays_out_of_the_main_process() -> Iterator[None]:
    """Fail a test that loads torch in the main pytest process (it would break LightGBM tests).

    Tests of torch-dependent code (fynance labeling, the MLP) must be marked
    ``@pytest.mark.isolated`` so torch only ever loads in a throwaway child process.
    """
    loaded_before = "torch" in sys.modules or bool(os.environ.get(ISOLATED_CHILD_ENV))
    yield
    if not loaded_before and "torch" in sys.modules:
        pytest.fail("test imported torch in the main pytest process; mark it @pytest.mark.isolated")


@pytest.fixture
def tmp_config(tmp_path: Path) -> BaseConfig:
    """Return a base config whose data paths live under ``tmp_path``."""
    return BaseConfig(
        symbols=("SYN1USDT", "SYN2USDT"),
        dev_period=Period(start="2020-03-01", end="2021-01-01"),
        holdout_period=Period(start="2021-01-01", end="2021-06-01"),
        data={"download_start": "2020-01-01"},
        paths=PathsConfig(
            raw_dir=tmp_path / "raw",
            clean_dir=tmp_path / "clean",
            derived_dir=tmp_path / "derived",
            reports_dir=tmp_path / "reports",
            mlruns_dir=tmp_path / "mlruns",
            preregistration_file=tmp_path / "preregistration.md",
        ),
    )
