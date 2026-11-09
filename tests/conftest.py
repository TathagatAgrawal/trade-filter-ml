"""Shared pytest fixtures."""

import os
import sys
import traceback
import warnings
from collections.abc import Iterator
from pathlib import Path

import pytest

from trade_filter_ml.config import BaseConfig, PathsConfig, Period


@pytest.hookimpl(tryfirst=True)
def pytest_pyfunc_call(pyfuncitem: pytest.Function) -> bool | None:
    """Run ``@pytest.mark.isolated`` test functions in a forked child process.

    Fixtures are built in the parent; only the test body runs in the child, so anything it
    imports (torch, via fynance or the MLP) never reaches the main pytest process. A failure in
    the child is reported with its traceback; a crash is reported with its exit status.
    """
    if pyfuncitem.get_closest_marker("isolated") is None:
        return None
    kwargs = {name: pyfuncitem.funcargs[name] for name in pyfuncitem._fixtureinfo.argnames}
    read_fd, write_fd = os.pipe()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)  # fork in a multi-threaded process
        pid = os.fork()
    if pid == 0:
        os.close(read_fd)
        try:
            pyfuncitem.obj(**kwargs)
            error = ""
        except BaseException:
            error = traceback.format_exc()
        with os.fdopen(write_fd, "w") as fh:
            fh.write(error)
        os._exit(0)
    os.close(write_fd)
    with os.fdopen(read_fd) as fh:
        error = fh.read()
    _, status = os.waitpid(pid, 0)
    if error:
        pytest.fail(f"isolated test failed in its child process:\n{error}", pytrace=False)
    if status != 0:
        pytest.fail(f"isolated test's child process crashed (wait status {status})", pytrace=False)
    return True


@pytest.fixture(autouse=True)
def _torch_stays_out_of_the_main_process() -> Iterator[None]:
    """Fail a test that loads torch in the main pytest process (it would break LightGBM tests).

    Tests of torch-dependent code (fynance labeling, the MLP) must be marked
    ``@pytest.mark.isolated`` so torch only ever loads in a throwaway child process.
    """
    loaded_before = "torch" in sys.modules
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
