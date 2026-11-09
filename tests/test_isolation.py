"""Tests for process-isolation guards and import hygiene."""

import subprocess
import sys

import pytest

from trade_filter_ml.isolation import ProcessConflictError, require_absent, require_compatible

HEAVY = ("torch", "lightgbm", "fynance")


def test_require_absent_passes_when_module_not_loaded() -> None:
    """No error is raised when none of the listed modules are imported."""
    require_absent("demo", ["surely_not_a_real_module_name"])


def test_require_absent_raises_when_module_loaded() -> None:
    """A loaded conflicting module produces a clear error naming it."""
    with pytest.raises(ProcessConflictError, match="imported json"):
        require_absent("demo", ["json"])


def test_require_compatible_ignores_unknown_library() -> None:
    """Libraries without registered conflicts are always allowed."""
    require_compatible("numpy")


def test_lightgbm_guard_fires_after_torch_import() -> None:
    """In a fresh interpreter, importing torch makes the LightGBM guard raise."""
    code = (
        "import torch\n"
        "from trade_filter_ml.isolation import ProcessConflictError, require_compatible\n"
        "try:\n"
        "    require_compatible('lightgbm')\n"
        "except ProcessConflictError:\n"
        "    print('guarded')\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "guarded"


def test_package_import_loads_no_heavy_libraries() -> None:
    """Importing every trade_filter_ml module loads neither torch, LightGBM nor fynance."""
    code = (
        "import importlib, pkgutil, sys\n"
        "import trade_filter_ml\n"
        "for m in pkgutil.walk_packages(trade_filter_ml.__path__, 'trade_filter_ml.'):\n"
        "    importlib.import_module(m.name)\n"
        f"print(','.join(h for h in {HEAVY!r} if h in sys.modules))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == ""
