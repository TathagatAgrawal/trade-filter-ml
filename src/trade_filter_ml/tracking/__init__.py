"""Run provenance and experiment tracking (MLflow, or a no-op tracker for tests).

Every tracked run records the git commit (refusing a dirty tree unless explicitly allowed), the
data version, config hashes, seeds, package versions, compute device and hardware, and whether
guarded data (the holdout) was accessed. MLflow uses a local SQLite store, so runs survive between
sessions without a server.
"""

import json
import platform
import subprocess
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from importlib.metadata import version
from pathlib import Path
from typing import Any, Protocol

from trade_filter_ml.artifacts import code_version
from trade_filter_ml.data.access import ACCESS_LOG

PACKAGES = ("numpy", "pandas", "scikit-learn", "lightgbm", "torch", "optuna", "purgedcv", "shap")


class DirtyTreeError(RuntimeError):
    """Raised when a tracked run starts with uncommitted changes and they are not allowed."""


def _hardware() -> str:
    """Return a short hardware description (CPU brand on macOS, else the processor string)."""
    try:
        brand = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        brand = platform.processor() or platform.machine()
    return f"{brand} ({platform.system()} {platform.machine()})"


@dataclass(frozen=True)
class RunContext:
    """Provenance of one experiment run."""

    code_version: str
    data_version: str
    config_hash: str
    seed: int
    device: str
    hardware: str
    final_run: bool
    packages: dict[str, str] = field(default_factory=dict)

    @classmethod
    def capture(
        cls,
        *,
        data_version: str,
        config_hash: str,
        seed: int,
        device: str,
        final_run: bool,
        allow_dirty: bool = False,
    ) -> "RunContext":
        """Capture the current provenance, refusing a dirty tree unless ``allow_dirty``."""
        commit = code_version()
        if commit.endswith("-dirty") and not allow_dirty:
            raise DirtyTreeError("commit your changes before a tracked run, or pass allow_dirty")
        packages = {}
        for name in PACKAGES:
            try:
                packages[name] = version(name)
            except Exception:
                packages[name] = "absent"
        return cls(
            commit, data_version, config_hash, seed, device, _hardware(), final_run, packages
        )

    def tags(self) -> dict[str, str]:
        """Return the context as flat string tags, including data accesses so far."""
        tags = {k: str(v) for k, v in asdict(self).items() if k != "packages"}
        tags["packages"] = json.dumps(self.packages, sort_keys=True)
        tags["data_access"] = json.dumps([asdict(a) for a in ACCESS_LOG])
        return tags


class Tracker(Protocol):
    """Minimal tracking interface used by the experiment runner."""

    @contextmanager
    def run(self, name: str, tags: Mapping[str, str], nested: bool = False) -> Iterator[None]:
        """Open a (possibly nested) run."""
        ...

    def log_params(self, params: Mapping[str, Any]) -> None:
        """Log parameters of the current run."""
        ...

    def log_metrics(self, metrics: Mapping[str, float]) -> None:
        """Log metrics of the current run."""
        ...

    def log_artifact(self, path: Path) -> None:
        """Attach a file to the current run."""
        ...


class NullTracker:
    """Tracker that records nothing (tests, dry runs)."""

    @contextmanager
    def run(self, name: str, tags: Mapping[str, str], nested: bool = False) -> Iterator[None]:
        """Do nothing."""
        yield

    def log_params(self, params: Mapping[str, Any]) -> None:
        """Do nothing."""

    def log_metrics(self, metrics: Mapping[str, float]) -> None:
        """Do nothing."""

    def log_artifact(self, path: Path) -> None:
        """Do nothing."""


class MlflowTracker:
    """MLflow tracker with a local SQLite backend and file artifact store."""

    def __init__(self, experiment: str, db_path: Path, artifact_dir: Path) -> None:
        """Point MLflow at the local store and select (or create) ``experiment``."""
        import mlflow

        self._mlflow = mlflow
        mlflow.set_tracking_uri(f"sqlite:///{db_path}")
        if mlflow.get_experiment_by_name(experiment) is None:
            mlflow.create_experiment(experiment, artifact_location=artifact_dir.resolve().as_uri())
        mlflow.set_experiment(experiment)

    @contextmanager
    def run(self, name: str, tags: Mapping[str, str], nested: bool = False) -> Iterator[None]:
        """Open an MLflow run with ``tags``."""
        with self._mlflow.start_run(run_name=name, nested=nested, tags=dict(tags)):
            yield

    def log_params(self, params: Mapping[str, Any]) -> None:
        """Log parameters, stringifying values MLflow cannot store directly."""
        self._mlflow.log_params({k: str(v)[:500] for k, v in params.items()})

    def log_metrics(self, metrics: Mapping[str, float]) -> None:
        """Log finite numeric metrics."""
        finite = {
            k: float(v)
            for k, v in metrics.items()
            if isinstance(v, int | float) and v == v and abs(v) != float("inf")
        }
        self._mlflow.log_metrics(finite)

    def log_artifact(self, path: Path) -> None:
        """Attach a file."""
        self._mlflow.log_artifact(str(path))
