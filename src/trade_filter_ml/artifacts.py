"""Content-addressed storage for derived tables (events, labels, features, ...).

Each artifact is a Parquet file named ``<name>-<key>.parquet`` under ``<derived_dir>/<stage>/``,
where ``key`` hashes everything that determines its content (configs, data version, period). A
JSON sidecar records that payload so any artifact can be traced back to its inputs.
"""

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import pandas as pd


def stable_hash(payload: Any, length: int = 12) -> str:
    """Return a short hash of a JSON-serializable payload, independent of key order."""
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:length]


def artifact_path(derived_dir: Path, stage: str, name: str, payload: Any) -> Path:
    """Return the path of the artifact identified by ``payload``."""
    return derived_dir / stage / f"{name}-{stable_hash(payload)}.parquet"


def code_version() -> str:
    """Return the git commit (``-dirty`` if there are uncommitted changes), or ``unknown``."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{commit}-dirty" if dirty else commit


def write_artifact(frame: pd.DataFrame, path: Path, payload: Any) -> Path:
    """Write ``frame`` and a JSON sidecar with ``payload``, row count and the producing commit.

    The key hashes configs and data version, not code: after a code change, rerun the stages. The
    sidecar's ``code_version`` shows which commit produced each artifact.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    meta = {
        "payload": payload,
        "n_rows": len(frame),
        "key": stable_hash(payload),
        "code_version": code_version(),
    }
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2, sort_keys=True, default=str))
    return path


def read_artifact(path: Path) -> pd.DataFrame:
    """Read an artifact written by :func:`write_artifact`."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run the stage that produces it first")
    return pd.read_parquet(path)
