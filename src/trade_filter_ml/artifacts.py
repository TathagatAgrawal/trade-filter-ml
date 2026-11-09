"""Content-addressed storage for derived tables (events, labels, features, ...).

Each artifact is a Parquet file named ``<name>-<key>.parquet`` under ``<derived_dir>/<stage>/``,
where ``key`` hashes everything that determines its content (configs, data version, period). A
JSON sidecar records that payload so any artifact can be traced back to its inputs.
"""

import hashlib
import json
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


def write_artifact(frame: pd.DataFrame, path: Path, payload: Any) -> Path:
    """Write ``frame`` and a JSON sidecar describing ``payload`` and the row count."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    meta = {"payload": payload, "n_rows": len(frame), "key": stable_hash(payload)}
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2, sort_keys=True, default=str))
    return path


def read_artifact(path: Path) -> pd.DataFrame:
    """Read an artifact written by :func:`write_artifact`."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run the stage that produces it first")
    return pd.read_parquet(path)
