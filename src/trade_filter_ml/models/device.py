"""Resolve the compute device for models that can use a GPU (only PyTorch on Apple Silicon)."""

from trade_filter_ml.config import ComputeConfig


def resolve_device(compute: ComputeConfig) -> str:
    """Return ``"mps"`` or ``"cpu"``; ``auto`` picks MPS when available, ``mps`` requires it."""
    import torch

    available = bool(torch.backends.mps.is_available())
    if compute.device == "mps" and not available:
        raise RuntimeError("compute.device is 'mps' but MPS is not available on this machine")
    if compute.device == "cpu":
        return "cpu"
    return "mps" if available else "cpu"
