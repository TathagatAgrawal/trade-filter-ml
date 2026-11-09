"""Built-in models; importing this package registers them (without importing their libraries)."""

from trade_filter_ml.models.zoo import classic, mlp

__all__ = ["classic", "mlp"]
