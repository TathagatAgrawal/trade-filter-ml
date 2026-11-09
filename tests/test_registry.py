"""Tests for the generic component registry."""

import pytest

from trade_filter_ml.registry import Registry


def test_register_and_get_returns_component() -> None:
    """A registered component is retrievable by name and the decorator returns it unchanged."""
    registry: Registry[type] = Registry("widget")

    @registry.register("a")
    class A:
        """Dummy component."""

    assert registry.get("a") is A
    assert "a" in registry
    assert registry.names() == ["a"]
    assert len(registry) == 1


def test_duplicate_name_is_rejected() -> None:
    """Registering two components under one name raises."""
    registry: Registry[int] = Registry("widget")
    registry.register("a")(1)
    with pytest.raises(ValueError, match="already registered"):
        registry.register("a")(2)


def test_unknown_name_lists_available() -> None:
    """Looking up an unknown name raises a KeyError naming the available components."""
    registry: Registry[int] = Registry("widget")
    registry.register("b")(1)
    registry.register("a")(2)
    with pytest.raises(KeyError, match="available: a, b"):
        registry.get("c")
