"""Name-to-component registries used by every extension point (strategies, models, ...).

Configs refer to components by name; a component becomes available by decorating it with
``REGISTRY.register("name")``. Unknown names fail at config-load time, before any computation.
"""

from collections.abc import Callable, Iterator


class Registry[T]:
    """A mapping from unique names to registered components of one kind."""

    def __init__(self, kind: str) -> None:
        """Create an empty registry; ``kind`` is used in error messages (e.g. "strategy")."""
        self.kind = kind
        self._items: dict[str, T] = {}

    def register(self, name: str) -> Callable[[T], T]:
        """Return a decorator that registers a component under ``name``."""

        def decorator(item: T) -> T:
            """Store ``item`` under ``name``, refusing duplicates."""
            if name in self._items:
                raise ValueError(f"{self.kind} {name!r} is already registered")
            self._items[name] = item
            return item

        return decorator

    def get(self, name: str) -> T:
        """Return the component registered under ``name``."""
        try:
            return self._items[name]
        except KeyError:
            available = ", ".join(sorted(self._items)) or "<none>"
            raise KeyError(f"unknown {self.kind} {name!r}; available: {available}") from None

    def names(self) -> list[str]:
        """Return all registered names, sorted."""
        return sorted(self._items)

    def __contains__(self, name: object) -> bool:
        """Return whether ``name`` is registered."""
        return name in self._items

    def __iter__(self) -> Iterator[str]:
        """Iterate over registered names in sorted order."""
        return iter(self.names())

    def __len__(self) -> int:
        """Return the number of registered components."""
        return len(self._items)
