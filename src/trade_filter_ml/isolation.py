"""Guards for libraries that cannot share a process.

On macOS, once ``torch`` is imported, multi-threaded LightGBM segfaults while building its
``Dataset``. ``import fynance`` imports ``torch`` too. The pipeline therefore keeps them in
separate processes, and code that needs one checks the other is absent before running.
"""

import sys
from collections.abc import Iterable

# Libraries that must not already be loaded when the key library is used.
CONFLICTS: dict[str, tuple[str, ...]] = {
    "lightgbm": ("torch",),
    "torch": ("lightgbm",),
}


class ProcessConflictError(RuntimeError):
    """Raised when a library is used in a process where a conflicting library is loaded."""


def loaded(modules: Iterable[str]) -> list[str]:
    """Return which of ``modules`` are already imported in this process."""
    return [m for m in modules if m in sys.modules]


def require_absent(component: str, modules: Iterable[str]) -> None:
    """Raise if any of ``modules`` is loaded, naming ``component`` as the code that needs this."""
    if present := loaded(modules):
        raise ProcessConflictError(
            f"{component} cannot run in a process that has imported {', '.join(present)}; "
            "run it in a separate worker process (see design/implementation-plan.md, "
            "'Process isolation')"
        )


def require_compatible(library: str) -> None:
    """Raise if any library known to conflict with ``library`` is already loaded."""
    require_absent(library, CONFLICTS.get(library, ()))
