"""Pre-registered success criteria, evaluated mechanically from an experiment's results.

The thresholds live in the experiment config (and, for the final run, in ``preregistration.md``),
so the verdict is computed, not eyeballed. A criterion whose input is missing (for example CPCV
was not run) is reported as not evaluated (``None``) rather than passed.
"""

import math
from collections.abc import Callable

from trade_filter_ml.config.schemas import FrozenModel


class CriteriaConfig(FrozenModel):
    """Thresholds from the brief's suggested success criteria."""

    random_percentile_min: float = 95.0
    max_drawdown_tolerance: float = 0.25  # ML drawdown may exceed unfiltered by at most 25%
    cpcv_path_share_min: float = 2 / 3
    ece_max: float = 0.05


def evaluate_criteria(result: dict[str, float], cfg: CriteriaConfig) -> dict[str, bool | None]:
    """Return pass (True), fail (False) or not evaluated (None) for each criterion.

    ``result`` keys used: ``expectancy_diff_low`` (lower CI bound of the expectancy lift),
    ``random_percentile``, ``ml_max_drawdown``, ``unfiltered_max_drawdown``,
    ``expectancy_diff_2x``, ``cpcv_path_share`` and ``ece``.
    """
    values = {
        k: float(v) for k, v in result.items() if isinstance(v, int | float) and math.isfinite(v)
    }

    def rule(keys: tuple[str, ...], passes: Callable[[], bool]) -> bool | None:
        """Evaluate ``passes`` only when every input is available."""
        return bool(passes()) if all(k in values for k in keys) else None

    return {
        "expectancy_lift": rule(
            ("expectancy_diff_low",), lambda: values["expectancy_diff_low"] > 0
        ),
        "beats_random": rule(
            ("random_percentile",),
            lambda: values["random_percentile"] >= cfg.random_percentile_min,
        ),
        "drawdown_ok": rule(
            ("ml_max_drawdown", "unfiltered_max_drawdown"),
            lambda: (
                values["ml_max_drawdown"]
                <= (1 + cfg.max_drawdown_tolerance) * values["unfiltered_max_drawdown"]
            ),
        ),
        "holds_at_2x_costs": rule(
            ("expectancy_diff_2x",), lambda: values["expectancy_diff_2x"] > 0
        ),
        "cpcv_paths": rule(
            ("cpcv_path_share",), lambda: values["cpcv_path_share"] >= cfg.cpcv_path_share_min
        ),
        "calibrated": rule(("ece",), lambda: values["ece"] <= cfg.ece_max),
    }
