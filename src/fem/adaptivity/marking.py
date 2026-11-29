"""Residual-based cell selection for RF driven and periodic mode solvers."""

import numpy as np

from fem.common.errors import ConfigurationError
from fem.common.validation import positive_real
from .policy import bulk_mark


class RFAdaptivityMixin:
    _marking_strategy = "growth"
    _marking_fraction = 0.5
    _refinement_factor = 2.0
    _target_growth = 1.7

    def configure_adaptivity(self, *, minimum_quality=None, max_growth=None, stagnation_window=3,
                             minimum_reduction=0.01, anisotropic=False, marking_strategy=None,
                             marking_fraction=None, refinement_factor=2.0, target_growth=1.7):
        """Choose which cells to refine and configure candidate acceptance limits."""
        strategy = marking_strategy
        if strategy is None:
            strategy = "growth" if marking_fraction is None else "bulk"
        if strategy not in ("growth", "fraction_of_worst_error", "fraction_of_elements", "bulk"):
            raise ConfigurationError("Choose growth, fraction_of_worst_error, fraction_of_elements or bulk for marking_strategy.")
        if strategy == "growth" and marking_fraction is not None:
            raise ConfigurationError("Growth marking uses target_growth. Use marking_fraction with a fraction-based strategy.")
        fraction = 0.5 if marking_fraction is None else positive_real(marking_fraction, "marking_fraction")
        factor = positive_real(refinement_factor, "refinement_factor")
        growth = positive_real(target_growth, "target_growth")
        if fraction > 1 or factor <= 1 or growth <= 1:
            raise ConfigurationError("marking_fraction must be at most one. refinement_factor and target_growth must exceed one.")
        if getattr(self, "_physical_axes", ()) == ("x",) and factor != 2:
            raise ConfigurationError("Line mesh adaptation bisects intervals and requires refinement_factor=2.")
        super().configure_adaptivity(minimum_quality=minimum_quality, max_growth=max_growth,
                                     stagnation_window=stagnation_window, minimum_reduction=minimum_reduction,
                                     anisotropic=anisotropic)
        self._marking_strategy = strategy
        self._marking_fraction = fraction
        self._refinement_factor = factor
        self._target_growth = growth

    def _mark_cells(self, squared_errors, dimension):
        fraction = self._marking_fraction
        if self._marking_strategy == "bulk":
            return bulk_mark(squared_errors, fraction)
        if self._marking_strategy == "fraction_of_worst_error":
            peak = squared_errors.max()
            threshold = fraction**2 * peak
            return np.flatnonzero((squared_errors > threshold) | (squared_errors == peak))
        if self._marking_strategy == "growth":
            # Reducing diameter by r in d dimensions predicts r**d children.
            volume_ratio = self._refinement_factor ** (-dimension)
            fraction = min(1., (self._target_growth - 1.) * volume_ratio / (1. - volume_ratio))
            fraction *= getattr(self, "_growth_marking_scale", 1.)
        count = max(1, int(np.ceil(fraction * len(squared_errors))))
        return np.argsort(-squared_errors, kind="stable")[:count]
