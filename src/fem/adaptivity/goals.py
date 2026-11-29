"""Successive physical-mesh comparisons of a user-selected output."""

from dataclasses import dataclass
from typing import Callable

import numpy as np

from fem.common.errors import SolverError


@dataclass(frozen=True)
class GoalConvergence:
    observable: Callable
    relative_tolerance: float | np.ndarray
    absolute_tolerance: float | np.ndarray
    minimum_passes: int = 2
    consecutive_checks: int = 1

    def __call__(self, result, history, record):
        previous = history[-1] if history else {}
        if previous.get("status") == "pml_refine":
            # A shell-only change has its own observable and convergence check.
            record.update({k: v for k, v in previous.items() if k.startswith("goal_")})
            return previous["goal_converged"]
        values = np.asarray(self.observable(result))
        if values.dtype.kind not in "iufc" or not values.size or not np.isfinite(values).all():
            raise SolverError("The convergence observable must return finite numeric values.")
        values = values.astype(np.complex128, copy=True)
        try:
            relative = np.broadcast_to(self.relative_tolerance, values.shape)
            absolute = np.broadcast_to(self.absolute_tolerance, values.shape)
        except ValueError as exc:
            raise SolverError("Goal tolerance shapes must broadcast to the observable shape.") from exc
        before = previous.get("goal_values")
        change = None
        passed = False
        if before is not None:
            if values.shape != before.shape:
                raise SolverError("The convergence observable changed shape between physical meshes.")
            change = np.abs(values - before)
            limit = absolute + relative * np.maximum(np.abs(values), np.abs(before))
            passed = bool(np.all(change <= limit))
        checks = previous.get("goal_successful_checks", 0) + 1 if passed else 0
        passes = previous.get("goal_physical_passes", 0) + 1
        passed = checks >= self.consecutive_checks and passes >= self.minimum_passes
        record.update(goal_values=values, goal_absolute_change=change, goal_converged=passed,
                      goal_successful_checks=checks, goal_physical_passes=passes,
                      goal_relative_tolerance=self.relative_tolerance, goal_absolute_tolerance=self.absolute_tolerance)
        return passed
