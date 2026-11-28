"""Successive physical-mesh comparisons of a user-selected output."""

from dataclasses import dataclass
from typing import Callable

import numpy as np

from fem.common.errors import SolverError


@dataclass(frozen=True)
class GoalConvergence:
    observable: Callable
    relative_tolerance: float
    absolute_tolerance: float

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
        before = previous.get("goal_values")
        change = None
        passed = False
        if before is not None:
            if values.shape != before.shape:
                raise SolverError("The convergence observable changed shape between physical meshes.")
            change = np.abs(values - before)
            limit = self.absolute_tolerance + self.relative_tolerance * np.maximum(np.abs(values), np.abs(before))
            passed = bool(np.all(change <= limit))
        record.update(goal_values=values, goal_absolute_change=change, goal_converged=passed,
                      goal_relative_tolerance=self.relative_tolerance, goal_absolute_tolerance=self.absolute_tolerance)
        return passed
