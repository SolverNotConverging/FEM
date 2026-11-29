"""Polynomial Cartesian coordinate stretches for time-harmonic solvers."""
from dataclasses import dataclass

import numpy as np

from .errors import ConfigurationError
from .validation import finite_real, positive_integer, positive_real


@dataclass(frozen=True)
class PMLSpec:
    thickness: float
    order: int = 3
    sigma_max: float = 5.0
    direction: str = "all"

    def __post_init__(self):
        positive_real(self.thickness, "PML thickness")
        positive_integer(self.order, "PML order")
        if finite_real(self.sigma_max, "PML sigma_max") < 0:
            raise ConfigurationError("PML sigma_max must be nonnegative.")
        self.sides("xyz")

    def sides(self, axes):
        return self.sides_for_direction(self.direction, axes)

    @staticmethod
    def sides_for_direction(direction, axes):
        if direction == "all":
            return tuple(axis + sign for axis in axes for sign in "-+")
        for axis in axes:
            if direction == axis:
                return axis + "-", axis + "+"
            if direction in (axis + "-", axis + "+"):
                return (direction,)
        raise ConfigurationError(f"Invalid PML direction {direction!r} for axes {axes}.")

    def stretch(self, depth):
        fraction = np.clip(np.asarray(depth, dtype=float) / self.thickness, 0, 1)
        return 1.0 - 1j * self.sigma_max * fraction**self.order

    def mesh_cuts(self, span, side, layers=1):
        wall, sign = (span[0], 1) if side.endswith("-") else (span[1], -1)
        return wall + sign * np.linspace(0., self.thickness, layers + 1)


@dataclass(frozen=True, kw_only=True)
class AutoModalPML(PMLSpec):
    """Nominal modal profile at the configuration frequency."""
    reference_frequency: float
    relative_tolerance: float
    absolute_tolerance: float
    max_checks: int

    def applied(self, frequency, step):
        strength = self.sigma_max * (self.reference_frequency / frequency) * 1.5**step
        return PMLSpec(self.thickness, self.order, strength, self.direction)

    def mesh_cuts(self, span, side, layers=1):
        return super().mesh_cuts(span, side, max(layers, 6))
