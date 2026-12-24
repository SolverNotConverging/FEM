"""Finite-element electrostatic solution containers."""

from __future__ import annotations

from fem.common.contracts import ResultMixin

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

import numpy as np
from numpy.typing import NDArray

from .meshing import FEMMesh


@dataclass(frozen=True, slots=True)
class ElectrostaticResult(ResultMixin):
    def plot(self, *, component: str | None = None, quantity: str = "real"):
        """Return a Matplotlib figure in 1D or 2D, or a PyVista plotter in 3D."""
        return self._result_api().plot_result(self, component=component, quantity=quantity)

    mesh: FEMMesh
    potential: NDArray[np.float64]
    electric_field: NDArray[np.float64]
    displacement_field: NDArray[np.float64]
    reaction: NDArray[np.float64]
    conductor_charges: Mapping[str, float]
    energy: float
    residual_norm: float
    element_electric_field: NDArray[np.float64] | None = None
    element_displacement_field: NDArray[np.float64] | None = None
    adaptive_history: tuple[Mapping[str, object], ...] = ()

    potential_coefficients: NDArray[np.float64] | None = None

    requested_backend: str = "auto"
    backend: str = "unknown"
    method: str = "unknown"
    selection_reason: str | None = None
    fallback_reason: str | None = None
    charge_imbalance: float = 0.
    solve_seconds: float | None = None
    quadrature_order: int | None = None
    max_refinements: int | None = None
    adaptive_tolerance: float | None = None

    def __post_init__(self) -> None:
        if self.potential_coefficients is not None:
            coefficients = np.asarray(self.potential_coefficients, dtype=float)
            if coefficients.ndim != 1 or not np.isfinite(coefficients).all():
                raise ValueError("potential_coefficients must be a finite vector.")
            object.__setattr__(self, "potential_coefficients", coefficients)
        for name in ("potential", "electric_field", "displacement_field", "reaction"):
            values = np.asarray(getattr(self, name), dtype=float)
            if not np.isfinite(values).all():
                raise ValueError(f"{name} contains a non-finite FEM result.")
            object.__setattr__(self, name, values)
        for name in ("element_electric_field", "element_displacement_field"):
            value = getattr(self, name)
            if value is None:
                continue  # Compatibility with manually constructed older results.
            values = np.asarray(value, dtype=float)
            expected = (len(self.mesh.elements), self.mesh.nodes.shape[1])
            if values.shape != expected or not np.isfinite(values).all():
                raise ValueError(f"{name} must contain finite values with shape {expected}.")
            object.__setattr__(self, name, values)
        object.__setattr__(self, "conductor_charges", MappingProxyType(dict(self.conductor_charges)))
        object.__setattr__(self, "adaptive_history", tuple(
            MappingProxyType(dict(step)) for step in self.adaptive_history
        ))

    @property
    def metadata(self):
        return MappingProxyType({"time_convention": "static", "field_locations": {
            "potential": "node", "electric_field": "node", "displacement_field": "node",
            "element_electric_field": "cell", "element_displacement_field": "cell",
        }})

    @property
    def solve_info(self):
        from fem.common.diagnostics import SolveInfo
        return SolveInfo(dict(algebraic_residual=self.residual_norm, adaptive_history=self.adaptive_history,
                              adaptive_residual=self.adaptive_residual, adaptive_converged=self.adaptive_converged,
                              requested_backend=self.requested_backend, backend=self.backend,
                              method=self.method, charge_imbalance=self.charge_imbalance,
                              selection_reason=self.selection_reason, fallback_reason=self.fallback_reason,
                              element_order=self.mesh_data.info.get("element_order"),
                              geometry_order=self.mesh_data.info.get("geometry_order"),
                              quadrature_order=self.quadrature_order,
                              max_refinements=self.max_refinements, adaptive_tolerance=self.adaptive_tolerance,
                              ndofs=len(self.potential if self.potential_coefficients is None else self.potential_coefficients),
                              precision="float64", solve_seconds=self.solve_seconds))

    @property
    def adaptive_residual(self) -> float | None:
        return float(self.adaptive_history[-1]["residual"]) if self.adaptive_history else None

    @property
    def adaptive_converged(self) -> bool:
        return bool(self.adaptive_history and self.adaptive_history[-1]["status"] == "tolerance")

    @property
    def dimension(self) -> int:
        return self.mesh.nodes.shape[1]

    @property
    def coordinates(self) -> NDArray[np.float64]:
        return self.mesh.nodes

    @property
    def elements(self) -> NDArray[np.int64]:
        return self.mesh.elements

    def conductor_charge(self, name: str) -> float:
        try:
            return self.conductor_charges[name]
        except KeyError as exc:
            raise KeyError(f"No fixed-potential region named {name!r} exists in this result.") from exc


__all__ = ["ElectrostaticResult"]
