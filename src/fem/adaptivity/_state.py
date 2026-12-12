"""Checkpoint of mesh-dependent numerical state during refinement."""
from dataclasses import dataclass
from typing import Any


# Operators, meshes and solved arrays are replaced on refinement. Small mutable
# settings dictionaries get their own copy. Geometry, listeners, user hooks and
# method overrides belong to the owner and must survive a failed trial.
DISCRETIZATION = (
    "mesh_data", "_mesh_data", "native_mesh", "system", "_system", "_systems",
    "_discretized_revision", "_discretization_settings", "_discretize_options",
    "_mesh_settings", "_mesh_preset", "_refinement_scale", "_pml_strength_step",
    "_quadrature_order", "_mode_reference", "modes", "neff", "neff_TE", "neff_TM",
    "alpha", "beta", "gamma", "gammas", "coefficients", "eigenvalues", "eigenvectors",
)
_DRIVEN = (
    "_mesh", "_faces", "_surface", "_pml_layers", "_pml_wall", "_physical_domain",
    "_size", "_adaptive_sizes", "_physics_mesh_options", "_mesh_orders", "_cad_point_size",
    "_mesh_frequency", "_mesh_auto_materials", "_wavelength_elements", "_estimate",
)
_TRIAL = DISCRETIZATION + _DRIVEN + (
    "_symmetry_cache", "_gpu_resident_session", "_gpu_resident_estimate", "_refinement_factor",
    "mesh", "solution", "result", "_result",
)


@dataclass(frozen=True)
class AcceptedState:
    values: dict[str, Any]

    @classmethod
    def capture(cls, owner):
        attrs = vars(owner)
        values = {key: attrs[key] for key in _TRIAL if key in attrs}
        for key, value in values.items():
            if isinstance(value, dict):
                values[key] = value.copy()
        return cls(values)

    def restore(self, owner):
        attrs = vars(owner)
        for key in _TRIAL:
            if key in self.values:
                attrs[key] = self.values[key]
            else:
                attrs.pop(key, None)
