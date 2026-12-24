"""Small shared contracts without coupling numerical implementations."""
from __future__ import annotations

from dataclasses import fields, dataclass, is_dataclass
from functools import cached_property
from importlib import import_module
from math import factorial
from types import MappingProxyType
from typing import Any, Literal, Mapping

import numpy as np

from .errors import ConfigurationError, NoResultError
from .pml import PMLSpec
from .validation import real_array, connectivity


def bounds(value, name="range"):
    """Normalize a physical extent or pair without implicit unit conversion."""
    raw = real_array(value, name)
    if raw.ndim == 0:
        pair = (0.0, float(raw))
    elif raw.shape == (2,):
        pair = tuple(raw)
    else:
        raise ConfigurationError(f"{name} must be a positive extent or finite increasing pair.")
    if pair[1] <= pair[0]:
        raise ConfigurationError(f"{name} must be a positive extent or finite increasing pair.")
    return pair


@dataclass(frozen=True)
class MeshSnapshot:
    """Physical mesh arrays for result inspection, independent of a mesher."""
    coordinates: np.ndarray
    elements: np.ndarray
    axes: tuple[str, ...]
    info: Mapping[str, Any]
    metadata: Mapping[str, Any]

    @property
    def nodes(self):
        return self.coordinates

    def _mapped_mesh(self):
        from skfem import MeshTri, MeshTet
        from fem.mesh.curved import with_geometry
        cls = MeshTri if len(self.axes) == 2 else MeshTet
        flat = cls(np.ascontiguousarray(self.nodes.T), np.ascontiguousarray(self.elements.T), sort_t=False)
        return with_geometry(flat, self.metadata["geometry"])

    @cached_property
    def cell_centers(self):
        """Map the reference barycentres through the physical coordinate map."""
        if "geometry" not in self.metadata:
            centers = self.nodes[self.elements].mean(axis=1)
        else:
            dim = len(self.axes)
            centers = self._mapped_mesh().mapping().F(np.full((dim, 1), 1 / (dim + 1)))[:, :, 0].T
        centers.flags.writeable = False
        return centers

    @cached_property
    def cell_measures(self):
        """Physical lengths, areas or volumes for weighting cell samples."""
        dim = len(self.axes)
        if "geometry" not in self.metadata:
            vertices = self.nodes[self.elements]
            measures = abs(np.linalg.det(vertices[:, 1:] - vertices[:, :1])) / factorial(dim)
        else:
            from fem.mesh.curved import cell_measures
            measures = cell_measures(self._mapped_mesh())
        measures.flags.writeable = False
        return measures

    def __post_init__(self):
        points = real_array(self.coordinates, "Mesh coordinates")
        if points.ndim == 1:
            points = points[:, None]
        if points.ndim != 2 or points.shape[1] != len(self.axes) or not np.isfinite(points).all():
            raise ConfigurationError("Mesh coordinates do not match the physical axes.")
        cells = connectivity(self.elements, len(points))
        points.flags.writeable = cells.flags.writeable = False
        object.__setattr__(self, "coordinates", points)
        object.__setattr__(self, "elements", cells)
        object.__setattr__(self, "axes", tuple(self.axes))
        object.__setattr__(self, "info", MappingProxyType(dict(self.info)))
        metadata = dict(self.metadata)
        if "geometry" in metadata:
            geometry = metadata["geometry"]
            if not isinstance(geometry, Mapping) or not {"vertices", "offsets"} <= geometry.keys():
                raise ConfigurationError("Mesh geometry needs control vertices and offsets.")
            vertices = connectivity(geometry["vertices"], len(points))
            offsets = real_array(geometry["offsets"], "Mesh geometry offsets")
            degree = vertices.shape[1]
            if (len(self.axes) not in (2, 3) or cells.shape[1] != len(self.axes) + 1
                    or degree not in (2, 3) or self.info.get("geometry_order") != degree
                    or offsets.shape != (len(vertices), len(self.axes))
                    or np.any(np.diff(vertices, axis=1) < 0) or np.any(vertices[:, 0] == vertices[:, -1])):
                raise ConfigurationError("Mesh geometry is inconsistent with its degree or dimension.")
            vertices.flags.writeable = offsets.flags.writeable = False
            metadata["geometry"] = MappingProxyType(dict(vertices=vertices, offsets=offsets))
        object.__setattr__(self, "metadata", MappingProxyType(metadata))


def mesh_snapshot(mesh, *, axes=None):
    if mesh is None or isinstance(mesh, MeshSnapshot):
        return mesh
    native = getattr(mesh, "mesh", mesh)
    points = getattr(mesh, "nodes", None)
    if points is None:
        points = native.p.T
    cells = getattr(mesh, "elements", None)
    if cells is None:
        cells = native.t.T
    points = np.asarray(points)
    dimension = 1 if points.ndim == 1 else points.shape[1]
    info = getattr(mesh, "info", {})
    if is_dataclass(info):
        info = {item.name: getattr(info, item.name) for item in fields(info)}
    metadata = {}
    for name in ("element_tags", "physical_names", "boundary_facets", "slave_nodes", "master_nodes", "geometry_revision"):
        value = getattr(mesh, name, None)
        if value is not None:
            metadata[name] = value
    if getattr(native, "geometry", None) is not None:
        metadata["geometry"] = native.geometry
    if dimension == 3 and "boundary_facets" in metadata and hasattr(native, "facets"):
        metadata["boundary_facets"] = {
            name: np.asarray(native.facets[:, indices].T, dtype=np.int64)
            for name, indices in metadata["boundary_facets"].items()
        }
    return MeshSnapshot(points, cells, tuple(axes or ("x", "y", "z")[:dimension]), info, metadata)


def _context_value(value):
    """Describe configured geometry as data, without serializing callbacks."""
    if is_dataclass(value):
        return {"type": type(value).__name__, **{item.name: _context_value(getattr(value, item.name))
                for item in fields(value) if not item.name.startswith("_")}}
    if isinstance(value, Mapping):
        return {key: _context_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return tuple(_context_value(item) for item in value)
    if callable(value):
        return {"type": "callback", "serialized": False}
    if value is None or isinstance(value, (str, int, float, complex, bool, np.ndarray, np.generic)):
        return value
    return {"type": type(value).__name__}


class SolverMixin:
    """Result presentation and finalization shared by public solver classes."""
    _goal_check = None

    def configure_goal_convergence(self, observable=None, *, relative_tolerance=0.01, absolute_tolerance=0.0,
                                   minimum_passes=2, consecutive_checks=1):
        """Stop physical refinement when each component of an observable stabilizes across successive meshes."""
        from fem.adaptivity.goals import GoalConvergence
        from .validation import positive_integer
        if observable is None:
            self._goal_check = None
            return
        if not callable(observable):
            raise ConfigurationError("observable must be a function of the solved result.")
        try:
            relative, absolute = np.broadcast_arrays(real_array(relative_tolerance, "relative_tolerance"),
                                                     real_array(absolute_tolerance, "absolute_tolerance"))
        except ValueError as exc:
            raise ConfigurationError("Goal tolerance arrays must have compatible shapes and finite real values.") from exc
        if not relative.size or np.any(relative < 0) or np.any(absolute < 0) or np.any((relative == 0) & (absolute == 0)):
            raise ConfigurationError("Each goal needs nonnegative tolerances with at least one positive value.")
        self._goal_check = GoalConvergence(observable,
                                           relative.item() if relative.ndim == 0 else relative,
                                           absolute.item() if absolute.ndim == 0 else absolute,
                                           positive_integer(minimum_passes, "minimum_passes", minimum=2),
                                           positive_integer(consecutive_checks, "consecutive_checks"))

    def configure_adaptivity(self, *, minimum_quality=None, max_growth=None,
                             stagnation_window=3, minimum_reduction=0.01, anisotropic=False):
        """Set candidate simplex quality, per-pass growth and residual progress limits."""
        from .validation import finite_real, positive_integer
        quality = None if minimum_quality is None else finite_real(minimum_quality, "minimum_quality")
        growth = None if max_growth is None else finite_real(max_growth, "max_growth")
        reduction = finite_real(minimum_reduction, "minimum_reduction")
        window = None if stagnation_window is None else positive_integer(stagnation_window, "stagnation_window")
        if quality is not None and not 0 <= quality <= 1:
            raise ConfigurationError("minimum_quality must be between zero and one.")
        if growth is not None and growth <= 1:
            raise ConfigurationError("max_growth must exceed one.")
        if not 0 <= reduction < 1:
            raise ConfigurationError("minimum_reduction must be in [0, 1).")
        if not isinstance(anisotropic, (bool, np.bool_)):
            raise ConfigurationError("anisotropic must be a boolean.")
        self._anisotropic_amr = bool(anisotropic)
        self._candidate_policy = quality, growth
        self._progress_policy = window, reduction

    def show(self, *, block: bool = True):
        if self.result is None:
            raise NoResultError("Call solve() before show(); the solver has no current result.")
        return self.result.show(block=block)

    def _finish_result(self, result):
        axes = self._physical_axes
        snapshot = mesh_snapshot(self.mesh_data, axes=axes)
        geometry = getattr(self, "geometry", None)
        context = {key: _context_value(getattr(geometry, key)) for key in
            ("background", "exterior", "regions", "materials", "boundaries", "potentials", "charges",
             "pmls", "outer_boundary", "pec_sheets", "pec_slots") if hasattr(geometry, key)}
        context.update({key: _context_value(getattr(self, key)) for key in
            ("outer_potential", "pml") if hasattr(self, key)})
        if hasattr(self, "_boundary_kind"):
            context["boundary"] = _context_value(self._boundary_kind)
        if hasattr(self, '_scene_context'):
            context.update(self._scene_context())
        if "pml_profiles" in getattr(result, "metadata", {}):
            context["pmls"] = [{"type": "PMLSpec", **p} for p in result.metadata["pml_profiles"]]
        snapshot = MeshSnapshot(snapshot.coordinates, snapshot.elements, snapshot.axes,
            snapshot.info, {**snapshot.metadata, "context": context})
        result._set_mesh_snapshot(snapshot)
        self._result = result
        return result


class ElectromagneticSolverMixin(SolverMixin):
    def __setattr__(self, name, value):
        if name == "frequency" and name in vars(self):
            raise ConfigurationError("The frequency is fixed. Construct a new solver or run a sweep.")
        super().__setattr__(name, value)

    def add_pml(
        self, *, thickness: float | Literal["auto"] = "auto", order: int = 3,
        sigma_max: float = 5.0, direction: str = "all",
    ) -> PMLSpec:
        """Add a polynomial PML on selected exterior sides. Auto thickness is one third wavelength."""
        width = self.wavelength / 3 if isinstance(thickness, str) and thickness == "auto" else thickness
        direction = self._pml_direction(direction)
        spec = PMLSpec(width, order, sigma_max, direction)
        spec.sides(self._pml_axes)
        return self._add_pml_spec(spec)

    def _pml_direction(self, direction):
        direction = str(direction).strip().lower()
        if direction == "both":
            direction = "all"
        if self._pml_axes == "x":
            direction = {"all": "x", "left": "x-", "right": "x+"}.get(direction, direction)
        return direction

    def _add_pml_spec(self, spec):
        return self.geometry.add_pml(spec)

    @property
    def wavelength(self):
        """Free-space wavelength in metres, derived from frequency in hertz."""
        from .constants import C_0
        return C_0 / self.frequency


class IndexedMode:
    """A local position within one returned mode collection."""

    __slots__ = ("_mesh_snapshot",)
    index: int

    @property
    def _mesh_geometry(self):
        mesh = getattr(self, "_mesh_snapshot", None)
        return mesh.metadata.get("geometry") if mesh is not None else None

    @property
    def mode_id(self) -> int | None:
        """Field identity, or None for untracked or ambiguous individual vectors."""
        return self.metadata.get("mode_id")

    @property
    def tracking(self):
        """Read-only identity and subspace diagnostics, including the untracked state."""
        from fem.tracking.api import ModeIdentity
        return ModeIdentity.from_metadata(self.metadata)

    @property
    def rank(self) -> int:
        """One-based position for engineering labels, independent of tracking ID."""
        return self.index + 1


def indexed_modes(modes):
    """Reindex only displaced modes, such as after filtering by polarization."""
    from dataclasses import replace
    return tuple(mode if mode.index == i else replace(mode, index=i)
                 for i, mode in enumerate(modes))


class ResultMixin:
    """The supported plotting and persistence surface of a numerical result."""
    # Explicit diagnostic fields prevent unrelated metadata from entering the
    # public solve report just because its name starts with "solver".
    _diagnostic_keys = frozenset({
        "mode_tracking", "next_mode_id", "truncated_degenerate_cluster", "symmetry_group", "degeneracy_tolerance",
        "requested_backend", "selection_reason", "fallback_reason", "linear_backward_errors", "precision",
        "ndofs", "element_order", "geometry_order", "quadrature_order", "solve_seconds", "rejected_candidates",
        "mode_diagnostics", "gauss_convention", "warnings", "factorizer", "gpu_execution",
        "adaptive_history", "adaptive_residual", "adaptive_converged",
        "max_refinements", "adaptive_tolerance", "mesh_adaptation_frequency", "mesh_adaptation_frequencies", "backend", "eigensolver",
        "method", "methods", "candidate_count", "neff_guess",
        "requested_direction", "brillouin_zone", "residual_tolerance", "divergence_tolerance",
        "pml_converged", "pml_history", "pml_profiles", "pml_tolerances",
    })

    @property
    def solve_info(self):
        from .diagnostics import SolveInfo
        values = {key: value for key, value in self.metadata.items() if key in self._diagnostic_keys}
        if hasattr(self, "backend"):
            values.setdefault("backend", self.backend)
        if "brillouin_zone" in values:
            values["period"] = self.period
        return SolveInfo(values)

    def _result_api(self):
        family = type(self).__module__.rsplit(".", 1)[0]
        return import_module(f"{family}.result_api")

    def _set_mesh_snapshot(self, snapshot):
        """Share the mesh with standalone mode plots without archiving it per mode."""
        object.__setattr__(self, "_mesh_snapshot", snapshot)
        for mode in getattr(self, "modes", ()):
            object.__setattr__(mode, "_mesh_snapshot", snapshot)

    @property
    def mesh_data(self):
        snapshot = getattr(self, "_mesh_snapshot", None)
        if snapshot is not None:
            return snapshot
        native = getattr(self, "mesh", None)
        return mesh_snapshot(native) if native is not None else None

    def show(self, *, block: bool = True):
        if not isinstance(block, bool):
            raise ConfigurationError("block must be a boolean.")
        from .viewer import show
        return show(self, block=block)

    def plot(self, *, component: str | None = None, quantity: str = "real", mode: int = 0):
        return self._result_api().plot_result(self, component=component, quantity=quantity, mode=mode)

    def save(self, path):
        return self._result_api().save_result(self, path)
