"""Validated waveguide size controls and Gmsh background fields, in physical units."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fem.common._mesh_sizing import append_size_view, curve_size_fields, size_view

from ._mesh_domain import PlanarDomain
from .exceptions import MeshError
from .geometry import GeometryModel2D


@dataclass(frozen=True, slots=True)
class Sizing:
    maximum: float
    material_aware: bool
    k0: float | None
    wavelength_count: int
    interface_factor: float | None
    interface_width: float | None
    boundary_factor: float | None
    boundary_width: float | None
    refinement_scale: float


def _maximum_size(width, height, max_element_size, resolution):
    if isinstance(max_element_size, (bool, np.bool_)):
        raise MeshError("max_element_size must be finite and positive.")
    if resolution is not None:
        if isinstance(resolution, (str, bytes)):
            raise MeshError("resolution must be a two-entry integer tuple.")
        try:
            entries = tuple(resolution)
        except TypeError as exc:
            raise MeshError("resolution must be a two-entry integer tuple.") from exc
        if len(entries) != 2:
            raise MeshError("resolution must be a two-entry integer tuple.")
        parsed: list[int] = []
        for value in entries:
            if (
                isinstance(value, (bool, np.bool_, str, bytes))
                or not np.isscalar(value)
            ):
                raise MeshError("resolution entries must be finite integers.")
            try:
                numeric = float(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise MeshError("resolution entries must be finite integers.") from exc
            if not np.isfinite(numeric) or numeric != int(numeric):
                raise MeshError("resolution entries must be finite integers.")
            parsed.append(int(numeric))
        nx, ny = parsed
        if nx < 2 or ny < 2:
            raise MeshError("both resolution entries must be at least two.")
        resolution_size = min(width / nx, height / ny)
        max_element_size = (
            resolution_size
            if max_element_size is None
            else min(float(max_element_size), resolution_size)
        )
    if max_element_size is None:
        max_element_size = min(width, height) / 24.0
    maximum = float(max_element_size)
    if not np.isfinite(maximum) or maximum <= 0.0:
        raise MeshError("max_element_size must be finite and positive.")
    return maximum


def _refinement_band(name, factor, width):
    if factor is not None:
        if isinstance(factor, (bool, np.bool_)):
            raise MeshError(f"{name} must be in (0, 1] or None.")
        factor = float(factor)
        if not np.isfinite(factor) or not 0.0 < factor <= 1.0:
            raise MeshError(f"{name} must be in (0, 1] or None.")
    if width is not None:
        if isinstance(width, (bool, np.bool_)):
            raise MeshError(f"{name}_width must be finite and positive.")
        width = float(width)
        if not np.isfinite(width) or width <= 0.0:
            raise MeshError(f"{name}_width must be finite and positive.")
        if factor is None:
            raise MeshError(f"{name}_width requires {name}.")
    return factor, width


def validate_sizing(width, height, *, max_element_size, resolution, material_aware, vacuum_wavenumber,
                    wavelength_elements, interface_refinement, interface_refinement_width,
                    boundary_refinement, boundary_refinement_width, refinement_scale) -> Sizing:
    maximum = _maximum_size(width, height, max_element_size, resolution)
    if not isinstance(material_aware, (bool, np.bool_)):
        raise MeshError("material_aware must be a boolean.")
    if (
        isinstance(wavelength_elements, (bool, np.bool_))
        or int(wavelength_elements) != wavelength_elements
        or wavelength_elements < 4
    ):
        raise MeshError("wavelength_elements must be an integer of at least four.")
    wavelength_count = int(wavelength_elements)
    if vacuum_wavenumber is not None:
        k0 = float(vacuum_wavenumber)
        if not np.isfinite(k0) or k0 <= 0.0:
            raise MeshError("vacuum_wavenumber must be finite and positive.")
    else:
        k0 = None
    interface = _refinement_band("interface_refinement", interface_refinement, interface_refinement_width)
    wall = _refinement_band("boundary_refinement", boundary_refinement, boundary_refinement_width)
    refinement_scale = float(refinement_scale)
    if not np.isfinite(refinement_scale) or refinement_scale <= 0.0:
        raise MeshError("internal refinement scale must be finite and positive.")
    return Sizing(maximum, bool(material_aware), k0, wavelength_count,
                  *interface, *wall, refinement_scale)


def _material_wavenumber_scale(material: object) -> float:
    """Return a conservative local ``k/k0`` proxy for a diagonal material."""

    epsilon = np.asarray(material.eps_r, dtype=np.complex128)  # type: ignore[attr-defined]
    permeability = np.asarray(material.mu_r, dtype=np.complex128)  # type: ignore[attr-defined]
    return float(
        np.sqrt(np.max(np.abs(epsilon)) * np.max(np.abs(permeability)))
    )


def _material_targets(materials, groups, sizing):
    wavenumbers = {tag: _material_wavenumber_scale(materials[tag]) for tag in groups}
    if not np.isfinite(tuple(wavenumbers.values())).all():
        raise MeshError("The local material wavenumber estimate is not finite.")
    tiny = np.finfo(float).tiny
    maximum = sizing.maximum
    if not sizing.material_aware:
        if sizing.k0 is not None:
            k = sizing.k0 * max(max(wavenumbers.values()), tiny)
            maximum = min(maximum, 2.0 * np.pi / (k * sizing.wavelength_count))
        return dict.fromkeys(groups, maximum)
    reference = max(min(wavenumbers.values()), tiny)
    targets = {}
    for tag, local in wavenumbers.items():
        local = max(local, tiny)
        target = min(maximum, maximum * reference / local)
        if sizing.k0 is not None:
            target = min(target, 2.0 * np.pi / (sizing.k0 * local * sizing.wavelength_count))
        targets[tag] = target
    return targets


class _Fields:
    """Accumulate size constraints and convert metres to normalized CAD lengths once."""

    def __init__(self, gmsh, maximum, scale):
        self.gmsh = gmsh
        self.field = gmsh.model.mesh.field
        self.maximum = self.minimum = maximum
        self.scale = scale
        self.ids = []

    def constant(self, entities, target):
        if not entities:
            return
        field = self.field.add("Constant")
        self.field.setNumber(field, "VIn", target * self.scale)
        self.field.setNumber(field, "VOut", self.maximum * self.scale)
        self.field.setNumbers(field, "SurfacesList", entities)
        self.ids.append(field)
        self.minimum = min(self.minimum, target)

    def transition(self, curves, target, width, *, plateau=0.0):
        if not curves:
            return
        distance = self.field.add("Distance")
        self.field.setNumbers(distance, "CurvesList", curves)
        self.field.setNumber(distance, "Sampling", 100)
        threshold = self.field.add("Threshold")
        self.field.setNumber(threshold, "InField", distance)
        self.field.setNumber(threshold, "SizeMin", target * self.scale)
        self.field.setNumber(threshold, "SizeMax", self.maximum * self.scale)
        self.field.setNumber(threshold, "DistMin", plateau * self.scale)
        self.field.setNumber(threshold, "DistMax", width * self.scale)
        self.ids.append(threshold)
        self.minimum = min(self.minimum, target)

    def install(self, origin, tolerance, adaptive_sizes):
        gmsh = self.gmsh
        self.ids.extend(curve_size_fields(gmsh, tolerance, self.scale, self.maximum))
        if adaptive_sizes is not None:
            self.minimum = min(self.minimum, float(np.min(adaptive_sizes[1])))
            view = size_view(gmsh, adaptive_sizes, origin, self.scale)
            append_size_view(gmsh, view, self.ids)
        if len(self.ids) == 1:
            self.field.setAsBackgroundMesh(self.ids[0])
        elif self.ids:
            combined = self.field.add("Min")
            self.field.setNumbers(combined, "FieldsList", self.ids)
            self.field.setAsBackgroundMesh(combined)
        floor = 1e-12 if tolerance is not None else max(self.minimum * self.scale * 0.05, 1e-12)
        gmsh.option.setNumber("Mesh.MeshSizeMax", self.maximum * self.scale)
        gmsh.option.setNumber("Mesh.MeshSizeMin", floor)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 24)


def _edge_fields(fields, domain, materials, targets, sizing, adjacency):
    """Group curves by target, ignoring internal PML and same-material partitions."""
    interfaces, walls = {}, {}
    for curve, adjacent in adjacency:
        if len(adjacent) == 1 and sizing.boundary_factor is not None:
            tag = domain.surface_tags[adjacent[0]]
            target = sizing.boundary_factor * targets[tag]
            walls.setdefault(target, []).append(curve)
        elif len(adjacent) > 1 and sizing.interface_factor is not None:
            tags = {domain.surface_tags[entity] for entity in adjacent}
            jumps = {(tuple(materials[t].eps_r), tuple(materials[t].mu_r)) for t in tags}
            if len(jumps) > 1:
                target = sizing.interface_factor * min(targets[t] for t in tags)
                interfaces.setdefault(target, []).append(curve)
    for target, curves in interfaces.items():
        fields.transition(curves, target, sizing.interface_width or 2.0 * target)
    for target, curves in walls.items():
        width = sizing.boundary_width or 3.0 * target
        fields.transition(curves, target, width, plateau=min(target, 0.5 * width))


def apply_sizing(gmsh, geometry: GeometryModel2D, domain: PlanarDomain, sizing: Sizing, *,
                 origin, scale, geometry_tolerance, adaptive_sizes):
    materials = {1: geometry.background,
                 **{i: region.material for i, region in enumerate(geometry.regions, 2)}}
    targets = _material_targets(materials, domain.groups, sizing)
    fields = _Fields(gmsh, sizing.maximum, scale)
    cutoff = sizing.maximum * (1.0 - 32.0 * np.finfo(float).eps)
    if sizing.material_aware:
        for tag, entities in domain.groups.items():
            if targets[tag] < cutoff:
                fields.constant(entities, targets[tag])
    else:
        uniform = next(iter(targets.values()))
        if uniform < cutoff:
            fields.constant(list(domain.surface_tags), uniform)

    # One adjacency pass serves local refinements, material interfaces and all walls.
    adjacency = []
    if (sizing.interface_factor or sizing.boundary_factor
            or any(item.transition_width for item in geometry.refinements)):
        for _, curve in gmsh.model.getEntities(1):
            upward, _ = gmsh.model.getAdjacencies(1, curve)
            adjacent = [int(entity) for entity in upward if int(entity) in domain.surface_tags]
            adjacency.append((int(curve), adjacent))
    for item in geometry.refinements:
        selected = domain.refinements[item.id]
        target = min(sizing.maximum, item.max_element_size * sizing.refinement_scale)
        fields.constant(sorted(selected), target)
        if item.transition_width > 0.0 and selected:
            curves = []
            for curve, adjacent in adjacency:
                neighbors = set(adjacent)
                if neighbors & selected and (neighbors - selected or len(neighbors) == 1):
                    curves.append(curve)
            fields.transition(curves, target, item.transition_width)
    _edge_fields(fields, domain, materials, targets, sizing, adjacency)
    fields.install(origin, geometry_tolerance, adaptive_sizes)
