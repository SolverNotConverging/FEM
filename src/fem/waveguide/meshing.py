"""One- and two-dimensional conforming FEM discretization."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from skfem import MeshLine, MeshTri

from fem.mesh.gmsh_session import gmsh_session
from fem.mesh.curved import attach_geometry, read_geometry, retry_curved_mesh
from fem.common.discretization import geometry_degree

from ._mesh_domain import PlanarDomain, build_domain
from ._mesh_sizing import apply_sizing, validate_sizing
from .exceptions import MeshError
from .geometry import GeometryModel1D, GeometryModel2D, Interval


@dataclass(frozen=True, slots=True)
class MeshInfo:
    nodes: int
    elements: int
    minimum_edge: float
    maximum_edge: float
    requested_maximum_edge: float
    element_order: int
    material_aware: bool = False
    interface_refinement: float | None = None
    boundary_refinement: float | None = None
    refinement_regions: int = 0
    geometry_order: int = 2


@dataclass(frozen=True, slots=True)
class FEMMesh1D:
    mesh: MeshLine
    nodes: NDArray[np.float64]
    info: MeshInfo
    geometry_revision: int
    element_tags: NDArray[np.int32] | None = None
    physical_names: dict[int, str] | None = None

    def __post_init__(self):
        if self.element_tags is not None and len(self.element_tags) != self.mesh.nelements:
            raise MeshError("Expected one material tag per interval.")


@dataclass(frozen=True, slots=True)
class FEMMesh2D:
    mesh: MeshTri
    element_tags: NDArray[np.int32]
    physical_names: dict[int, str]
    boundary_facets: dict[str, NDArray[np.int64]]
    info: MeshInfo
    geometry_revision: int

    @property
    def nodes(self) -> NDArray[np.float64]:
        return np.asarray(self.mesh.p.T, dtype=float)

    @property
    def elements(self) -> NDArray[np.int64]:
        return np.asarray(self.mesh.t.T, dtype=np.int64)


def discretize_1d(
    geometry: GeometryModel1D,
    *,
    resolution: int | None = None,
    max_element_size: float | None = None,
    element_order: int = 1,
    geometry_order: int | str = 2,
    vacuum_wavenumber: float | None = None,
    wavelength_elements: int = 10,
    material_aware: bool = True,
) -> FEMMesh1D:
    """Create an interface-conforming, material-aware line mesh.

    ``resolution`` and ``max_element_size`` define the target in the
    lowest-index interval.  In material-aware mode that size is reduced in
    proportion to the local index estimate
    ``sqrt(max(abs(epsilon)) * max(abs(mu)))``, so a high-Dk interval receives
    more elements without moving its exact material interfaces.  When
    ``vacuum_wavenumber`` is supplied, the local size is also limited to one
    material wavelength divided by ``wavelength_elements``.

    Set ``material_aware=False`` for a uniform target size.  The shortest
    wavelength is still respected, but its target is then applied throughout
    the domain instead of only in the high-wavenumber intervals.
    """

    if isinstance(element_order, (bool, np.bool_)) or element_order not in (1, 2):
        raise MeshError("The current 1D backend supports element_order=1 or 2.")
    width = geometry.x_span[1] - geometry.x_span[0]
    if isinstance(max_element_size, (bool, np.bool_)):
        raise MeshError("max_element_size must be finite and positive.")
    if resolution is None and max_element_size is None:
        resolution = 24
    if resolution is not None:
        if isinstance(resolution, bool) or int(resolution) != resolution or resolution < 2:
            raise MeshError("resolution must be an integer of at least two elements.")
        target = width / int(resolution)
        if max_element_size is not None:
            target = min(target, float(max_element_size))
    else:
        target = float(max_element_size)  # type: ignore[arg-type]
    if not np.isfinite(target) or target <= 0.0:
        raise MeshError("max_element_size must be finite and positive.")
    if (
        isinstance(wavelength_elements, (bool, np.bool_))
        or int(wavelength_elements) != wavelength_elements
        or wavelength_elements < 4
    ):
        raise MeshError("wavelength_elements must be an integer of at least four.")
    wavelength_count = int(wavelength_elements)
    if not isinstance(material_aware, (bool, np.bool_)):
        raise MeshError("material_aware must be a boolean.")
    if vacuum_wavenumber is not None:
        k0 = float(vacuum_wavenumber)
        if not np.isfinite(k0) or k0 <= 0.0:
            raise MeshError("vacuum_wavenumber must be finite and positive.")
    else:
        k0 = None

    interfaces = {geometry.x_span[0], geometry.x_span[1]}
    for region in geometry.regions:
        if isinstance(region.shape, Interval):
            interfaces.update(region.shape.x)
    for boundary in geometry.boundaries:
        if isinstance(boundary.shape, Interval):
            interfaces.update(boundary.shape.x)
    for pml in geometry.pmls:
        for side in pml.sides("x"):
            interfaces.update(pml.mesh_cuts(geometry.x_span, side))

    ordered = sorted(
        value
        for value in interfaces
        if geometry.x_span[0] <= value <= geometry.x_span[1]
    )
    midpoints = np.asarray(
        [
            0.5 * (left + right)
            for left, right in zip(ordered[:-1], ordered[1:], strict=True)
        ],
        dtype=float,
    )
    epsilon, mu = geometry.material_at(midpoints)
    local_index = np.sqrt(
        np.max(np.abs(epsilon), axis=0) * np.max(np.abs(mu), axis=0)
    )
    if not np.isfinite(local_index).all():
        raise MeshError("The local material wavenumber estimate is not finite.")
    reference_index = max(float(np.min(local_index)), np.finfo(float).tiny)
    if bool(material_aware):
        size_density = np.maximum(local_index / reference_index, 1.0)
        wavelength_density = np.maximum(local_index, np.finfo(float).tiny)
    else:
        size_density = np.ones_like(local_index)
        wavelength_density = np.full_like(
            local_index,
            max(float(np.max(local_index)), np.finfo(float).tiny),
        )

    nodes: list[float] = []
    for segment, (left, right) in enumerate(
        zip(ordered[:-1], ordered[1:], strict=True)
    ):
        local_target = target / float(size_density[segment])
        if k0 is not None:
            local_k = k0 * float(wavelength_density[segment])
            wavelength_target = (
                np.inf
                if local_k <= np.finfo(float).tiny
                else 2.0 * np.pi / (local_k * wavelength_count)
            )
            local_target = min(local_target, wavelength_target)
        count = max(1, int(np.ceil((right - left) / local_target)))
        nodes.extend(np.linspace(left, right, count + 1)[:-1])
    nodes.append(ordered[-1])
    coordinates = np.asarray(nodes, dtype=float)
    edges = np.diff(coordinates)
    # Tag cells like the 2D mesher: 1 is the background, later regions win overlaps.
    centres = 0.5 * (coordinates[:-1] + coordinates[1:])
    element_tags = np.ones(centres.size, dtype=np.int32)
    physical_names = {1: "background"}
    for tag, region in enumerate(geometry.regions, start=2):
        element_tags[region.shape.contains(centres)] = tag
        physical_names[tag] = region.name
    return FEMMesh1D(
        mesh=MeshLine(coordinates),
        nodes=coordinates,
        info=MeshInfo(
            nodes=coordinates.size,
            geometry_order=geometry_degree(geometry_order),
            elements=coordinates.size - 1,
            minimum_edge=float(edges.min()),
            maximum_edge=float(edges.max()),
            requested_maximum_edge=float(target),
            element_order=element_order,
            material_aware=bool(material_aware),
        ),
        geometry_revision=geometry.revision,
        element_tags=element_tags,
        physical_names=physical_names,
    )


def _edge_extrema(points: NDArray[np.float64], triangles: NDArray[np.int64]) -> tuple[float, float]:
    pairs = np.concatenate((triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]))
    lengths = np.linalg.norm(points[pairs[:, 0]] - points[pairs[:, 1]], axis=1)
    return float(lengths.min()), float(lengths.max())


def _triangle_tags(gmsh, domain: PlanarDomain, gmsh_element_tags):
    """Recover material IDs in the global triangle order returned by Gmsh."""
    material_by_element: dict[int, int] = {}
    for entity, material_tag in domain.surface_tags.items():
        _, tags_by_type, _ = gmsh.model.mesh.getElements(2, entity)
        for tags_for_entity in tags_by_type:
            material_by_element.update(
                (int(element), material_tag) for element in tags_for_entity
            )
    try:
        return np.fromiter(
            (material_by_element[int(element)] for element in gmsh_element_tags),
            dtype=np.int32,
            count=len(gmsh_element_tags),
        )
    except KeyError as exc:
        raise MeshError("Gmsh lost a material surface association during meshing.") from exc


def _exposed_edges(gmsh, domain: PlanarDomain, lookup):
    """Map exposed Gmsh line elements to their exact CAD boundary owners."""
    exposed = gmsh.model.getBoundary([(2, tag) for tag in domain.surface_tags],
                                     combined=True, oriented=False)
    boundary_edges = {}
    for _, curve in exposed:
        owner = domain.conductors.get(curve)
        _, lines = gmsh.model.mesh.getElementsByType(1, curve)
        for a, b in np.asarray(lines).reshape(-1, 2):
            edge = tuple(sorted((lookup[int(a)], lookup[int(b)])))
            boundary_edges[edge] = owner
    return boundary_edges


def _extract_mesh(gmsh, domain: PlanarDomain, origin, scale):
    """Convert normalized CAD coordinates back to metres before closing the session."""
    node_tags, coordinates, _ = gmsh.model.mesh.getNodes()
    points = np.asarray(coordinates, dtype=float).reshape(-1, 3)[:, :2] / scale
    points += np.asarray(origin)
    gmsh_element_tags, connectivity = gmsh.model.mesh.getElementsByType(2)
    if len(gmsh_element_tags) == 0:
        raise MeshError("Gmsh generated no first-order triangular elements.")
    lookup = {int(tag): index for index, tag in enumerate(node_tags)}
    raw = np.asarray(connectivity, dtype=np.int64).reshape(-1, 3)
    triangles = np.fromiter(
        (lookup[int(tag)] for tag in raw.ravel()),
        dtype=np.int64,
        count=raw.size,
    ).reshape(-1, 3)
    material_tags = _triangle_tags(gmsh, domain, gmsh_element_tags)
    boundary_edges = _exposed_edges(gmsh, domain, lookup)
    return points, triangles, material_tags, boundary_edges


def _facet_tags(mesh, boundary_edges, outer_boundary):
    kinds: dict[str, list[int]] = {"outer_pec": [], "outer_pmc": []}
    for facet in mesh.boundary_facets():
        edge = tuple(sorted(mesh.facets[:, facet]))
        if edge not in boundary_edges:
            raise MeshError(f"Boundary facet {facet} has no exposed OCC curve.")
        owner = boundary_edges[edge]
        names = {f"outer_{outer_boundary}"} if owner is None else {owner.name, owner.kind}
        for name in names:
            kinds.setdefault(name, []).append(int(facet))
    return {name: np.asarray(values, dtype=np.int64) for name, values in kinds.items()}


@retry_curved_mesh
def discretize_2d(
    geometry: GeometryModel2D,
    *,
    geometry_order: int | str = 2,
    geometry_tolerance: float | None = None,
    _curve_density: int = 24,
    adaptive_sizes=None,
    max_element_size: float | None = None,
    resolution: tuple[int, int] | None = None,
    element_order: int = 1,
    material_aware: bool = True,
    vacuum_wavenumber: float | None = None,
    wavelength_elements: int = 10,
    interface_refinement: float | None = None,
    interface_refinement_width: float | None = None,
    boundary_refinement: float | None = 0.5,
    boundary_refinement_width: float | None = None,
    _refinement_scale: float = 1.0,
) -> FEMMesh2D:
    """Generate a conforming, optionally material-aware Gmsh mesh.

    ``max_element_size`` is a global Gmsh characteristic-size target.  With
    ``material_aware=True`` each material receives a smaller local target in
    proportion to its propagation-wavenumber proxy
    ``sqrt(max(abs(epsilon_i)) * max(abs(mu_i)))``.  An optional
    ``interface_refinement`` in ``(0, 1]`` further scales the edge target near
    material jumps.  Refinement controls stored on ``geometry`` are applied
    without changing material or boundary provenance.
    """

    if isinstance(element_order, (bool, np.bool_)) or element_order not in (1, 2):
        raise MeshError("The 2D backend supports element_order=1 or 2.")
    width = geometry.x_span[1] - geometry.x_span[0]
    height = geometry.y_span[1] - geometry.y_span[0]
    sizing = validate_sizing(
        width, height, max_element_size=max_element_size, resolution=resolution,
        material_aware=material_aware, vacuum_wavenumber=vacuum_wavenumber,
        wavelength_elements=wavelength_elements, interface_refinement=interface_refinement,
        interface_refinement_width=interface_refinement_width,
        boundary_refinement=boundary_refinement, boundary_refinement_width=boundary_refinement_width,
        refinement_scale=_refinement_scale,
    )
    try:
        import gmsh
    except Exception as exc:  # pragma: no cover - installation dependent
        raise MeshError("Gmsh could not be imported. Install the fem.waveguide dependencies.") from exc

    origin = (geometry.x_span[0], geometry.y_span[0])
    scale = 1.0 / max(width, height)
    geometry_order = geometry_degree(geometry_order)
    with gmsh_session(gmsh):
        try:
            domain = build_domain(gmsh, geometry, origin, scale)
            apply_sizing(gmsh, geometry, domain, sizing, origin=origin, scale=scale,
                         geometry_tolerance=geometry_tolerance, adaptive_sizes=adaptive_sizes)
            # Delaunay handles large gradients in the distance fields.
            gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", _curve_density)
            gmsh.option.setNumber("Mesh.Algorithm", 5)
            gmsh.model.mesh.generate(2)
            if adaptive_sizes is not None:
                from fem.adaptivity.remeshing import adapt_cad_interiors

                adapt_cad_interiors(gmsh, 2, adaptive_sizes, origin, scale)
            points, triangles, material_tags, boundary_edges = _extract_mesh(gmsh, domain, origin, scale)
            controls = read_geometry(gmsh, 2, geometry_order, origin, scale)
        except MeshError:
            raise
        except Exception as exc:
            raise MeshError(f"Gmsh failed to generate the FEM mode mesh: {exc}") from exc

    mesh = attach_geometry(MeshTri(points.T, triangles.T), controls)
    hmin, hmax = _edge_extrema(points, triangles)
    return FEMMesh2D(
        mesh=mesh,
        element_tags=material_tags,
        physical_names=domain.names,
        boundary_facets=_facet_tags(mesh, boundary_edges, geometry.outer_boundary),
        info=MeshInfo(
            nodes=points.shape[0],
            elements=triangles.shape[0],
            minimum_edge=hmin,
            maximum_edge=hmax,
            requested_maximum_edge=sizing.maximum,
            element_order=element_order,
            material_aware=bool(material_aware),
            interface_refinement=sizing.interface_factor,
            boundary_refinement=sizing.boundary_factor,
            refinement_regions=len(geometry.refinements),
            geometry_order=geometry_order,
        ),
        geometry_revision=geometry.revision,
    )


__all__ = [
    "FEMMesh1D",
    "FEMMesh2D",
    "MeshInfo",
    "discretize_1d",
    "discretize_2d",
]
