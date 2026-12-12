"""Build a normalized planar OCC partition with explicit material and wall provenance."""
from __future__ import annotations

from dataclasses import dataclass

from .exceptions import MeshError
from .geometry import BoundaryRegion, Circle, GeometryModel2D, Polygon, Rectangle


@dataclass(frozen=True, slots=True)
class PlanarDomain:
    """OCC entity IDs valid only inside the current Gmsh session."""

    surface_tags: dict[int, int]
    groups: dict[int, list[int]]
    names: dict[int, str]
    conductors: dict[int, BoundaryRegion]
    refinements: dict[int, set[int]]


def _add_occ_shape(gmsh: object, shape: object, origin: tuple[float, float], scale: float) -> tuple[int, int]:
    from fem.common.shapes import Shape
    from fem.common._occ import add_shape
    if isinstance(shape, Shape):
        return add_shape(gmsh, shape, origin, scale)
    occ = gmsh.model.occ
    x0, y0 = origin
    if isinstance(shape, Rectangle):
        return (
            2,
            occ.addRectangle(
                (shape.x[0] - x0) * scale,
                (shape.y[0] - y0) * scale,
                0.0,
                (shape.x[1] - shape.x[0]) * scale,
                (shape.y[1] - shape.y[0]) * scale,
            ),
        )
    if isinstance(shape, Circle):
        outer = occ.addDisk(
            (shape.center[0] - x0) * scale,
            (shape.center[1] - y0) * scale,
            0.0,
            shape.radius * scale,
            shape.radius * scale,
        )
        if shape.inner_radius is None:
            return 2, outer
        inner = occ.addDisk(
            (shape.center[0] - x0) * scale,
            (shape.center[1] - y0) * scale,
            0.0,
            shape.inner_radius * scale,
            shape.inner_radius * scale,
        )
        cut, _ = occ.cut([(2, outer)], [(2, inner)], removeObject=True, removeTool=True)
        if len(cut) != 1:
            raise MeshError("Gmsh could not construct the annular material region.")
        return cut[0]
    if isinstance(shape, Polygon):
        points = [occ.addPoint((x - x0) * scale, (y - y0) * scale, 0.0) for x, y in shape.points]
        lines = [occ.addLine(points[i], points[(i + 1) % len(points)]) for i in range(len(points))]
        return 2, occ.addPlaneSurface([occ.addCurveLoop(lines)])
    raise MeshError(f"Unsupported Gmsh shape {type(shape).__name__}.")


def _base_cells(occ, geometry, items, scale):
    """Split rectangles at both material interfaces and PML faces before fragmentation."""
    xmin, xmax = geometry.x_span
    ymin, ymax = geometry.y_span
    pml_x, pml_y = geometry.pml_interfaces()
    xcuts = {xmin, xmax, *pml_x}
    ycuts = {ymin, ymax, *pml_y}
    for item in items:
        if isinstance(item.shape, Rectangle):
            xcuts.update(item.shape.x)
            ycuts.update(item.shape.y)
    xs = sorted(x for x in xcuts if xmin <= x <= xmax)
    ys = sorted(y for y in ycuts if ymin <= y <= ymax)
    return [
        (2, occ.addRectangle((left - xmin) * scale, (low - ymin) * scale, 0.,
                             (right - left) * scale, (high - low) * scale))
        for left, right in zip(xs[:-1], xs[1:], strict=True)
        for low, high in zip(ys[:-1], ys[1:], strict=True)
    ]


def _fragment(gmsh, geometry, origin, scale):
    """Keep the fragment map for curved shapes, whose centroid can lie outside them."""
    occ = gmsh.model.occ
    items = (*geometry.regions, *geometry.boundaries, *geometry.refinements)
    cells = _base_cells(occ, geometry, items, scale)
    curved = [item for item in items if not isinstance(item.shape, Rectangle)]
    inputs = [*cells, *(_add_occ_shape(gmsh, item.shape, origin, scale) for item in curved)]
    if len(inputs) > 1:
        _, fragments = occ.fragment([inputs[0]], inputs[1:], removeObject=True, removeTool=True)
        if len(fragments) != len(inputs):
            raise MeshError("Gmsh returned an incomplete OCC fragment provenance map.")
    else:
        fragments = [inputs]
    domain = {int(tag) for part in fragments[:len(cells)] for dim, tag in part if dim == 2}
    membership = {
        item.id: {int(tag) for dim, tag in part if dim == 2}
        for item, part in zip(curved, fragments[len(cells):], strict=True)
    }
    occ.synchronize()
    return domain, membership


def _contains(item, entity, center, membership):
    if item.id in membership:
        return entity in membership[item.id]
    return bool(item.shape.contains(*center))


def build_domain(gmsh, geometry: GeometryModel2D, origin, scale: float) -> PlanarDomain:
    """Remove conductor interiors and label every remaining surface before sizing."""
    domain, membership = _fragment(gmsh, geometry, origin, scale)
    occ = gmsh.model.occ
    excluded = []
    tags = {}
    curves = {}
    groups = {}
    refinements = {item.id: set() for item in geometry.refinements}
    names = {1: "background", **{i: region.name for i, region in enumerate(geometry.regions, 2)}}
    for _, entity in gmsh.model.getEntities(2):
        if entity not in domain:
            excluded.append((2, entity))
            continue
        x, y, _ = occ.getCenterOfMass(2, entity)
        center = (x / scale + origin[0], y / scale + origin[1])
        owners = [wall for wall in geometry.boundaries if _contains(wall, entity, center, membership)]
        if len(owners) > 1:
            conflicts = ", ".join(repr(wall.name) for wall in owners)
            raise MeshError(
                "Overlapping conductor regions are ambiguous; merge them into "
                f"one boundary object or make them merely adjacent: {conflicts}."
            )
        if owners:
            for _, curve in gmsh.model.getBoundary([(2, entity)], oriented=False):
                curves[curve] = owners[0]
            excluded.append((2, entity))
            continue

        # Last material wins. A sizing region never alters this precedence.
        tag = 1
        for index, region in enumerate(geometry.regions, 2):
            if _contains(region, entity, center, membership):
                tag = index
        tags[entity] = tag
        groups.setdefault(tag, []).append(entity)
        for region in geometry.refinements:
            if _contains(region, entity, center, membership):
                refinements[region.id].add(entity)

    if not tags:
        raise MeshError("Perfect-conductor/impedance objects remove the complete solve domain.")
    if excluded:
        occ.remove(excluded, recursive=True)
        occ.synchronize()
    for tag, entities in groups.items():
        gmsh.model.addPhysicalGroup(2, entities, tag)
        gmsh.model.setPhysicalName(2, tag, names[tag])
    return PlanarDomain(tags, groups, names, curves, refinements)
