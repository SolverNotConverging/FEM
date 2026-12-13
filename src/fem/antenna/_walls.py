"""Resolve Cartesian impedance patches on the exposed faces of antenna conductors."""

from collections.abc import Mapping
from dataclasses import replace

import numpy as np
from skfem import FacetBasis

from fem.common import materials, shapes
from fem.common.constants import ETA_0
from fem.common.contracts import _context_value
from fem.common.errors import ConfigurationError, GeometryError


_SIDES = ("x-", "x+", "y-", "y+", "z-", "z+")
_IMPEDANCES = (materials.SurfaceImpedance, materials.GoodConductor)


def impedance_faces(shape):
    """Return the supported planar faces in global Cartesian coordinates."""
    if isinstance(shape, shapes.Difference):
        # A cut keeps only surviving portions of the original bounding planes.
        # Complete removal of a requested face is detected on the conforming mesh.
        return impedance_faces(shape.shape)
    if isinstance(shape, shapes.Transformed) and shape.dimension == 3:
        rotation = np.eye(3)
        while isinstance(shape, shapes.Transformed):
            rotation = rotation @ shape.matrix
            shape = shape.shape
        # Both signs are supported for each eligible axis. Map the original
        # normals to global axes, excluding oblique sides of rotated solids.
        source = impedance_faces(shape)
        axes = set()
        for axis, normal in zip("xyz", rotation.T, strict=True):
            if axis + "+" in source:
                target = np.argmax(abs(normal))
                if np.max(abs(abs(normal) - np.eye(3)[target])) <= 1e-12:
                    axes.add("xyz"[target])
        return tuple(side for side in _SIDES if side[0] in axes)
    if isinstance(shape, shapes.Box) or (
        isinstance(shape, shapes.Extrusion) and type(shape.shape) is shapes.Rectangle
    ):
        return _SIDES
    if isinstance(shape, (shapes.Cylinder, shapes.Extrusion)):
        return ("z-", "z+")
    return ()


def validate_impedances(shape, material, assignments):
    if assignments is None:
        return {}
    if not isinstance(assignments, Mapping):
        raise ConfigurationError("face_impedances must map face names to impedance materials.")
    if not assignments:
        return {}
    if material != materials.PEC and not isinstance(material, _IMPEDANCES):
        raise ConfigurationError("Face impedances require a PEC or impedance conductor.")
    sides = impedance_faces(shape)
    for side, wall in assignments.items():
        if side not in sides:
            raise GeometryError(
                f"Unsupported impedance face {side!r} for {type(shape).__name__}. "
                "Use a box or rectangular extrusion, or a z cap of a cylinder or extrusion."
            )
        if not isinstance(wall, _IMPEDANCES):
            raise ConfigurationError(f"Face {side!r} needs a SurfaceImpedance or GoodConductor.")
    return {side: assignments[side] for side in sides if side in assignments}


def is_wall(key):
    """Positive region numbers and named face patches exclude numerical port cuts."""
    return isinstance(key, tuple) or key > 0


def wall_material(regions, assignments, key):
    if isinstance(key, tuple):
        owner, side = key
        return assignments[owner][side]
    return regions[key - 1][1]


def patch_facets(mesh, faces, conductors=None):
    """Record the actual triangles on each patch, omitting port reference planes."""
    patches = {}
    for key, facets in faces.items():
        if isinstance(key, tuple):
            owner, side = key
            if conductors is not None:
                facets = np.intersect1d(facets, conductors)
                if not len(facets):
                    raise GeometryError(
                        f"Waveguide ports replace the entire impedance face {side} of region {owner}."
                    )
            patches.setdefault(owner, {})[side] = mesh.facets[:, facets].T
    return patches


def partition_faces(mesh, snapshot, faces, regions, assignments):
    """Split before PML attachment so remeshing and PML extension preserve every group."""
    groups = faces.copy()
    context = snapshot.metadata["context"]
    descriptions = list(context["regions"])
    length = np.ptp(mesh.p, axis=1).max()
    for owner, values in assignments.items():
        shape = regions[owner - 1][0]
        descriptions[owner - 1] = {
            **descriptions[owner - 1],
            "face_impedances": _context_value(values),
        }
        remaining = groups.pop(owner, np.empty(0, dtype=int))
        for side in values:
            axis = "xyz".index(side[0])
            low, high = shape.bounds[2 * axis : 2 * axis + 2]
            plane = low if side[1] == "-" else high
            # All three vertices must be coplanar. Only the original owner's
            # exposed triangles can match, even when other solids touch it.
            tol = min(length * 1e-9, (high - low) * 1e-5)
            vertices = mesh.p[axis, mesh.facets[:, remaining]]
            selected = np.all(abs(vertices - plane) <= tol, axis=0)
            if not selected.any():
                raise GeometryError(f"No exposed impedance face {side} on region {owner}.")
            groups[owner, side] = remaining[selected]
            remaining = remaining[~selected]
        if len(remaining):
            groups[owner] = remaining

    boundaries = {"pec": [], "sibc": []}
    for key, facets in groups.items():
        if is_wall(key):
            wall = wall_material(regions, assignments, key)
            boundaries["pec" if wall == materials.PEC else "sibc"].append(facets)
    metadata = {
        **snapshot.metadata,
        "context": {**context, "regions": descriptions},
        "boundary_facets": {
            name: mesh.facets[:, np.concatenate(parts)].T
            for name, parts in boundaries.items()
            if parts
        },
        "face_impedance_facets": patch_facets(mesh, groups),
    }
    return replace(snapshot, metadata=metadata), groups


def trace_power(face, coeff, conductance):
    """Time-averaged outgoing power per triangle of an admittance boundary."""
    e = face.interpolate(coeff)
    tangent = e - face.normals * np.sum(face.normals * e, axis=0)
    return 0.5 * conductance * np.sum(face.dx * np.sum(abs(tangent) ** 2, axis=0), axis=1)


def surface_losses(basis, coeff, quadrature, keys, walls, regions):
    """Time-averaged absorbed power from the same tangential trace used in assembly."""
    totals = {}
    losses = {}
    for key, (facets, ratio) in zip(keys, walls, strict=True):
        owner = key[0] if isinstance(key, tuple) else key
        shape = regions[owner - 1][0]
        sheet = isinstance(shape, shapes.Sheet)
        conductance = ratio.real / ETA_0
        power = 0.0
        if conductance or sheet:
            for start in range(0, len(facets), 2048):
                face = FacetBasis(
                    basis.mesh,
                    basis.elem,
                    facets=facets[start : start + 2048],
                    intorder=quadrature,
                    dofs=basis.dofs,
                )
                if conductance:
                    watts = trace_power(face, coeff, conductance)
                else:
                    watts = np.zeros(len(face.find))
                power += float(watts.sum())
                if sheet:
                    # Facet normals point out of each simulated volume, toward
                    # the sheet. A cell on its positive side sees a negative normal.
                    normal = face.normals["xyz".index(shape.axis), :, 0]
                    sides = losses.setdefault(owner, {})
                    for suffix, mask in (("+", normal < 0), ("-", normal > 0)):
                        if mask.any():
                            side = shape.axis + suffix
                            sides[side] = sides.get(side, 0.0) + float(watts[mask].sum())
        totals[owner] = totals.get(owner, 0.0) + power
        if isinstance(key, tuple):
            losses.setdefault(owner, {})[key[1]] = power
    return {
        "surface_loss_w": sum(totals.values(), 0.0),
        "region_surface_losses_w": totals,
        "face_impedance_losses_w": losses,
    }
