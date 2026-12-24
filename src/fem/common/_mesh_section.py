"""Curved tetrahedron sections for result plots and the workbench."""

import numpy as np

from ._mesh_display import tetra_grid


def _curved_section(
    points, elements, geometry, origin, normal, *, values=None, edge_values=None, compute_wires=True
):
    """Intersect the actual tetrahedra with a plane, omitting tessellation edges."""
    import pyvista as pv
    from vtkmodules.vtkFiltersGeneral import vtkTessellatorFilter

    # Restrict volume tessellation to a slab around the plane. The sum of the
    # absolute non-corner Lagrange weights is at most three for Q2 and Q3.
    axis = "xyz".index(normal[-1])
    delta = points[elements, axis] - origin[axis]
    pad = 3 * np.max(abs(geometry["offsets"][:, axis])) if geometry else 0.0
    active = np.flatnonzero((delta.min(axis=1) <= pad) & (delta.max(axis=1) >= -pad))
    if not len(active):
        return pv.PolyData(), None

    # Cutting a quadratic VTK cell directly can miss its curvature entirely
    # between control nodes. Tessellate first in plane-centred coordinates
    # to keep the two extreme slices exact through the VTK float conversion.
    if edge_values is not None:
        from skfem import MeshTet
        from skfem.refdom import RefTet

        # Both tetrahedral meshes number edges by sorted corner pairs.
        _, t2e = MeshTet.build_entities(elements.T, RefTet.edges)
        edge_values = edge_values[np.unique(t2e[:, active])]
    grid = tetra_grid(
        points - origin,
        elements[active],
        geometry,
        values=values,
        edge_values=edge_values,
        track_curvature=True,
    )
    if values is not None:
        grid, potential = grid
        grid.point_data["potential"] = potential
    grid.cell_data["parent"] = active
    tessellator = vtkTessellatorFilter()
    tessellator.SetInputData(grid)
    tolerance = grid.length / 20000
    tessellator.SetChordError(tolerance)
    if "_curvature" in grid.point_data:
        # A cubic S-curve can have zero midpoint error. Interpolating the
        # magnitudes of both control offsets avoids cancellation at the midpoint.
        tessellator.SetFieldCriterion(0, tolerance)
    tessellator.SetMaximumNumberOfSubdivisions(3)
    tessellator.Update()
    volume = pv.wrap(tessellator.GetOutput())
    surface = volume.slice(normal=normal, origin=(0, 0, 0), generate_triangles=True)
    if "_curvature" in surface.point_data:
        del surface.point_data["_curvature"]
    if not surface.n_cells:
        return surface, None
    surface.points = np.asarray(surface.points, dtype=float) + origin
    if not compute_wires:
        return surface, None

    # Shared edges within a single parent are artificial. Keep each boundary
    # segment only once when two neighbouring tetrahedra share a face.
    cells = surface.regular_faces
    edges = np.sort(cells[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    owned = np.column_stack((np.repeat(surface.cell_data["parent"], 3), edges))
    unique, counts = np.unique(owned, axis=0, return_counts=True)
    segments = np.unique(unique[counts == 1, 1:], axis=0)
    lines = np.column_stack((np.full(len(segments), 2), segments))
    return surface, pv.PolyData(surface.points, lines=lines.ravel())
