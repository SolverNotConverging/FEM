"""The displayed mesh follows the same coordinate map as the assembled FEM cells."""

import numpy as np
import pytest
import pyvista as pv
from skfem import Basis, ElementTetP1, ElementTetP2, MeshTet
from vtkmodules.vtkCommonCore import reference

from fem.common._mesh_display import exterior_faces, tetra_grid, triangulate
from fem.common._view_scene import add_3d_overlays
from fem.common.contracts import MeshSnapshot
from fem.mesh.curved import with_geometry


@pytest.fixture(params=(2, 3))
def volume(request):
    # The five cells contain edges and shared faces in different orientations.
    grid = MeshTet()
    edges = grid.edges.T
    keys = (
        edges
        if request.param == 2
        else np.vstack((edges[:, [0, 0, 1]], edges[:, [0, 1, 1]], grid.facets.T))
    )
    geometry = dict(
        vertices=keys,
        offsets=np.random.default_rng(24).normal(scale=0.012, size=keys.shape[:1] + (3,)),
    )
    return with_geometry(grid, geometry)


@pytest.mark.parametrize("element", [ElementTetP1, ElementTetP2])
def test_vtk_cells_reproduce_coordinates_and_independent_fields(volume, element):
    ref = np.array([[0.15, 0.30, 0.25], [0.30, 0.40, 0.09]])
    basis = Basis(volume, element(), quadrature=(ref.T, np.ones(len(ref))))
    exact = basis.global_coordinates()
    u = np.random.default_rng(7).normal(size=basis.N)
    field = basis.interpolate(u)
    n = volume.nvertices
    grid, data = tetra_grid(
        volume.p.T,
        volume.t.T,
        volume.geometry,
        values=u[:n],
        edge_values=u[n:] if basis.N > n else None,
    )
    np.testing.assert_array_equal(grid.points[:n], volume.p.T)
    assert grid.n_cells == volume.nelements
    for i in range(grid.n_cells):
        cell = grid.GetCell(i)
        ids = [cell.GetPointId(j) for j in range(cell.GetNumberOfPoints())]
        for j, xi in enumerate(ref):
            xyz, weights = [0.0] * 3, [0.0] * len(ids)
            cell.EvaluateLocation(reference(0), xi, xyz, weights)
            np.testing.assert_allclose(xyz, exact[:, i, j], atol=1e-14)
            np.testing.assert_allclose(weights @ data[ids], field[i, j], atol=1e-14)


def test_curved_boundary_and_mesh_wireframe(volume):
    order = volume.geometry["vertices"].shape[1]
    skin = exterior_faces(volume.t.T)
    mesh = MeshSnapshot(
        volume.p.T,
        volume.t.T,
        tuple("xyz"),
        {"geometry_order": order},
        {"geometry": volume.geometry, "boundary_facets": {"pec": skin}},
    )
    plotter = pv.Plotter(off_screen=True)
    try:
        add_3d_overlays(plotter, mesh, mesh_overlay=True, material=True)
        edges = plotter.actors["mesh_edges"].mapper.dataset
        surface = plotter.actors["boundary_pec"].mapper.dataset
        assert edges.n_lines == volume.nedges
        assert surface.n_cells > len(skin)
        # All edge controls lie on the wire. Cubic face controls only belong to the fill.
        keys = volume.geometry["vertices"]
        controls = volume.p.T[keys].mean(axis=1) + volume.geometry["offsets"]
        for ids, point in zip(keys, controls, strict=True):
            if len(set(ids)) == 2:
                np.testing.assert_allclose(
                    edges.points[edges.find_closest_point(point)], point, atol=1.0e-14
                )
            if any(set(ids) <= set(face) for face in skin):
                np.testing.assert_allclose(
                    surface.points[surface.find_closest_point(point)], point, atol=1.0e-14
                )
    finally:
        plotter.close()


def test_cubic_section_resolves_both_bends_when_the_midpoint_is_straight():
    from fem.common._mesh_section import _curved_section

    points = np.vstack((np.zeros(3), np.eye(3)))
    cells = np.array([[0, 1, 2, 3]])
    geometry = dict(
        vertices=np.array([[0, 0, 1], [0, 1, 1]]), offsets=np.array([[0, -0.07, 0], [0, 0.07, 0]])
    )
    native = with_geometry(MeshTet(points.T, cells.T), geometry)
    ref = np.array([[0.125, 0.375], [0.0, 0.0], [0.5, 0.5]])
    expected = native.mapping().F(ref)[:, 0].T
    assert expected[0, 1] < 0 < expected[1, 1]
    section, lines = _curved_section(
        points, cells, geometry, np.array([0.0, 0.0, 0.5]), "z", values=points[:, 0]
    )
    assert "_curvature" not in section.point_data
    np.testing.assert_allclose(section.point_data["potential"], section.points[:, 0], atol=1e-7)
    endpoints = lines.points[lines.lines.reshape(-1, 3)[:, 1:]].reshape(-1, 3)
    for xyz in expected:
        assert np.min(np.linalg.norm(endpoints - xyz, axis=1)) < 1.0e-7


def test_discontinuous_trace_keeps_both_sides(volume):
    faces = volume.facets[:, [0, 1]].T
    corners = np.array([np.ones((3, 3)), -np.ones((3, 3))])
    points, triangles, owners, trace = triangulate(
        volume.p.T, faces, volume.geometry, corner_values=corners
    )
    np.testing.assert_allclose(trace[triangles], corners[owners], atol=1.0e-14)
    assert np.isfinite(points).all()
