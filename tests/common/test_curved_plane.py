"""Planar displays follow mapped edges without exposing tessellation edges."""

from types import SimpleNamespace

import numpy as np
import pytest
import pyvista as pv
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure

import fem
from fem.common import MeshSnapshot
from fem.common._modal_plane import PlanarModeView
from fem.common._view_scene import _planar_overlays, _planar_vector_overlays
from fem.waveguide import SampledFields


@pytest.fixture(params=[2, 3])
def mesh(request):
    degree = request.param
    geometry = (
        dict(vertices=[[0, 1]], offsets=[[0, -0.15]])
        if degree == 2
        else dict(vertices=[[0, 0, 1], [0, 1, 1]], offsets=[[0, -0.12], [0, -0.2]])
    )
    return MeshSnapshot(
        [[0, 0], [1, 0], [0, 1], [1, 1]],
        [[0, 1, 2], [1, 2, 3]],
        ("x", "z"),
        {"geometry_order": degree},
        {"geometry": geometry, "element_tags": [1, 2]},
    )


def check_wire(mesh, points):
    """Only the lower edge curves. Every other point belongs to a straight edge."""
    x, y = points.T
    lower = y < -1e-9
    assert lower.sum() > 1
    reference = np.vstack([x[lower], np.zeros(lower.sum())])
    expected = mesh._mapped_mesh().mapping().F(reference)[:, 0, :].T
    np.testing.assert_allclose(points[lower], expected, atol=1e-12)
    assert np.all(
        lower | np.isclose(x + y, 1) | np.isclose(x, 0) | np.isclose(x, 1) | np.isclose(y, 1)
    )


@pytest.mark.parametrize("outline", [False, True])
def test_mesh_and_material_boundaries_share_the_curved_edge(mesh, outline):
    ax = Figure().subplots()
    _planar_overlays(ax, mesh, True, True, outline_regions=outline)
    lines = [obj for obj in ax.collections if isinstance(obj, LineCollection)]
    check_wire(mesh, np.concatenate(lines[-1].get_segments()))
    if outline:
        check_wire(mesh, np.concatenate(lines[0].get_segments()))
    else:
        fill = ax.collections[0]
        assert min(path.vertices[:, 1].min() for path in fill.get_paths()) < -0.1
        assert set(fill.get_array()) == {0, 1}


def test_vector_overlays_embed_curved_edges_and_materials_in_xz(mesh):
    layers = []
    plotter = SimpleNamespace(
        add_mesh=lambda grid, **options: layers.append(grid),
        add_axes=lambda: None,
        add_legend=lambda: None,
    )
    _planar_vector_overlays(plotter, mesh, True, True)
    lower, upper, wire = layers
    np.testing.assert_array_equal(wire.points[:, 1], 0)
    check_wire(mesh, wire.points[:, [0, 2]])
    assert lower.bounds.z_min < -0.1 and upper.bounds.z_min == 0


@pytest.mark.parametrize("axes", ["xy", "xz"])
def test_modal_scalars_materials_and_animation_follow_the_original_cells(mesh, axes):
    values = np.array([1 + 3j, 2 + 4j])
    fields = SampledFields(
        mesh.cell_centers,
        {"Ex": values},
        mesh_points=mesh.nodes,
        mesh_cells=mesh.elements,
        metadata={"sample_element_indices": [0, 1]},
    )
    plotter = pv.Plotter(off_screen=True)
    try:
        view = PlanarModeView(plotter, fem.Mode(neff=1, beta=2, fields=fields), mesh, axes)
        update, message = view.show("Ex", "real", 0, True, True)
        assert not message
        vertical = "xyz".index(axes[1])
        wire = view.wire.mapper.dataset
        assert wire.GetNumberOfPolys() == 0 and wire.n_lines == 5
        check_wire(mesh, wire.points[:, [0, vertical]])
        assert view.grid.points[:, vertical].min() < -0.1
        centers = view.grid.points[view.grid.regular_faces].mean(axis=1)
        owners = (centers[:, 0] + centers[:, vertical] > 1).astype(int)
        np.testing.assert_allclose(view.scalars, values.real[owners])
        update(90)
        np.testing.assert_allclose(view.scalars, -values.imag[owners])
        colours = view.material.mapper.dataset.cell_data["Regions"]
        for owner in (0, 1):
            assert len(np.unique(colours[owners == owner], axis=0)) == 1
        assert not np.array_equal(colours[owners == 0][0], colours[owners == 1][0])
    finally:
        plotter.close()


def test_nodal_values_interpolate_at_display_points(mesh):
    fields = SampledFields(
        mesh.nodes, {"Ex": mesh.nodes[:, 0]}, mesh_points=mesh.nodes, mesh_cells=mesh.elements
    )
    plotter = pv.Plotter(off_screen=True)
    try:
        view = PlanarModeView(plotter, fem.Mode(neff=1, beta=2, fields=fields), mesh, "xy")
        view.show("Ex", "real", None, False, False)
        assert view.grid.n_points > len(mesh.nodes)
        np.testing.assert_allclose(view.scalars, view.grid.points[:, 0], atol=1e-12)
    finally:
        plotter.close()
