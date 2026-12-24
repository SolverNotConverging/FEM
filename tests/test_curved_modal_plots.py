"""Plot individual modes, including archived modes and tracked sweeps."""

import numpy as np
import pytest
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.figure import Figure
from scipy.spatial import cKDTree

import fem
from fem.common._view_model import _Source
from fem.periodic.visualization import visualize as periodic_plot
from fem.waveguide.visualization import visualize as waveguide_plot

pytestmark = pytest.mark.gmsh


def _check_geometry(ax, native, *, fill=True):
    # The lines are native edges only. The colour fill must follow those lines
    # without exposing the additional triangles used to render curved cells.
    lines = next(c for c in reversed(ax.collections) if isinstance(c, LineCollection))
    edges = np.asarray(lines.get_segments())
    assert len(edges) == native.nfacets
    assert edges.shape[1] > 2
    t = np.linspace(0, 1, edges.shape[1])[None, :]
    expected = native.mapping().G(t).transpose(1, 2, 0)
    np.testing.assert_allclose(edges, expected, atol=1e-14)
    if fill:
        cells = next(c for c in ax.collections if isinstance(c, PolyCollection))
        assert len(cells.get_paths()) > native.nelements
        vertices = np.vstack([path.vertices for path in cells.get_paths()])
        offset = (edges[:, 0] + edges[:, -1]) / 2
        midpoint = edges[:, edges.shape[1] // 2]
        curved = np.linalg.norm(midpoint - offset, axis=1) > 1e-12
        assert curved.any()
        distance = cKDTree(vertices).query(midpoint[curved])[0]
        np.testing.assert_allclose(distance, 0, atol=1e-14)


@pytest.mark.parametrize("degree", [2, 3])
def test_waveguide_figure_uses_mapped_edges_and_material_interface(tmp_path, degree):
    solver = fem.ModeSolver2D(frequency=fem.C_0, x_range=1.0, y_range=0.6)
    solver.add_circle(center=(0.5, 0.3), radius=0.14, material=fem.Material(epsilon=2.25))
    native = solver.mesh(max_element_size=0.16, geometry_order=degree).mesh
    modes = solver.solve(num_modes=1, backend="scipy", max_refinements=0)
    restored = fem.load(modes.save(tmp_path / "modes.h5"))
    for case, material in ((modes, False), (restored, True)):
        mode = case[0]
        assert _Source(mode).mesh_data(mode) is case.mesh_data
        ax = Figure().subplots()
        waveguide_plot(mode, component="Ey", material=material, mesh=True, show=False, axes=ax)
        if material:
            interface = next(c for c in ax.collections if isinstance(c, LineCollection))
            radii = np.linalg.norm(np.asarray(interface.get_segments()) - (0.5, 0.3), axis=2)
            np.testing.assert_allclose(radii, 0.14, rtol=1e-4)
        _check_geometry(ax, native)


def test_periodic_sweep_scalar_and_vector_overlays(tmp_path):
    solver = fem.PeriodicModeSolver2D(
        frequency=fem.C_0, x_range=1.0, z_range=0.6, polarization="TM"
    )
    solver.add_circle(center=(0.5, 0.3), radius=0.16, material=fem.Material(epsilon=2.25))
    solver.mesh(max_element_size=0.16, element_order=1, geometry_order="q3")
    sweep = solver.sweep(
        frequencies=np.array([0.98, 1.0]) * fem.C_0,
        tracking=True,
        num_modes=1,
        max_refinements=0,
        backend="scipy",
    )
    restored = fem.load(sweep.save(tmp_path / "periodic.h5"))
    for mode, component in ((sweep[0][0], "Hy"), (restored[1][0], "Et")):
        ax = Figure().subplots()
        periodic_plot(mode, component=component, show_mesh=True, show=False, ax=ax)
        _check_geometry(ax, solver.mesh_data.mesh, fill=component == "Hy")
