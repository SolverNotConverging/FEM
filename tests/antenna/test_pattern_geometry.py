"""Radiation pattern overlays come from saved material cells and conductor faces."""

from types import SimpleNamespace

import numpy as np
import pytest

import fem
from fem.antenna.visualization import PATTERNS, draw_3d
from fem.common._view_patterns import _directions
from fem.common.contracts import MeshSnapshot

pv = pytest.importorskip("pyvista")


@pytest.fixture
def plotter():
    scene = pv.Plotter(off_screen=True, window_size=(350, 250))
    try:
        yield scene
    finally:
        scene.close()


def _mesh():
    # Offset the antenna and put vacuum, PML and port nodes well beyond it.
    points = np.array(
        [
            [3, 4, 5],
            [7, 4, 5],
            [3, 6, 5],
            [3, 4, 6],
            [3, 4, 7],
            [-30, 0, 0],
            [30, 0, 0],
            [0, 100, 0],
            [0, 0, -20],
        ],
        dtype=float,
    )
    cells = np.array([[0, 1, 2, 3], [0, 2, 3, 5], [1, 2, 3, 6], [2, 3, 6, 7], [0, 1, 2, 8]])
    meta = {
        "element_tags": np.array([1, 0, 2, 3, 4]),
        "physical_names": {1: "Ceramic", 2: "vacuum", 3: "PML", 4: "Bore"},
        "boundary_facets": {
            "pec": np.array([[0, 1, 2]]),
            "sibc": np.array([[1, 2, 4]]),
            "outer_pec": np.array([[5, 6, 7]]),
            "port:feed": np.array([[1, 2, 8]]),
        },
        "context": {"regions": ({}, {}, {}, {"material": {"epsilon": 1, "mu": 1}})},
    }
    return MeshSnapshot(points, cells, tuple("xyz"), {}, meta)


@pytest.mark.parametrize("component", PATTERNS)
def test_pattern_overlay_from_h5_preserves_scalars_and_relative_positions(
    plotter, tmp_path, component
):
    case = fem.AntennaResult(
        frequency=3e9,
        channels=(("P", 1),),
        incident=np.ones(1),
        modal_s_parameters={("P", 1): np.zeros(1)},
        huygens=None,
        radiated_power=1,
        _mesh_snapshot=_mesh(),
        electric_field=None,
        port_modes={},
        current_facets=None,
        surface_current=None,
        accepted_power=1,
        metadata={},
    )
    path = tmp_path / "antenna.h5"
    case.save(path)
    case = fem.load(path)
    directions = _directions(3)
    values = 2 + directions[:, 2]
    original = case.mesh_data.coordinates.copy()
    message, phase = draw_3d(
        plotter, case, component, "dBi", material=True, pattern={PATTERNS[component]: values}
    )

    assert "scaled" in message and phase is None
    actors = plotter.actors
    assert {n for n in actors if n.startswith(("boundary_", "dielectric:", "port:"))} == {
        "boundary_pec",
        "boundary_sibc",
        "dielectric:1",
    }
    pec = actors["boundary_pec"].mapper.dataset
    impedance = actors["boundary_sibc"].mapper.dataset
    ceramic = actors["dielectric:1"].mapper.dataset
    assert pec.n_cells == impedance.n_cells == ceramic.n_cells == 1
    assert ceramic.celltypes[0] == pv.CellType.TETRA
    assert actors["boundary_pec"].prop.color != actors["boundary_sibc"].prop.color

    # One transform for all three parts. The impedance face extends above the ceramic.
    scale = (pec.points[1, 0] - pec.points[0, 0]) / 4
    assert 0.5 < scale * np.linalg.norm([4, 2, 2]) / values.max() < 1
    expected = (original - [5, 5, 6]) * scale
    np.testing.assert_allclose(pec.points, expected[[0, 1, 2]])
    np.testing.assert_allclose(impedance.points, expected[[1, 2, 4]])
    np.testing.assert_allclose(ceramic.points, expected[:4])
    np.testing.assert_array_equal(case.mesh_data.coordinates, original)

    sphere = actors["pattern"].mapper.dataset
    np.testing.assert_allclose(sphere.points, directions * values[:, None])
    np.testing.assert_allclose(sphere[f"{component} (dBi)"], 10 * np.log10(values))
    assert 0 < actors["pattern"].prop.opacity < 1
    assert actors["pattern_grid"].mapper.dataset.n_lines
    assert not plotter.scalar_bar.GetUnconstrainedFontSize()


def test_pattern_without_material_leaves_shell_opaque(plotter):
    pattern = {"gain": np.ones(len(_directions(3)))}
    draw_3d(plotter, SimpleNamespace(mesh_data=_mesh()), "Gain", "dBi", pattern=pattern)
    actors = plotter.actors
    assert not {"boundary_pec", "boundary_sibc", "dielectric:1", "pattern_grid"}.intersection(
        actors
    )
    assert actors["pattern"].prop.opacity == 1


def test_old_snapshot_uses_current_facets_only_if_available(plotter):
    mesh = _mesh()
    case = SimpleNamespace(
        mesh_data=MeshSnapshot(mesh.coordinates, mesh.elements, mesh.axes, {}, {}),
        current_facets=None,
    )
    pattern = {"gain": np.ones(len(_directions(3)))}
    message, _ = draw_3d(plotter, case, "Gain", "dBi", material=True, pattern=pattern)
    assert "No antenna material" in message
    assert plotter.actors["pattern"].prop.opacity == 1
    plotter.clear()
    case.current_facets = np.array([[0, 1, 2]])
    draw_3d(plotter, case, "Gain", "dBi", material=True, pattern=pattern)
    assert plotter.actors["boundary_conductor"].mapper.dataset.n_points == 3


@pytest.mark.parametrize("power", [0.0, np.nan])
def test_no_measurable_power_does_not_create_degenerate_overlay(plotter, power):
    pattern = {"gain": np.full(len(_directions(3)), power)}
    draw_3d(
        plotter, SimpleNamespace(mesh_data=_mesh()), "Gain", "dBi", pattern=pattern, material=True
    )
    assert "pattern" not in plotter.actors
    assert "boundary_pec" not in plotter.actors
