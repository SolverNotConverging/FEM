"""Incident wave and target overlays on the 3D bistatic RCS surface."""

from types import SimpleNamespace

import numpy as np
import pytest

from fem.common._view_patterns import _directions
from fem.common.contracts import MeshSnapshot
from fem.scattering.visualization import draw_3d, incident_label, orient_rcs

pv = pytest.importorskip("pyvista")


@pytest.fixture
def plotter():
    scene = pv.Plotter(off_screen=True, window_size=(350, 250))
    try:
        yield scene
    finally:
        scene.close()


@pytest.mark.parametrize(
    ("direction", "label"),
    [((1, 0, 0), "+X"), ((0, 0, -1), "−Z"), ((-2, 1, 3), "-0.535, 0.267, 0.802")],
)
def test_arrow_points_inward_from_upstream_and_clears_opaque_surface(plotter, direction, label):
    unit = np.array(direction) / np.linalg.norm(direction)
    case = SimpleNamespace(mesh_data=None, direction=unit)
    sigma = (1 + _directions(3) @ unit) * 1e-4
    message = draw_3d(plotter, case, "RCS", "m²", material=True, incident_wave=True, sigma=sigma)
    assert "No scatterer geometry" in message
    pattern = plotter.actors["pattern"]
    assert pattern.prop.opacity == 1
    arrow = plotter.actors["rcs_incident"].mapper.dataset.points
    projections = arrow @ unit
    assert projections.max() < (pattern.mapper.dataset.points @ unit).min()
    # The narrow end of the arrowhead must be the point nearest the origin.
    tip = arrow[projections.argmax()]
    np.testing.assert_allclose(tip, projections.max() * unit, atol=1e-10)
    assert np.count_nonzero(np.isclose(projections, projections.max(), atol=1e-10)) == 1
    assert incident_label(unit) == f"Incident wave ({label})"
    orient_rcs(plotter, unit)
    assert np.dot(plotter.camera.direction, unit) == pytest.approx(0, abs=1e-8)


def test_dielectric_target_is_centred_and_zero_rcs_has_no_degenerate_surface(plotter):
    mesh = MeshSnapshot(
        np.array([[1, 1, 2], [2, 1, 2], [1, 2, 2], [1, 1, 3], [10, 20, 20]], float),
        np.array([[0, 1, 2, 3], [0, 1, 2, 4]]),
        tuple("xyz"),
        {},
        {"element_tags": np.array([1, 0]), "physical_names": {1: "Glass"}},
    )
    case = SimpleNamespace(mesh_data=mesh, direction=np.array([0.0, 1.0, 0.0]))
    sigma = np.ones(len(_directions(3)))
    draw_3d(plotter, case, "RCS", "m²", material=True, incident_wave=True, sigma=sigma)
    target = plotter.actors["dielectric:1"].mapper.dataset
    np.testing.assert_allclose(target.center, 0)
    assert target.n_cells == 1
    assert target.length == pytest.approx(0.85)
    plotter.clear()
    message = draw_3d(
        plotter, case, "RCS", "m²", material=True, incident_wave=True, sigma=0 * sigma
    )
    assert "Zero RCS" in message
    assert "pattern" not in plotter.actors and "dielectric:1" not in plotter.actors
    assert "rcs_incident" in plotter.actors
