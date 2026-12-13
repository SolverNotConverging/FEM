"""Manual numerical microstrip sections in the port editor and 3D model."""

from dataclasses import replace

import numpy as np
import pytest
from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QApplication

from fem.gui.circular import circular_project
from fem.gui.patch import patch_project
from fem.gui.port_editor import PortEditor
from fem.gui.project import validate
from fem.gui.viewport import Viewport


@pytest.fixture
def app():
    app = QApplication.instance() or QApplication([])
    yield app
    app.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()


def test_microstrip_retains_manual_parameters_and_mode_preview(app):
    project = patch_project()
    previews, modes = [], []
    panel = PortEditor(None, project, validate(project), 0, "Waveguide", "", previews.append)
    try:
        panel.show()
        assert panel.read("type") == "Microstrip"
        assert panel.read("placement") == "Coordinates" and panel.read("shape") == "Rectangle"
        assert panel.pick.isHidden() and panel.shape.isHidden() and panel.solid.isHidden()
        assert panel.axis.isVisible() and panel.position.isVisible()
        assert all(panel.fields[str(i)].isVisible() for i in range(4))
        assert panel.make() == project.ports[0]
        assert "ground" in panel.strip_hint.text()
        with pytest.raises(ValueError, match="coordinate"):
            panel.accept_face("Laminate", "x-")
        panel.fields["3"].setText("port_h + hs")
        panel.submit(True)
        expected = (*project.ports[0].aperture[:3], "port_h + hs")
        assert previews == [replace(project.ports[0], aperture=expected)]
        panel.modes_requested.connect(lambda: modes.append(panel.make()))
        panel.calculate.click()
        assert modes == previews
        panel.port_type.setCurrentText("Waveguide")
        assert panel.pick.isVisible() and panel.shape.isVisible()
        assert panel.make() == replace(previews[0], microstrip=False)
        panel.port_type.setCurrentText("Microstrip")
        assert panel.make() == previews[0]
    finally:
        panel.close()
        panel.deleteLater()


def test_choosing_microstrip_stops_face_picking_and_restores_previous_link(app):
    project = circular_project()
    panel = PortEditor(None, project, validate(project), 0, "Waveguide", "", None)
    picks = []
    panel.pick_requested.connect(picks.append)
    try:
        panel.pick.click()
        assert picks == [True]
        panel.port_type.setCurrentText("Microstrip")
        assert picks == [True, False]
        port = panel.make()
        assert port.microstrip and port.kind == "Waveguide"
        assert port.shape == "Rectangle" and len(port.aperture) == 4
        assert not (port.solid or port.face or port.other)
        assert panel.link_hint.isHidden()
        panel.port_type.setCurrentText("Waveguide")
        assert panel.make() == project.ports[0]
    finally:
        panel.close()
        panel.deleteLater()


def test_microstrip_is_a_nonpickable_plane_and_hides_in_mesh_views(app):
    project = patch_project()
    model = validate(project)
    view = Viewport()
    try:
        view.resize(800, 600)
        view.set_model(project, model)
        plot = view.plotter
        assert set(view._parts) == {"Ground", "Laminate", "Patch", "Feed line"}
        name = project.ports[0].name
        grid = plot.actors[f"port_grid:{name}"]
        outline = plot.actors[f"port:{name}"]
        assert not grid.pickable and not outline.pickable
        assert (
            grid.mapper.dataset.n_lines > 0
            and grid.mapper.dataset.n_cells == grid.mapper.dataset.n_lines
        )
        position, aperture, _ = model.ports[name]
        bounds = np.asarray((position, position, *aperture)) * 1000
        np.testing.assert_allclose(grid.bounds, bounds)
        np.testing.assert_allclose(outline.bounds, bounds)
        view.show_port(name)
        assert "Microstrip" in view.port_key.text() and "Numerical" in view.port_key.text()
        assert "45 × 20 mm" in view.port_key.text()
        plane = plot.actors["port_face"]
        assert not plane.pickable and 0 < plane.prop.opacity < 0.5
        assert plot.actors["solid:Feed line"].prop.opacity == 1
        np.testing.assert_allclose(plane.bounds, bounds)
        view.set_mesh(np.vstack((np.zeros(3), np.eye(3))) * 1e-3, np.array([[0, 1, 2, 3]]))
        view.show_mesh()
        assert not grid.visibility and not outline.visibility
        assert "port_face" not in plot.actors
        view.show_model()
        assert grid.visibility and outline.visibility
        view.set_model(circular_project(), validate(circular_project()))
        assert not any(k.startswith("port_grid:") for k in plot.actors)
    finally:
        view.close()
