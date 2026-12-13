"""Round feed geometry, inspection and VTK terminal picks without a desktop."""

from dataclasses import replace

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

from fem.gui.circular import circular_project, dipole_project
from fem.gui.patch import lumped_patch_project
from fem.gui.project import Feature, Port, Profile, Project, WorkPlane, validate
from fem.gui.viewport import Viewport


@pytest.fixture
def view():
    app = QApplication.instance() or QApplication([])
    widget = Viewport()
    widget.resize(800, 600)
    canvas = widget.plotter.interactor
    canvas.resize(800, 600)
    ratio = canvas.devicePixelRatioF()
    widget.plotter.render_window.SetSize(round(800 * ratio), round(600 * ratio))
    try:
        yield widget
    finally:
        widget.close()
        app.processEvents()


def _project(axis, *, sheets=False):
    if sheets:
        ends = (
            Feature("Lower", "Sheet", ("-3",), "PEC", profile="Pad"),
            Feature("Upper", "Sheet", ("4",), "Copper", profile="Pad"),
        )
    elif axis == "z":
        ends = (
            Feature("Lower", "Cylinder", ("2", "-5", "3", "-9", "-3"), "PEC"),
            Feature("Upper", "Cylinder", ("2", "-5", "3", "4", "7"), "Copper"),
        )
    else:
        ends = (
            Feature("Lower", "Extrude", ("-9", "6"), "PEC", profile="Pad"),
            Feature("Upper", "Extrude", ("4", "3"), "Copper", profile="Pad"),
        )
    feed = Port(
        "Feed", axis, kind="Lumped", shape="Circle", solid="Lower", face=axis + "+", other="Upper"
    )
    return Project(
        planes=(WorkPlane("Plane", axis, "0"),),
        profiles=(Profile("Pad", "Plane", "Circle", ("3", "2", "-5"), "PEC"),),
        features=ends,
        ports=(feed,),
    )


@pytest.mark.parametrize("axis", "xyz")
@pytest.mark.parametrize("manual", (True, False))
def test_feed_body_rims_and_two_disc_contacts(view, axis, manual):
    project = _project(axis)
    radius = 3
    if manual:
        port = Port(
            "Feed",
            axis,
            kind="Lumped",
            shape="Circle",
            aperture=("2", "-5", "1.5"),
            gap=("-3", "4"),
        )
        project = replace(project, ports=(port,))
        radius = 1.5
    view.set_model(project, validate(project))
    index = "xyz".index(axis)
    plot = view.plotter
    gap, rim = plot.actors["gap:Feed"], plot.actors["port:Feed"]
    assert not gap.pickable and not rim.pickable and 0 < gap.prop.opacity < 1
    assert gap.mapper.dataset.volume == pytest.approx(np.pi * radius**2 * 7, rel=0.001)
    rings = rim.mapper.dataset
    uv = np.delete(rings.points, index, axis=1)
    np.testing.assert_allclose(np.linalg.norm(uv - (2, -5), axis=1), radius, atol=1e-6)
    np.testing.assert_allclose(np.unique(rings.points[:, index]), (-3, 4))
    lines = rings.lines.reshape(-1, 3)[:, 1:]
    assert not np.any(np.ptp(rings.points[lines, index], axis=1))
    scale = plot.camera.parallel_scale
    view.show_port("Feed")
    assert plot.camera.parallel_scale == scale  # Already large enough to inspect.
    contacts = plot.actors["port_face"].mapper.dataset
    assert contacts.area == pytest.approx(2 * np.pi * radius**2, rel=0.001)
    assert not np.any(np.ptp(contacts.points[contacts.regular_faces, index], axis=1))
    np.testing.assert_allclose(plot.actors["port_axis"].center, np.insert([2.0, -5.0], index, 0.5))
    assert f"Radius {radius} mm" in view.port_key.text()
    assert plot.actors["solid:Lower"].prop.opacity < 0.5
    view.clear_port()
    assert "port_face" not in plot.actors and plot.actors["solid:Lower"].prop.opacity == 1


def test_tiny_dipole_feed_temporarily_frames_the_terminals(view):
    project = dipole_project()
    view.set_model(project, validate(project))
    plot = view.plotter
    # A panned, oblique camera should return exactly where it started.
    plot.camera_position = ((550, -840, 634), (50, 20, -16), (0, 0, 1))
    pose = tuple(plot.camera_position)
    direction = plot.camera.direction
    scale = plot.camera.parallel_scale

    def inspect():
        view.show_port("Feed")
        np.testing.assert_allclose(plot.camera.focal_point, (0, 0, 0), atol=1e-9)
        np.testing.assert_allclose(plot.camera.direction, direction)
        np.testing.assert_allclose(plot.camera.up, pose[2])
        assert 7 < plot.camera.parallel_scale < 20 < scale
        assert plot.actors["port_axis"].mapper.dataset.length < 2 * plot.camera.parallel_scale

    def restored():
        np.testing.assert_allclose(tuple(plot.camera_position), pose)
        assert plot.camera.parallel_scale == scale
        assert "port_axis" not in plot.actors

    inspect()
    view.clear_port()
    restored()
    inspect()
    view.set_lumped_pick(True)
    restored()
    view.set_lumped_pick(False)
    inspect()
    # Preview rebuilds the scene and reopens inspection. Apply rebuilds it once more.
    edited = replace(project, ports=(replace(project.ports[0], impedance="75"),))
    view.set_model(edited, validate(edited))
    inspect()
    view.set_model(edited, validate(edited))
    view.clear_port()
    restored()


@pytest.mark.parametrize("factory", (circular_project, lumped_patch_project))
def test_small_waveguide_and_rectangular_gap_keep_camera(view, factory):
    project = factory()
    view.set_model(project, validate(project))
    plot = view.plotter
    plot.camera.parallel_scale = 1000
    pose = tuple(plot.camera_position)
    view.show_port(project.ports[0].name)
    np.testing.assert_allclose(tuple(plot.camera_position), pose)
    assert plot.camera.parallel_scale == 1000


def _click_centre(view):
    pos = QPointF(400, 300)
    for kind in (QEvent.MouseButtonPress, QEvent.MouseButtonRelease):
        event = QMouseEvent(kind, pos, pos, Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
        view.eventFilter(view.plotter.interactor, event)


@pytest.mark.parametrize("axis", "xyz")
def test_pick_inward_facing_round_conductor_caps(view, axis):
    project = _project(axis)
    view.set_model(project, validate(project))
    picked = []
    view.face_picked.connect(lambda name, side: picked.append((name, side)))
    view.show_port("Feed")
    view.set_lumped_pick(True)
    assert view.port_key.isHidden()
    index = "xyz".index(axis)
    normal, side, up = np.roll(np.eye(3), -index, axis=0)
    # Look into the gap from each side. Neither ray passes through the opposite pin.
    for depth, sign in ((-3, 1), (4, -1)):
        focus = np.insert([2.0, -5.0], index, depth)
        view.plotter.camera_position = (focus + 50 * (side + sign * normal), focus, up)
        _click_centre(view)
    assert picked == [("Lower", axis + "+"), ("Upper", axis + "-")]


def test_round_sheets_can_be_picked_through_each_other(view):
    project = _project("z", sheets=True)
    view.set_model(project, validate(project))
    view.orient("z")
    picked = []
    view.face_picked.connect(lambda name, side: picked.append((name, side)))
    view.set_lumped_pick(True)
    _click_centre(view)
    _click_centre(view)
    assert picked == [("Upper", "z+"), ("Lower", "z+")]
    view.set_lumped_pick(False)
    assert view.plotter.actors["solid:Lower"].pickable
