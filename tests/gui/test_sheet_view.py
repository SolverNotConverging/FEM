"""Two-sided antenna sheet placement, inspection and linked terminal picking."""

from dataclasses import replace

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

from fem import shapes
from fem.gui import construction, editors
from fem.gui.panels import Navigation
from fem.gui.port_editor import PortEditor
from fem.gui.project import (
    Feature,
    Material,
    Profile,
    WorkPlane,
    antenna_project,
    conductor_names,
    validate,
)
from fem.gui.viewport import Viewport, _model_surfaces, _surface


def _project(axis="z"):
    base = antenna_project()
    return replace(
        base,
        ports=(),
        materials=(*base.materials, Material("Film", kind="Impedance", resistance="0.25")),
        planes=(WorkPlane("Plane", axis, "2"), WorkPlane("Other", "y", "0")),
        profiles=(
            Profile("Pad", "Plane", "Rectangle", ("20", "10", "0", "0"), "Dielectric"),
            Profile("Disc", "Plane", "Circle", ("3", "1", "1"), "Copper"),
            Profile("Triangle", "Other", "Polygon", ("0", "0", "4", "0", "0", "3"), "PEC"),
        ),
        features=(
            Feature("Bottom", "Sheet", ("0",), "PEC", profile="Pad"),
            Feature("Substrate", "Extrude", ("0", "wall"), "Dielectric", profile="Pad"),
            Feature("Top", "Sheet", ("0",), "Film", profile="Pad", support="Substrate"),
        ),
    )


@pytest.fixture
def app():
    instance = QApplication.instance() or QApplication([])
    yield instance
    instance.sendPostedEvents(None, QEvent.DeferredDelete)
    instance.processEvents()


def _options(field):
    return [field.itemText(i) for i in range(field.count())]


def test_editor_keeps_active_conductor_and_only_compatible_supports(app):
    project = _project()
    seen = []
    panel = construction.sheet_editor(
        None, project, None, "Pad", "Film", seen.append, selected="Substrate"
    )
    try:
        assert _options(panel.fields["material"]) == list(conductor_names(project))
        assert panel.read("profile") == "Pad"
        assert _options(panel.fields["support"]) == ["Plane · Plane", "Top · Substrate"]
        panel.fields["profile"].setCurrentText("Disc")
        panel.fields["0"].setText("wall / 2")
        panel.submit(True)
        assert seen == [
            Feature("Sheet1", "Sheet", ("wall / 2",), "Film", profile="Disc", support="Substrate")
        ]
        panel.fields["profile"].setCurrentText("Triangle")
        assert panel.make().support == ""
        assert panel.read("material") == "Film"
    finally:
        panel.close()
    panel = construction.sheet_editor(None, project, 2, "Triangle", "PEC", None)
    assert panel.make() == project.features[2]
    panel.close()


def test_navigation_marks_sheets_and_excludes_them_from_solid_operations(app):
    project = _project()
    model = validate(project)
    nav = Navigation()
    try:
        nav.refresh(project, model, set(), [])
        assert list(nav.parts) == ["Bottom", "Substrate", "Top"]
        item = nav.parts["Top"]
        assert not item.icon(0).isNull()
        assert "Two-sided" in item.toolTip(0) and "On Substrate" in item.toolTip(0)
        assert "z = 4 mm" in item.toolTip(0)
        assert item.checkState(0) == Qt.Checked
        assert "Thickness wall" in nav.parts["Substrate"].toolTip(0)
        with pytest.raises(ValueError, match="available solid"):
            editors.feature_editor(None, project, model, "Unite", None, "Top", None, "PEC")
        with pytest.raises(ValueError, match="conductor"):
            construction.boundary_editor(None, project, model, None, ("Top", "z+"), None)
    finally:
        nav.close()


@pytest.mark.parametrize("axis", tuple("xyz"))
def test_profile_tessellation_and_volume_overlap(axis):
    model = validate(_project(axis))
    parts = _model_surfaces(model)
    assert parts["Substrate"] is _surface(model.shapes["Substrate"])
    assert parts["Substrate"].volume == pytest.approx(400)
    for name, position in (("Top", 4), ("Bottom", 2)):
        assert parts[name].area == pytest.approx(200)
        np.testing.assert_array_equal(parts[name].points[:, "xyz".index(axis)], position)
    for name in ("Disc", "Triangle"):
        profile = model.profiles[name]
        flat = _surface(profile)
        before = flat.points.copy()
        surface = _surface(shapes.Sheet(shape=profile, axis=axis, position=-0.0125))
        np.testing.assert_allclose(
            surface.points, np.insert(before[:, :2], "xyz".index(axis), -12.5, axis=1)
        )
        np.testing.assert_array_equal(flat.points, before)


@pytest.mark.parametrize("axis", tuple("xyz"))
def test_later_coplanar_sheets_replace_only_the_shared_patch(axis):
    project = _project(axis)
    lower = project.features[0]
    disc = Feature("Film", "Sheet", ("0",), "Copper", profile="Disc")
    project = replace(project, features=(lower, disc, *project.features[1:]))
    model = validate(project)
    parts = _model_surfaces(model)
    # The substrate ends on both sheet planes. Neither boundary gets buried.
    assert parts["Substrate"].volume == pytest.approx(400)
    assert parts["Top"].area == pytest.approx(200)
    assert parts["Film"].area == pytest.approx(np.pi * 9, rel=0.005)
    assert parts["Bottom"].area + parts["Film"].area == pytest.approx(200, rel=0.001)
    assert _surface(model.shapes["Bottom"]).area == pytest.approx(200)
    np.testing.assert_array_equal(parts["Bottom"].points[:, "xyz".index(axis)], 2)
    covered = replace(project, features=(*project.features, replace(lower, name="Cover")))
    assert set(_model_surfaces(validate(covered))) == {"Cover", "Top", "Substrate"}


def test_later_volume_buries_only_the_interior_of_an_earlier_sheet():
    project = _project()
    lower = project.features[0]
    filler = Feature(
        "Filler", "Block", ("24", "12", "2", "0", "0", "2"), "Dielectric", placement="Center"
    )
    buried = replace(project, features=(lower, filler))
    assert set(_model_surfaces(validate(buried))) == {"Filler"}
    inset = replace(project, features=(filler, lower))
    assert set(_model_surfaces(validate(inset))) == {"Filler", "Bottom"}
    half = replace(filler, values=("12", "12", "2", "6", "0", "2"))
    partial = replace(project, features=(lower, half))
    parts = _model_surfaces(validate(partial))
    assert parts["Bottom"].area == pytest.approx(100)
    np.testing.assert_allclose(parts["Bottom"].bounds, (-10, 0, -5, 5, 2, 2), atol=1e-12)
    assert parts["Filler"].volume == pytest.approx(288)


def _click_center(view):
    plot = view.plotter
    widget = plot.interactor
    widget.resize(800, 600)
    ratio = widget.devicePixelRatioF()
    plot.render_window.SetSize(round(800 * ratio), round(600 * ratio))
    pos = QPointF(400, 300)
    for kind in (QEvent.MouseButtonPress, QEvent.MouseButtonRelease):
        view.eventFilter(
            widget, QMouseEvent(kind, pos, pos, Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
        )


@pytest.mark.parametrize("axis", tuple("xyz"))
def test_pick_both_terminals_from_one_view_through_dielectric(app, axis):
    project = _project(axis)
    resolved = validate(project)
    view = Viewport()
    panel = PortEditor(None, project, resolved, None, "Lumped", "Top", None)
    try:
        view.resize(800, 600)
        view.set_model(project, resolved)
        view.orient(axis)
        normal = view.plotter.camera.direction["xyz".index(axis)]
        first, second = ("Top", "Bottom") if normal < 0 else ("Bottom", "Top")
        face = axis + ("+" if normal < 0 else "-")
        picked, faces = [], []
        view.picked.connect(picked.append)
        view.face_picked.connect(lambda name, side: faces.append((name, side)))
        _click_center(view)
        assert picked == [first]
        assert _options(panel.face) == [axis + "+"]
        panel.pick_requested.connect(view.set_lumped_pick)
        panel.pick.click()
        assert not view.plotter.actors["solid:Substrate"].pickable
        _click_center(view)
        assert faces == [(first, face)]
        assert not panel.accept_face(*faces[-1])
        _click_center(view)
        assert faces[-1] == (second, face)
        assert panel.accept_face(*faces[-1])
        assert view.plotter.actors["solid:Substrate"].pickable
        port = panel.make()
        assert (port.solid, port.other, port.face) == ("Bottom", "Top", axis + "+")
        bounds = validate(replace(project, ports=(port,))).gaps[port.name]
        i = 2 * "xyz".index(axis)
        np.testing.assert_allclose(bounds[i : i + 2], (0.002, 0.004))
        view.set_visible(first, False)
        _click_center(view)
        assert picked[-1] == "Substrate"
        view.preview_feature(first)
        assert view.plotter.actors[f"solid:{first}"].visibility
        view.set_model(project, resolved)
        assert not view.plotter.actors[f"solid:{first}"].visibility
    finally:
        panel.close()
        panel.deleteLater()
        view.close()


def test_block_dimensions_define_sheet_and_limit_mixed_terminal_normal(app):
    project = _project()
    wall = Feature("Wall", "Block", ("20", "0", "10", "0", "0", "0"), "PEC", placement="Center")
    solid = replace(wall, name="OtherWall", values=("20", "1", "10", "0", "3", "0"))
    project = replace(project, features=(wall, solid))
    resolved = validate(project)
    block = editors.feature_editor(None, project, resolved, "Block", 0, "", None, "Copper")
    assert block.make() == wall
    block.close()
    panel = PortEditor(None, project, resolved, None, "Lumped", "Wall", None)
    try:
        assert _options(panel.face) == ["y+"]
        with pytest.raises(ValueError, match="normal"):
            panel.accept_face("Wall", "x+")
        assert not panel.accept_face("Wall", "y-")
        assert panel.accept_face("OtherWall", "y-")
        assert panel.make().axis == "y"
        legacy = construction.boundary_editor(None, project, resolved, None, ("Wall", "y+"), None)
        assert _options(legacy.fields["solid"]) == ["OtherWall"]
        legacy.close()
    finally:
        panel.close()
        panel.deleteLater()
