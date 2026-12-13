"""Manual cylinders and linked circular lumped feeds in the Qt port editor."""

from dataclasses import replace

import pytest
from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QApplication

from fem.gui.port_editor import PortEditor
from fem.gui.project import Feature, Parameter, Port, Profile, Project, WorkPlane, validate


@pytest.fixture
def editor():
    app = QApplication.instance() or QApplication([])
    panels = []

    def open_panel(project, selected="", preview=None):
        index = 0 if project.ports else None
        panel = PortEditor(None, project, validate(project), index, "Lumped", selected, preview)
        panels.append(panel)
        panel.watch()
        panel.show()
        app.processEvents()
        return panel

    yield open_panel
    for panel in panels:
        panel.close()
        panel.deleteLater()
    app.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()


def _arms(axis="z"):
    if axis == "z":
        lower = Feature("Lower", "Cylinder", ("r", "8", "2", "-3", "-8"), "PEC", placement="Base")
        upper = Feature("Upper", "Cylinder", ("3", "8", "2", "-3", "d"), "Copper", placement="Base")
    else:
        lower = Feature("Lower", "Extrude", ("-8", "8"), "PEC", profile="Small")
        upper = Feature("Upper", "Extrude", ("d", "8"), "Copper", profile="Large")
    return Project(
        parameters=(Parameter("r", "2"), Parameter("d", "1.5")),
        planes=(WorkPlane("End", axis, "0"),),
        profiles=(
            Profile("Small", "End", "Circle", ("r", "2", "-3"), "PEC"),
            Profile("Large", "End", "Circle", ("3", "2", "-3"), "Copper"),
        ),
        features=(upper, lower),
    )


@pytest.mark.parametrize("axis", "xyz")
def test_manual_cylinder_preserves_expressions_and_preview(editor, axis):
    project = replace(_arms(axis), features=())
    previews = []
    panel = editor(project, preview=previews.append)
    assert panel.read("shape") == "Rectangle"
    assert not panel.pick.isEnabled()
    panel.shape.setCurrentText("Cylinder")
    panel.axis.setCurrentText(axis)
    assert panel.fit.isHidden() and panel.fields["0"].isHidden()
    assert all(field.isVisible() for field in (*panel.axial, *panel.circle))
    assert panel.form.labelForField(panel.axial[0]).text() == f"{axis.upper()} min (mm)"
    for a, field in zip("XYZ".replace(axis.upper(), ""), panel.circle[:2], strict=True):
        assert panel.form.labelForField(field).text() == f"{a} centre (mm)"
    for key, value in {
        "start": "-d/2",
        "stop": "d/2",
        "u": "2",
        "v": "-3",
        "radius": "r/2",
    }.items():
        panel.fields[key].setText(value)
    expected = Port(
        "Feed1",
        axis,
        kind="Lumped",
        shape="Circle",
        gap=("-d/2", "d/2"),
        aperture=("2", "-3", "r/2"),
    )
    panel.submit(True)
    assert previews == [expected]
    project = replace(project, ports=(expected,))
    resolved = validate(project)
    assert resolved.circles[expected.name] == pytest.approx((0.002, -0.003, 0.001))
    edited = editor(project)
    assert edited.make() == expected
    assert "Radius 1 mm" in edited.geometry_info.text()
    edited.shape.setCurrentText("Rectangle")
    assert len(edited.make().gap) == 6 and not edited.make().aperture
    edited.shape.setCurrentText("Cylinder")
    assert edited.make() == expected


@pytest.mark.parametrize("axis", "xyz")
def test_round_caps_offer_automatic_fit_and_editable_circle(editor, axis):
    project = _arms(axis)
    panel = editor(project, selected="Upper")
    assert panel.read("placement") == "Between faces"
    assert panel.read("shape") == "Cylinder" and panel.read("fit") == "Automatic"
    assert panel.face.count() == 1 and panel.read("face") == axis + "+"
    assert panel.fit.isVisible() and panel.fields["radius"].isHidden()
    assert not panel.shape.model().item(0).isEnabled()
    panel.pick.click()
    with pytest.raises(ValueError, match="normal"):
        panel.accept_face("Lower", ("y" if axis == "x" else "x") + "+")
    assert not panel.accept_face("Upper", axis + "-")
    with pytest.raises(ValueError, match="opposing"):
        panel.accept_face("Lower", axis + "-")
    assert panel.accept_face("Lower", axis + "+")
    feed = panel.make()
    assert feed == Port(
        "Feed1", axis, kind="Lumped", shape="Circle", solid="Lower", face=axis + "+", other="Upper"
    )
    project = replace(project, ports=(feed,))
    assert validate(project).circles[feed.name] == pytest.approx((0.002, -0.003, 0.002))
    changed = replace(project, parameters=(Parameter("r", "1.25"), Parameter("d", "2.5")))
    panel = editor(changed)
    assert panel.make() == feed
    assert "Radius 1.25 mm" in panel.geometry_info.text()
    panel.fit.setCurrentText("Custom")
    assert all(f.isVisible() for f in panel.circle)
    assert panel.read("radius") == "1.25"
    panel.fields["radius"].setText("r/2")
    custom = replace(feed, aperture=("2", "-3", "r/2"))
    assert panel.make() == custom
    panel.fit.setCurrentText("Automatic")
    assert panel.make() == feed
    panel.fit.setCurrentText("Custom")
    assert panel.make() == custom
    reopened = editor(replace(changed, ports=(custom,)))
    assert reopened.read("fit") == "Custom" and reopened.make() == custom
    reopened.placement.setCurrentText("Coordinates")
    manual = reopened.make()
    assert not manual.solid and manual.aperture == custom.aperture and manual.axis == axis
    assert tuple(map(float, manual.gap)) == pytest.approx((0, 2.5))


def test_manual_cylinder_expressions_survive_linking_and_unlinking(editor):
    manual = Port(
        "Feed", "z", kind="Lumped", shape="Circle", gap=("0", "d"), aperture=("2", "-3", "r/2")
    )
    panel = editor(replace(_arms(), ports=(manual,)))
    panel.placement.setCurrentText("Between faces")
    assert panel.make().aperture == manual.aperture
    assert panel.make().solid == "Lower" and panel.make().other == "Upper"
    panel.placement.setCurrentText("Coordinates")
    assert panel.make() == manual


def test_two_side_picking_with_round_sheet_and_flat_terminal(editor):
    p = _arms()
    base = Feature("Ground", "Block", ("2", "8", "0", "2", "-3", "0"), "PEC", placement="Center")
    end = Feature("Contact", "Sheet", ("d",), "Copper", profile="Small")
    project = replace(p, features=(base, end))
    panel = editor(project)
    panel.pick.click()
    assert not panel.accept_face("Contact", "z+")
    assert panel.accept_face("Ground", "z+")
    feed = panel.make()
    assert (feed.solid, feed.other) == ("Ground", "Contact")
    assert feed.shape == "Circle" and not feed.aperture
    assert validate(replace(project, ports=(feed,))).circles[feed.name] == pytest.approx(
        (0.002, -0.003, 0.001)
    )


def test_custom_circle_between_rectangular_ends(editor):
    base = Feature("Base", "Block", ("8", "6", "1", "5", "-3", "-1"), "PEC", placement="Center")
    top = replace(base, name="Top", values=("8", "6", "1", "5", "-3", "1"))
    project = Project(features=(base, top))
    panel = editor(project)
    panel.shape.setCurrentText("Cylinder")
    panel.pick.click()
    assert not panel.accept_face("Base", "z+")
    assert panel.accept_face("Top", "z-")
    assert panel.fit.isHidden() and panel.fields["radius"].isVisible()
    feed = panel.make()
    assert feed.shape == "Circle" and feed.aperture == ("5", "-3", "1")
    assert editor(replace(project, ports=(feed,))).make() == feed
