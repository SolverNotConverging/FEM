"""Model Builder tree interaction without VTK or an active solve."""

from types import SimpleNamespace

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from fem.gui.panels import Navigation
from fem.gui.patch import patch_project
from fem.gui.project import Project, antenna_project, material_names, validate
from tests.gui.models import insert_project


@pytest.fixture
def nav():
    app = QApplication.instance() or QApplication([])
    panel = Navigation()
    project = insert_project()
    panel.refresh(project, validate(project), set(), [])
    panel.resize(260, 650)
    panel.show()
    app.processEvents()
    try:
        yield panel
    finally:
        panel.close()


def test_material_selection_and_programmatic_sync(nav):
    changes = []
    nav.material_selected.connect(changes.append)
    assert set(nav.materials) == set(material_names(insert_project()))
    assert nav.materials["Ceramic"].parent().isExpanded()
    nav.set_active_material("Ceramic")
    assert nav.materials["Ceramic"].font(0).bold()
    assert not changes
    pec = nav.materials["PEC"]
    for _ in range(2):
        point = nav.tree.visualItemRect(pec).center()
        QTest.mouseClick(nav.tree.viewport(), Qt.LeftButton, pos=point)
        assert nav.active_material == "PEC"
        assert not nav.materials["Ceramic"].font(0).bold()
        assert "Active" in pec.text(0)
        assert nav.current() == ("", None)
        nav.set_active_material("Air")
        assert nav.tree.currentItem() is pec
    assert changes == ["PEC", "PEC"]
    nav.tree.setCurrentItem(nav.materials["Ceramic"])
    assert nav.current() == ("materials", 0)
    assert changes[-1] == "Ceramic"
    project = antenna_project()
    nav.refresh(project, validate(project), set(), [])
    assert not nav.active_material
    assert "Copper" in nav.materials and "PMC" not in nav.materials


def test_materials_precede_the_geometry_sequence(nav):
    component = nav.tree.topLevelItem(1)
    materials, geometry = component.child(0), component.child(1)
    assert materials.text(0) == "Materials"
    assert geometry.text(0) == "Geometry 1"
    assert tuple(nav.parts) == tuple(f.name for f in insert_project().features)
    assert nav.parts["Block"].parent() is nav.parts["Insert"].parent() is geometry
    assert "(Ceramic)" in nav.parts["Insert"].text(0)
    nav.search.setText("ceramic")
    assert nav.parts["Bore"].isHidden()
    assert not nav.parts["Block"].isHidden()
    nav.pick("Bore")
    assert not nav.parts["Bore"].isHidden()
    assert nav.current() == ("features", 1)
    changes = []
    nav.visibility.connect(lambda name, state: changes.append((name, state)))
    nav.parts["Insert"].setCheckState(0, Qt.CheckState.Unchecked)
    assert changes == [("Insert", False)]


def test_edit_targets_for_parameters_ports_study_and_results(nav, tmp_path):
    project = antenna_project()
    archive = tmp_path / "port-modes.h5"
    nav.refresh(project, validate(project), set(), [archive])
    edits = []
    nav.edited.connect(lambda group, index: edits.append((group, index)))
    for label in (
        "width =",
        "Geometry 1",
        "Electromagnetic",
        "input ",
        "Study 1",
        "Frequency Domain",
        archive.name,
    ):
        (item,) = nav.tree.findItems(label, Qt.MatchStartsWith | Qt.MatchRecursive)
        nav.tree.itemDoubleClicked.emit(item, 0)
    assert edits == [
        ("parameters", 0),
        ("geometry", None),
        ("solver", None),
        ("ports", 0),
        ("study", None),
        ("study", None),
        ("results", archive),
    ]


def test_work_planes_profiles_and_physics_nodes(nav):
    project = patch_project()
    nav.refresh(project, validate(project), set(), [])

    def find(prefix):
        (node,) = nav.tree.findItems(prefix, Qt.MatchStartsWith | Qt.MatchRecursive)
        return node

    plane = find("Board plane")
    assert plane.group == "planes" and plane.index == 0 and "XY" in plane.text(0)
    assert plane.parent().group == "geometry" and plane.isExpanded()
    for workplane in project.planes:
        plane = find(workplane.name)
        children = [p for p in project.profiles if p.plane == workplane.name]
        assert plane.childCount() == len(children)
        for i, profile in enumerate(children):
            child = plane.child(i)
            assert (child.group, child.index) == ("profiles", project.profiles.index(profile))
            assert profile.name in child.text(0) and profile.material in child.text(0)
    assert set(nav.parts) == {f.name for f in project.features}
    assert "Laminate" in nav.parts["Patch"].toolTip(0)
    assert "Ω" in nav.materials["Patch metal"].toolTip(0)
    assert not project.boundaries
    for feature in ("Patch", "Feed line"):
        assert nav.parts[feature].parent().group == "geometry"
        assert "Patch metal" in nav.parts[feature].text(0)
        assert "Surface impedance" in nav.parts[feature].toolTip(0)
    feed = find("Feed ·")
    assert (feed.group, feed.index) == ("ports", 0)
    assert "Microstrip (X)" in feed.text(0)
    assert "Numerical cross-section · 45 × 20 mm" in feed.toolTip(0)
    assert "x=port_x" in feed.toolTip(0) and "-29 mm" in feed.toolTip(0)
    assert find("Sweep").group == "study"
    assert "GHz" in find("Sweep").text(0)
    assert "mm" not in nav.mesh_root.text(0)
    mesh = SimpleNamespace(elements=[0, 1, 2])
    nav.sync_meshes([(project.settings.size, 1, 2, mesh), ("5", 2, 3, mesh)], None, project.settings)
    assert "Physics" in nav.mesh_root.child(0).text(0)
    assert "mm" not in nav.mesh_root.child(0).text(0)
    assert "5 mm" in nav.mesh_root.child(1).text(0)


def test_new_antenna_includes_radiation_setup_and_frequency_study(nav):
    project = Project()
    nav.refresh(project, validate(project), set(), [])
    assert not nav.parts and not nav.active_material
    assert set(nav.materials) == set(material_names(project))
    assert {"PEC", "Air", "Vacuum", "Copper"} <= set(nav.materials)
    assert "PMC" not in nav.materials
    component = nav.tree.topLevelItem(1)
    assert component.child(1).childCount() == 0
    physics = component.child(2)
    assert [physics.child(i).text(0) for i in range(physics.childCount())] == [
        "PML · Automatic",
        "Far field · Automatic",
        "Ports",
    ]
    assert "Physics · Coarse" in nav.mesh_root.text(0)
    assert nav.tree.topLevelItem(2).child(0).text(0) == "Frequency Domain · 8 GHz"
