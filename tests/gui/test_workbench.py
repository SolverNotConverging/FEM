"""Application-level workflows using Qt's offscreen platform."""

from dataclasses import replace
from pathlib import Path
import time

import numpy as np
import pytest
from PySide6.QtCore import QEventLoop, QTimer, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMenu, QMessageBox, QLineEdit, QPushButton, QToolBar

import fem
from fem.__main__ import main
from fem.gui.project import (
    Feature,
    Port,
    antenna_project,
    Project,
    load_project,
    python_source,
)
from fem.gui.window import Workbench
from tests.gui.models import insert_project


@pytest.fixture
def window(monkeypatch):
    app = QApplication.instance() or QApplication([])
    workbench = Workbench()
    errors = []
    monkeypatch.setattr(workbench, "_error", errors.append)
    workbench.errors = errors
    workbench.show()
    app.processEvents()
    try:
        yield workbench
    finally:
        workbench.runner.close()
        if workbench.editor:
            workbench._cancel_editor()
        workbench.saved = workbench.project
        workbench.close()
        app.processEvents()
    assert not errors


def test_gui_command(monkeypatch):
    calls = []
    monkeypatch.setattr("fem.gui.launch", lambda path: calls.append(path) or 0)
    assert main(["gui"]) == 0
    assert main(["gui", "design.fem.json"]) == 0
    assert main(["gui", "run.h5"]) == 0
    assert calls == [None, Path("design.fem.json"), Path("run.h5")]
    monkeypatch.setattr("fem.gui.launch", lambda *, example: calls.append(example) or 0)
    assert main(["gui", "--example", "dipole"]) == 0
    assert calls[-1] == "dipole"
    with pytest.raises(SystemExit):
        main(["gui", "--example", "dipole", "other.fem.json"])


def _ribbon(window, name):
    bar = window.ribbon
    bar.setCurrentIndex(next(i for i in range(bar.count()) if bar.tabText(i) == name))
    toolbar = window.findChild(QToolBar)
    return {action.objectName() for action in toolbar.actions() if action.objectName()}


def test_material_tools_target_only_the_active_material(window):
    window.new("lumped_patch")
    window.nav.pick("Ground")
    assert _ribbon(window, "Materials") == {
        "materials",
        "material",
        "edit_material",
        "delete_material",
    }
    assert window.settings.scroll.widget() is window.settings.material_page
    actions = window.actions_by_key
    window.choose_material("PEC")
    assert not actions["edit_material"].isEnabled()
    assert not actions["delete_material"].isEnabled()
    window.choose_material("Substrate")
    assert actions["edit_material"].isEnabled()
    assert not actions["delete_material"].isEnabled()
    assert "Laminate" in window.settings.usage.text()
    original = window.project
    actions["material"].trigger()
    _submit(window, {"name": "Spare"})
    assert window.settings.active_choice.currentText() == "Spare"
    assert actions["delete_material"].isEnabled()
    actions["edit_material"].trigger()
    _submit(window, {"name": "Renamed"})
    actions["delete_material"].trigger()
    assert window.project == original
    assert not {"material", "study", "settings"} & _ribbon(window, "Physics")
    assert not {"study", "solve", "material"} & _ribbon(window, "Mesh")
    assert not {"python", "settings", "solve"} & _ribbon(window, "Results")
    assert not actions["polar"].isEnabled()


def _wait_pattern(viewer):
    timeout = time.monotonic() + 8
    while viewer._pattern_poll.isActive() and time.monotonic() < timeout:
        QTest.qWait(20)
    assert not viewer._pattern_poll.isActive()
    assert viewer._angular_data is not None, viewer._status.currentMessage()


@pytest.fixture
def radiation_path(tmp_path):
    from fem.antenna.farfield import HuygensSurface
    from fem.common.contracts import MeshSnapshot

    mesh = MeshSnapshot(
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        np.array([[0, 1, 2, 3]]),
        tuple("xyz"),
        {},
        {"boundary_facets": {"pec": np.array([[0, 1, 2]])}},
    )
    case = fem.AntennaResult(
        frequency=1e9,
        channels=(("Feed", 1),),
        incident=np.ones(1, complex),
        modal_s_parameters={("Feed", 1): np.zeros(1, complex)},
        huygens=HuygensSurface(
            1.0, np.zeros((1, 3)), np.array([[1.0, 0.0, 0.0]], complex), np.zeros((1, 3), complex)
        ),
        radiated_power=1,
        _mesh_snapshot=mesh,
        electric_field=None,
        port_modes={},
        current_facets=None,
        surface_current=None,
        accepted_power=1,
        metadata={},
    )
    path = tmp_path / "radiator.h5"
    losses = {
        "bulk_loss_w": 0.015,
        "surface_loss_w": 0.02,
        "region_surface_losses_w": {1: 0.02},
        "face_impedance_losses_w": {1: {"z+": 0.015, "z-": 0.005}},
    }
    fem.AntennaSweep((case, replace(case, frequency=2e9, radiated_power=2, metadata=losses))).save(
        path
    )
    return path


def test_standalone_antenna_viewer_and_archive_shortcuts(radiation_path):
    from fem.common.viewer import show

    for result in (fem.load(radiation_path)[0], radiation_path):
        viewer = show(result, block=False)
        try:
            actions = viewer._antenna_actions
            assert ("sweep" in actions) == viewer._source.sweep
            assert not viewer._structure.isVisible()
            previous_plot = viewer._canvas.parentWidget()
            actions["farfield"].trigger()
            assert previous_plot.isHidden()
            _wait_pattern(viewer)
            assert actions["farfield"].isChecked() and viewer._structure.isVisible()
            assert "boundary_pec" in viewer._plotter.actors
            viewer._structure.click()
            assert "boundary_pec" not in viewer._plotter.actors
            assert viewer._material.isChecked()
            actions["polar"].trigger()
            viewer._cut_plane.setCurrentText("YZ")
            _wait_pattern(viewer)
            assert viewer._polar_cut == ("YZ", 0)
            assert viewer._canvas.figure.axes[0].name == "polar"
            assert viewer._cut_plane.isVisible() and not viewer._structure.isVisible()
            viewer._cut_plane.setCurrentText("Custom")
            viewer._azimuth.setValue(35)
            _wait_pattern(viewer)
            assert viewer._polar_cut == ("Custom", 35)
            actions["network"].trigger()
            assert viewer._component.currentText() == "S-parameters"
            assert not viewer._cut_plane.isVisible()
        finally:
            viewer._dispose()


def test_saved_antenna_pattern_views_and_sweep(window, radiation_path):
    path = radiation_path
    window.open_path(path)
    assert not window.errors
    viewer = window.viewer
    assert window.settings.scroll.widget() is window.settings.results_page
    assert window.settings.archive.text() == path.name
    assert "Conductor loss" not in window.settings.case_summary.text()
    actions = window.actions_by_key
    actions["farfield"].trigger()
    _wait_pattern(viewer)
    sphere = viewer._angular_data
    assert viewer._structure.isVisible() and viewer._structure.isChecked()
    assert "boundary_pec" in viewer._plotter.actors
    viewer._structure.click()
    assert "boundary_pec" not in viewer._plotter.actors
    assert viewer._angular_data is sphere
    actions["polar"].trigger()
    viewer._cut_plane.setCurrentText("XZ")
    _wait_pattern(viewer)
    assert not viewer._structure.isVisible()
    assert viewer._canvas.figure.axes[0].name == "polar"
    xz = viewer._angular_data
    assert xz["directivity"].shape == (361,)
    assert xz["directivity"][90] == pytest.approx(0)
    viewer._quantity.setCurrentText("linear")
    viewer._component.setCurrentText("Gain")
    assert viewer._angular_data is xz
    viewer._cut_plane.setCurrentText("Custom")
    viewer._azimuth.setValue(90)
    _wait_pattern(viewer)
    assert viewer._azimuth.isVisible()
    yz = viewer._angular_data["directivity"]
    np.testing.assert_allclose(yz, yz[0])
    viewer._case.setCurrentIndex(1)
    _wait_pattern(viewer)
    np.testing.assert_allclose(viewer._angular_data["directivity"], yz / 2)
    assert "2 GHz" in window.settings.case_summary.text()
    assert "Bulk material loss   ·   0.015 W" in window.settings.case_summary.text()
    assert "Conductor loss" in window.settings.case_summary.text()
    assert "z+  0.015 W" in window.settings.case_summary.text()
    assert "z-  0.005 W" in window.settings.case_summary.text()
    actions["farfield"].trigger()
    _wait_pattern(viewer)
    assert viewer._component.currentText() == "Gain"
    assert not viewer._structure.isChecked()
    viewer._structure.click()
    assert "boundary_pec" in viewer._plotter.actors
    actions["network"].trigger()
    assert viewer._component.currentText() == "S-parameters"
    assert viewer._pattern_view.isHidden()


def test_edit_parameter_save_and_export(window, tmp_path, monkeypatch):
    window._install(insert_project(), "Dielectric insert")
    project = tmp_path / "model.fem.json"
    script = tmp_path / "model.py"
    monkeypatch.setattr(
        window, "_destination", lambda title, suffix, types: script if suffix == ".py" else project
    )
    window.parameters.item(3, 1).setText("width / 6")
    window.parameters.item(0, 0).setText("span")
    assert window.resolved.parameters["radius"] == 8
    assert window.project.features[0].values[0] == "span"
    assert window.project.parameters[3].expression == "span / 6"
    window.actions_by_key["save"].trigger()
    window.actions_by_key["python"].trigger()
    assert window.saved == load_project(project) == window.project
    assert (
        script.read_text(encoding="utf-8")
        == python_source(window.project)
        == window.code.toPlainText()
    )
    window.undo()
    assert window.project != window.saved
    window.redo()
    assert window.project == window.saved
    window.parameters.item(3, 1).setText("bad_name")
    assert "bad_name" in window.errors.pop()
    assert window.parameters.item(3, 1).text() == "span / 6"
    window.parameters.item(3, 1).setText("5")
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Save)
    window.open_path(project)
    assert window.project == load_project(project)
    assert window.resolved.parameters["radius"] == 5


def test_shortcut_commits_active_cell(window, monkeypatch, tmp_path):
    window._install(insert_project(), "Dielectric insert")
    path = tmp_path / "test.fem.json"
    monkeypatch.setattr(window, "_destination", lambda *args: path)
    table = window.parameters
    table.setFocus()
    table.setCurrentCell(3, 1)
    table.editItem(table.item(3, 1))
    field = table.findChild(QLineEdit)
    field.setText("8.5")
    window.actions_by_key["save"].trigger()
    assert load_project(path).parameters[3].expression == "8.5"


def _submit(window, fields):
    panel = window.editor
    for key, value in fields.items():
        control = panel.fields[key]
        if isinstance(control, QLineEdit):
            control.setText(value)
        else:
            control.setCurrentText(value)
    if panel.preview:
        panel.submit(True)
    panel.apply.click()
    assert not panel.error.text()
    assert window.editor is None


def test_ports_node_opens_both_editors_and_existing_feeds(window):
    window.new()
    tree = window.nav.tree
    (ports,) = tree.findItems("Ports", Qt.MatchExactly | Qt.MatchRecursive)
    tree.setCurrentItem(ports)
    tree.itemClicked.emit(ports, 0)
    pane = window.settings
    assert pane.scroll.widget() is pane.ports and window.editor is None
    assert not pane.port_choice.isEnabled()
    buttons = {b.text(): b for b in pane.ports.findChildren(QPushButton)}
    for kind in ("lumped", "waveguide"):
        buttons[f"Add {kind} port"].click()
        assert window.editor.lumped == (kind == "lumped")
        window._cancel_editor()
        assert pane.scroll.widget() is pane.ports
    window.new("lumped_patch")
    window.edit("ports")
    assert pane.port_choice.count() == 1 and pane.port_choice.isEnabled()
    pane.port_choice.activated.emit(0)
    assert window.editor.lumped and window.editor.read("name") == "Feed"
    _submit(window, {"name": "Updated feed"})
    assert pane.scroll.widget() is pane.ports
    assert pane.port_choice.itemText(0).startswith("Updated feed")


def test_geometry_sheet_and_zero_thickness_block_workflow(window):
    window.new()
    actions = window.actions_by_key
    actions["material"].trigger()
    _submit(window, {"kind": "Impedance", "name": "Film", "resistance": "1.5"})
    assert "sheet" in _ribbon(window, "Geometry")
    assert not actions["sheet"].isEnabled()
    actions["block"].trigger()
    _submit(window, {"name": "Bottom", "2": "0", "5": "0"})
    assert isinstance(window.resolved.shapes["Bottom"], fem.shapes.Sheet)
    actions["plane"].trigger()
    _submit(window, {"name": "Top plane", "offset": "2"})
    actions["rectangle"].trigger()
    _submit(window, {"name": "Outline", "0": "10", "1": "10"})
    actions["sheet"].trigger()
    assert window.editor.read("material") == "Film"
    _submit(window, {"name": "Top"})
    assert window.resolved.shapes["Top"].position == 0.002
    assert "shapes.Sheet" in window.code.toPlainText()
    assert not actions["rotate"].isEnabled()
    actions["faces"].trigger()
    window.viewport.face_picked.emit("Top", "z-")
    assert window.editor.read("material") == "Film"
    _submit(window, {"material": "Copper"})
    assert window.project.features[-1].material == "Copper"
    assert not window.project.boundaries
    assert "boundary" not in _ribbon(window, "Physics")
    window.edit("ports")
    actions["lumped"].trigger()
    window.editor.pick.click()
    assert window.viewport._lumped_pick
    window.viewport.face_picked.emit("Bottom", "z+")
    window.viewport.face_picked.emit("Top", "z-")
    _submit(window, {"name": "Feed"})
    assert window.resolved.gaps["Feed"][-2:] == pytest.approx((0, 0.002))
    assert not window.viewport._lumped_pick


def test_editor_history_and_navigation(window):
    assert not window.project.features
    assert not window.actions_by_key["block"].isEnabled()
    for key, fields in (
        ("material", {"name": "Quartz"}),
        ("block", {"name": "Base"}),
        ("cylinder", {"name": "Hole"}),
        ("subtract", {"input0": "Base", "name": "Drilled"}),
        ("rotate", {"0": "15"}),
        ("translate", {"0": "3"}),
    ):
        window.actions_by_key[key].trigger()
        _submit(window, fields)
        assert window.active_material == "Quartz"
    assert window.resolved.roots == ("Translate1",)
    assert window.history.rowCount() == 5
    before = window.project
    window.actions_by_key["sphere"].trigger()
    window.editor.fields["name"].setText("Cancelled")
    window.editor.submit(True)
    assert "solid:Cancelled" in window.viewport.plotter.actors
    window.actions_by_key["cancel"].trigger()
    assert window.project == before
    assert "solid:Cancelled" not in window.viewport.plotter.actors
    window.nav.search.setText("Base")
    assert window.nav.parts["Hole"].isHidden()
    window.nav.pick("Hole")
    assert window.nav.current() == ("features", 1)
    assert not window.nav.parts["Hole"].isHidden()
    window.edit("features", 1)
    _submit(window, {"name": "Bore"})
    assert window.project.features[2].inputs == ("Base", "Bore")
    window.nav.pick("Bore")
    window.actions_by_key["delete"].trigger()
    assert "Bore" in window.errors.pop()
    window.nav.pick("Translate1")
    window.nav.parts["Translate1"].setCheckState(0, Qt.CheckState.Unchecked)
    assert not window.viewport.plotter.actors["solid:Translate1"].visibility
    window.delete_selected()
    assert window.resolved.roots == ("Rotate1",)
    window.undo()
    assert window.resolved.roots == ("Translate1",)


def test_antenna_startup_and_edit_port(window):
    assert window.project == Project()
    assert "demo" not in window.actions_by_key
    assert window.actions_by_key["port"].isEnabled()
    assert window.actions_by_key["new"].text() == "New antenna"
    assert "AntennaSolver3D" in window.code.toPlainText()
    window.new("guide")
    assert window.project == antenna_project()
    assert window.actions_by_key["port"].isEnabled()
    window.edit("solver")
    assert not {"family", "boundary"} & window.editor.fields.keys()
    _submit(window, {"frequency": "9"})
    window.edit("ports", 0)
    _submit(window, {"axis": "y", "amplitude": "0.25"})
    assert window.project.settings.frequency == "9"
    assert window.project.ports[0].axis == "y"
    assert window.resolved.ports["input"][2] == 0.25


def test_antenna_follows_placement_and_pml_edits(window, tmp_path):
    window.actions_by_key["new"].trigger()
    assert window.project.settings.auto_domain
    assert window.settings.boundary.text() == "PML"
    window.choose_material("PEC")
    window.actions_by_key["block"].trigger()
    _submit(window, {"name": "Plate", "0": "40", "1": "20", "2": "1", "3": "200"})
    model = window.resolved
    wavelength = fem.C_0 / 8e9
    assert model.pml_distance == pytest.approx(wavelength / 4)
    assert model.pml_thickness == pytest.approx(wavelength / 3)
    assert model.domain[0] == pytest.approx(0.18 - wavelength * 7 / 12)
    assert model.physical_domain[1] == pytest.approx(0.22 + wavelength / 4)
    assert 0.22 < model.monitor[1] < model.physical_domain[1] < model.domain[1]
    window.edit("features", 0)
    _submit(window, {"3": "-120"})
    assert window.resolved.domain[0] == pytest.approx(model.domain[0] - 0.32)
    window.undo()
    assert window.resolved.domain == model.domain

    window.settings.boundary.click()
    assert window.editor.read("mode") == "Automatic"
    assert window.viewport.domain_key.isVisible()
    _submit(window, {"mode": "Thickness", "pml_thickness": "6"})
    assert window.resolved.physical_domain == model.physical_domain
    assert window.resolved.monitor == model.monitor
    assert window.resolved.domain[0] == pytest.approx(model.physical_domain[0] - 0.006)
    window.edit("domain")
    _submit(window, {"mode": "Distance", "pml_distance": "10"})
    assert window.resolved.pml_thickness == model.pml_thickness
    assert window.resolved.physical_domain[1] == pytest.approx(0.23)
    window.edit("domain")
    window.editor.fields["pml_distance"].setText("0")
    window.editor.submit(False)
    assert "positive" in window.editor.error.text()
    window._cancel_editor()
    assert not window.viewport.domain_key.isVisible()

    window.edit("parameters")
    _submit(window, {"name": "pad", "expression": "5"})
    window.edit("domain")
    _submit(
        window, {"mode": "Thickness and distance", "pml_distance": "2*pad", "pml_thickness": "pad"}
    )
    window.parameters.item(0, 0).setText("clearance")
    assert window.project.settings.pml_distance == "2*clearance"
    assert window.project.settings.pml_thickness == "clearance"
    assert window.resolved.domain[1] == pytest.approx(0.235)
    window.path = tmp_path / "pml.fem.json"
    window.save()
    window.open_path(window.path)
    window.edit("domain")
    assert window.editor.read("mode") == "Thickness and distance"
    _submit(window, {"mode": "Automatic"})
    assert window.resolved.domain == model.domain
    assert window.project.settings.pml_thickness == window.project.settings.pml_distance == ""


def test_legacy_fixed_pml_can_switch_to_automatic(window):
    project = antenna_project()
    fixed = replace(project, settings=replace(project.settings, auto_domain=False))
    window._install(fixed, "Existing antenna")
    window.edit("domain")
    assert window.editor.read("mode") == "Fixed bounds"
    assert window.editor.make() == fixed
    _submit(window, {"mode": "Automatic"})
    assert window.project == project
    window.undo()
    assert window.project == fixed
    assert window.resolved.domain[0] == pytest.approx(-0.036)


def test_parameterised_block_preview_and_placement(window):
    for name, value in (("A", "50"), ("B", "25"), ("th", "0.1"), ("hs", "1.5")):
        window.actions_by_key["parameter"].trigger()
        _submit(window, {"name": name, "expression": value})
    window.nav.tree.setCurrentItem(window.nav.materials["PEC"])
    window.actions_by_key["block"].trigger()
    assert window.editor.read("material") == "PEC"
    assert window.editor.read("placement") == "Center"
    window.editor.fields["0"].setText("-2")
    window.editor.apply.click()
    assert "positive" in window.editor.error.text()
    assert not window.project.features and not window.actions_by_key["solve"].isEnabled()
    _submit(window, {"0": "A", "1": "B", "2": "th+hs", "5": "(th+hs)/2"})
    bounds = window.resolved.shapes["Block1"].bounds
    assert bounds == pytest.approx((-0.025, 0.025, -0.0125, 0.0125, 0, 0.0016))
    window.nav.tree.itemClicked.emit(window.nav.parts["Block1"], 0)
    assert window.editor.read("2") == "th+hs"
    _submit(window, {"placement": "Corner", "5": "0"})
    assert window.resolved.shapes["Block1"].bounds[:2] == pytest.approx((0, 0.05))
    window.parameters.item(3, 1).setText("2.5")
    assert window.resolved.shapes["Block1"].bounds[-1] == pytest.approx(0.0026)
    window.nav.tree.setCurrentItem(window.nav.materials["Air"])
    window.actions_by_key["cylinder"].trigger()
    _submit(window, {"0": "1", "1": "th+hs"})
    assert [f.material for f in window.project.features] == ["PEC", "Air"]


def test_linked_layers_edit_rename_and_undo(window):
    window.choose_material("PEC")
    assert not window.actions_by_key["rectangle"].isEnabled()
    window.actions_by_key["plane"].trigger()
    assert "workplane" in window.viewport.plotter.actors
    _submit(window, {"name": "Stack", "offset": "-1"})
    window.actions_by_key["rectangle"].trigger()
    assert "profile" in window.viewport.plotter.actors
    _submit(window, {"name": "Footprint", "0": "40", "1": "30"})
    window.actions_by_key["extrude"].trigger()
    _submit(window, {"name": "Ground", "1": "1"})
    window.actions_by_key["material"].trigger()
    _submit(window, {"name": "Board", "epsilon": "3.5"})
    window.actions_by_key["layer"].trigger()
    assert window.editor.read("material") == "Board"
    _submit(window, {"name": "Laminate", "1": "2"})
    assert window.resolved.shapes["Laminate"].bounds[4:] == pytest.approx((0, 0.002))
    window.edit("features", 0)
    _submit(window, {"name": "Metal", "1": "1.2"})
    assert window.project.features[1].support == "Metal"
    assert window.resolved.shapes["Laminate"].bounds[4:] == pytest.approx((0.0002, 0.0022))
    window.edit("planes", 0)
    _submit(window, {"name": "Origin", "orientation": "YZ"})
    assert window.project.profiles[0].plane == "Origin"
    window.edit("profiles", 0)
    _submit(window, {"name": "Outline"})
    assert all(f.profile == "Outline" for f in window.project.features)
    assert window.resolved.shapes["Laminate"].bounds[:2] == pytest.approx((0.0002, 0.0022))
    window.undo()
    assert window.project.features[0].profile == "Footprint"
    window.actions_by_key["polygon"].trigger()
    window.editor.fields["vertices"].setPlainText("0,0\n1,0\n1,1")
    window.editor.submit(False)
    assert window.project.profiles[-1].kind == "Polygon"
    assert "profile" in window.viewport.plotter.actors
    window.actions_by_key["extrude"].trigger()
    window._cancel_editor()
    assert "profile" not in window.viewport.plotter.actors


def test_patch_controls_and_boundary_renames(window, tmp_path):
    window.actions_by_key["lumped_patch"].trigger()
    assert window.project.settings.sweep_points == 3
    assert window.mesh_panel.sizing.currentText() == "Physics-controlled"
    assert window.actions_by_key["lumped"].isEnabled()
    window.actions_by_key["faces"].trigger()
    window.viewport.face_picked.emit("Patch", "z+")
    assert window.editor.read("solid") == "Patch" and window.editor.read("face") == "z+"
    assert not window.project.boundaries
    _submit(window, {"name": "Coated face", "material": "Patch metal"})
    window.actions_by_key["faces"].trigger()
    window.viewport.face_picked.emit("Patch", "z+")
    assert window.editor.read("name") == "Coated face"
    _submit(window, {"name": "Upper wall"})
    window.edit("materials", 1)
    _submit(window, {"name": "Coating", "resistance": "0.2", "reactance": "-0.1"})
    assert window.project.boundaries[0].material == "Coating"
    window.edit("features", 2)
    _submit(window, {"name": "Radiating element"})
    assert window.project.boundaries[0].solid == "Radiating element"
    window.actions_by_key["faces"].trigger()
    window.viewport.face_picked.emit("Ground", "z-")
    _submit(window, {"name": "Bottom", "material": "Copper"})
    assert window.project.boundaries[1].face == "z-"
    window.edit("ports", 0)
    _submit(window, {"impedance": "75", "phase": "45"})
    window.actions_by_key["sweep"].trigger()
    _submit(window, {"stop": "fmax+0.1", "points": "5"})
    assert window.project.settings.sweep_points == 5
    window.parameters.item(2, 0).setText("board_thickness")
    assert window.project.ports[0].gap[-1] == "board_thickness"
    assert window.project.features[1].values[1] == "board_thickness"
    window.parameters.item(8, 0).setText("upper")
    assert window.project.settings.sweep_stop == "upper+0.1"
    assert "5 samples" in window.settings.study_type.text()
    assert "add_discrete_port" in window.code.toPlainText()
    assert "face_impedances" in window.code.toPlainText()
    assert "solver.sweep" in window.code.toPlainText()
    window.path = tmp_path / "layers.fem.json"
    window.save()
    project = window.project
    window.new()
    window.open_path(tmp_path / "layers.fem.json")
    assert window.project == project


@pytest.mark.parametrize(
    "kind,base", [("brick", ("-7", "7", "-4", "4")), ("cylinder", ("3", "2", "4"))]
)
def test_graphical_base_opens_editable_dimensions(window, kind, base):
    window.nav.tree.setCurrentItem(window.nav.materials["PEC"])
    tool = window.actions_by_key["draw" + kind]
    tool.trigger()
    assert not window.lists.isEnabled()
    assert window.cancel_pick.isVisible()
    if kind == "brick":
        window.cancel_pick.click()
    else:
        QTest.keyClick(window.viewport.plotter.interactor, Qt.Key_Escape)
    assert window.drawing is None and not window.project.features
    assert not window.cancel_pick.isVisible()

    tool.trigger()
    base_z = window.resolved.physical_domain[4] * 1000
    window.viewport.base_picked.emit(base)
    QApplication.processEvents()
    _submit(window, {str(len(base) + 1): "20"})
    assert window.lists.isEnabled()
    assert window.project.features[0].values == (*base, f"{base_z:.12g}", "20")


def _wait(window):
    assert window.runner.busy
    assert not window.actions_by_key["new"].isEnabled()
    loop = QEventLoop()
    timer = QTimer(loop)
    timer.timeout.connect(loop.quit)
    timer.start(60000)
    window.runner.finished.connect(loop.quit)
    window.runner.failed.connect(loop.quit)
    loop.exec()
    assert not window.errors
    assert not window.runner.busy


@pytest.mark.gmsh
def test_microstrip_template_opens_a_sheet_and_previews_an_unshielded_port(window):
    window.actions_by_key["patch"].trigger()
    assert not window.project.boundaries and not window.resolved.gaps
    assert "add_waveguide_port" in window.code.toPlainText()
    assert "face_impedances" not in window.code.toPlainText()
    assert "add_discrete_port" not in window.code.toPlainText()
    window.nav.tree.itemClicked.emit(window.nav.parts["Patch"], 0)
    assert window.editor.read("material") == "Patch metal"
    assert window.editor.read("profile") == "Radiator"
    window._cancel_editor()
    window.edit("ports", 0)
    panel = window.editor
    assert panel.read("axis") == "x" and panel.read("position") == "port_x"
    assert panel.read("shape") == "Rectangle"
    panel.frequency.setText("2.45")
    panel.calculate.click()
    _wait(window)
    modes = window.mode_result.port_modes
    assert modes.metadata["port_microstrip"]
    assert modes.metadata["port_has_backing"] is False
    viewer = window.mode_viewer
    assert viewer._quantity.currentText() == "magnitude"
    assert not viewer._mesh.isChecked() and viewer._plane is not None
    viewer._quantity.setCurrentText("real")
    assert viewer._plotter is not None and viewer._plane is None
    viewer._quantity.setCurrentText("magnitude")
    assert viewer._plane is not None
    assert modes.frequency == pytest.approx(2.45e9)
    assert modes[0].metadata["classification"] == "propagating"
    assert 1 < modes[0].neff.real < np.sqrt(4.4)
    assert modes[0].neff.imag < 0
    assert window.viewer is None and window.final_mesh is None


def test_dipole_feed_tracks_arm_dimensions_and_survives_edit(window):
    window.actions_by_key["dipole"].trigger()
    assert window.project.settings.auto_domain and window.project.settings.sweep_points == 5
    assert window.resolved.circles["Feed"] == pytest.approx((0, 0, 0.003))
    assert window.resolved.gaps["Feed"][-2:] == pytest.approx((-0.002, 0.002))
    assert "solver.add_discrete_port(" in window.code.toPlainText()
    window.parameters.item(1, 1).setText("2.5")
    window.parameters.item(2, 1).setText("6")
    assert window.resolved.circles["Feed"] == pytest.approx((0, 0, 0.0025))
    assert window.resolved.gaps["Feed"][-2:] == pytest.approx((-0.003, 0.003))
    window.edit("ports", 0)
    assert window.editor.read("shape") == "Cylinder"
    assert window.editor.make() == window.project.ports[0]
    window.editor.apply.click()
    assert not window.project.ports[0].aperture


def test_open_guide_has_one_backed_feed_and_an_open_end(window):
    window.actions_by_key["radiator"].trigger()
    housing, bore = (window.resolved.shapes[name] for name in window.resolved.roots)
    assert housing.bounds[4] < bore.bounds[4]
    assert housing.bounds[5] == pytest.approx(bore.bounds[5])
    assert window.resolved.circles == {"Feed": (0, 0, pytest.approx(0.013))}
    assert window.resolved.ports["Feed"][0] == bore.bounds[4]
    window.actions_by_key["port"].trigger()
    assert window.editor.make().face == "z+"


def test_antenna_material_order_and_undo(window):
    window.new("circular")
    assert window.settings.priority.isVisible()
    assert window.history.item(1, 2).text() == "Vacuum"
    assert "Later solids" in window.nav.parts["Bore"].toolTip(0)
    menu = QMenu(window)
    window._order_actions(menu, 1)
    earlier, later = menu.actions()
    assert earlier.isEnabled() and not later.isEnabled()
    earlier.trigger()
    assert window.resolved.roots == ("Bore", "Housing")
    assert window.nav.current() == ("features", 0)
    assert window.history.item(0, 2).text() == "Vacuum"
    window.undo()
    assert window.resolved.roots == ("Housing", "Bore")
    window.redo()
    assert window.resolved.roots == ("Bore", "Housing")


@pytest.mark.gmsh
def test_nested_cylinder_preview_with_legacy_rectangle(window):
    window.new()
    # A legacy rectangle on a different plane must not block a new preview.
    old = Port("Port1", "z", "0.1", ("-10", "10", "-4", "4"))
    window._install(
        replace(
            window.project,
            features=tuple(
                Feature(name, "Cylinder", (r, "10", "0", "0", "0"), mat, placement="Base")
                for name, r, mat in (("Cylinder1", "10", "PEC"), ("Cylinder2", "9", "Vacuum"))
            ),
            ports=(old,),
        ),
        "Nested cylinders",
    )
    window.actions_by_key["port"].trigger()
    panel = window.editor
    assert panel.read("placement") == "Cylinder end"
    assert panel.make().shape == "Circle"
    panel.pick.click()
    window.viewport.face_picked.emit("Cylinder2", "z+")
    assert panel.make().face == "z+"
    panel.calculate.click()
    _wait(window)
    assert window.mode_result.port == "Port2"
    modes = window.mode_result.port_modes
    assert modes.frequency == pytest.approx(8e9)
    assert modes.metadata["port_has_backing"] is False
    assert "Evanescent" in window.mode_viewer._info.text()
    assert "Open end" in window.messages.toPlainText()
    assert "evanescent" in window.messages.toPlainText()
    assert window.project.ports == (old,)
    panel.apply.click()
    assert window.resolved.circles["Port2"] == pytest.approx((0, 0, 0.009))
    window.edit("ports", 0)
    assert window.editor.read("shape") == "Rectangle"
    assert window.editor.link_hint.isVisible()
    _submit(window, {"placement": "Cylinder end"})
    assert window.project.ports[0].face == "z-"
    assert window.resolved.ports["Port1"][0] == 0
    window.edit("ports", 0)
    _submit(window, {"placement": "Coordinates", "shape": "Circle", "radius": "3*3"})
    assert not window.project.ports[0].solid
    assert window.resolved.circles["Port1"] == pytest.approx((0, 0, 0.009))


@pytest.mark.gmsh
def test_uncommitted_port_preview_and_mode_selection(window, tmp_path, monkeypatch):
    window.new("guide")
    window.edit("ports", 0)
    panel = window.editor
    panel.pick.click()
    window.viewport.face_picked.emit("Fill", "z-")
    assert panel.make().solid == "Fill"
    assert not window.project.ports[0].solid
    assert window.pending and "port_face" in window.viewport.plotter.actors
    panel.frequency.setText("7.75")
    panel.calculate.click()
    assert window.actions_by_key["stop"].isEnabled()
    _wait(window)
    assert window.viewer is None and window.final_mesh is None
    assert window.mode_result.port == "input"
    assert window.mode_result.port_modes.frequency == pytest.approx(7.75e9)
    assert window.views.tabText(window.views.currentIndex()) == "Port Modes"
    assert window.project.settings.frequency == "8"
    assert window.mode_viewer._mode.minimum() == 1
    output = tmp_path / "modes.h5"
    monkeypatch.setattr(window, "_destination", lambda *args: output)
    window.save_modes.click()
    assert fem.load(output).metadata["port_name"] == "input"
    window.mode_viewer._mode.setValue(2)
    assert window.use_mode.text() == "Use mode 2"
    window.use_mode.click()
    assert panel.read("mode") == "2"
    panel.apply.click()
    assert window.project.ports[0].mode == 2 and window.project.ports[0].face == "z-"
    window.edit("features", 3)
    _submit(window, {"name": "Core"})
    assert window.project.ports[0].solid == "Core"
    window.parameters.item(2, 1).setText("45")
    assert window.resolved.ports["input"][0] == pytest.approx(-0.0225)
    assert window.mode_viewer is None
    window.open_path(output)
    assert window.viewer._mode.maximum() >= 2


def test_linked_feed_follows_conductors_and_keeps_footprint(window):
    window.new("lumped_patch")
    window.edit("ports", 0)
    panel = window.editor
    assert not hasattr(panel, "calculate")
    panel.pick.click()
    window.viewport.face_picked.emit("Patch", "z-")
    window.viewport.face_picked.emit("Ground", "z-")
    assert "opposing" in panel.error.text()
    window.viewport.face_picked.emit("Ground", "z+")
    assert panel.make().other == "Patch"
    panel.apply.click()
    assert window.project.ports[0].aperture == ("feed_x-1", "feed_x+1", "-1", "1")
    window.parameters.item(2, 1).setText("3.1")
    assert window.resolved.gaps["Feed"][-1] == pytest.approx(0.0031)
    window.edit("features", 2)
    _submit(window, {"name": "Top"})
    assert window.project.ports[0].other == "Top"
    window.edit("ports", 0)
    assert window.editor.read("placement") == "Between faces"
    _submit(window, {"placement": "Coordinates"})
    assert not window.project.ports[0].solid
    assert window.resolved.gaps["Feed"][-1] == pytest.approx(0.0031)


@pytest.mark.gmsh
def test_result_and_mesh_lifetime(window, tmp_path, monkeypatch):
    guide = antenna_project()
    initial = replace(guide, settings=replace(guide.settings, size="10"))
    window._install(initial, "Two-port waveguide")
    path = tmp_path / "run.h5"
    monkeypatch.setattr(window, "_destination", lambda *args: path)
    window.actions_by_key["mesh"].trigger()
    _wait(window)
    first = window.mesh
    panel = window.mesh_panel
    panel.size_edit.setText("7")
    panel.build_button.click()
    _wait(window)
    assert panel.active is first and window.mesh is panel.preview
    assert panel.preview is not first and len(panel.options) == 2
    assert window.nav.mesh_root.childCount() == 2
    window.nav.tree.itemClicked.emit(window.nav.mesh_root.child(0), 0)
    assert window.mesh is first
    window.nav.tree.itemClicked.emit(window.nav.mesh_root.child(1), 0)
    assert window.mesh is not first
    assert window.project.settings.size == "10"
    assert window.views.tabText(window.views.currentIndex()) == "3D Mesh"
    assert window.viewport._mode == "objects"
    assert window.full_domain.isVisible() and not window.cut_controls.isVisible()
    window.full_domain.click()
    assert window.viewport._mode == "mesh"
    window.full_domain.click()
    window.actions_by_key["section"].trigger()
    assert window.cut_controls.isVisible() and not window.full_domain.isVisible()
    window.plane.setCurrentIndex(1)
    window.depth.setValue(22)
    assert window.views.tabText(window.views.currentIndex()) == "2D Section"
    assert "z =" in window.depth_label.text()
    window.depth_mm.setValue(1.2345)
    assert window.viewport._depth == pytest.approx(1.2345)
    window.actions_by_key["exterior"].trigger()
    window.actions_by_key["section"].trigger()
    assert window.depth_mm.value() == pytest.approx(1.2345)
    assert window.viewport._depth == pytest.approx(1.2345)
    panel.choose_button.click()
    assert window.project.settings.size == "7"
    assert window.code.toPlainText() == python_source(window.project)
    window.actions_by_key["study"].trigger()
    assert window.settings.mesh_choice.currentIndex() == 1
    backend = window.settings.backend
    assert backend.isVisible() and backend.currentData() == "auto"
    backend.activated.emit(backend.findData("scipy"))
    assert backend.currentData() == window.project.settings.backend == "scipy"
    assert "backend='scipy'" in window.code.toPlainText()
    assert panel.active is window.mesh and len(panel.options) == 2
    window.undo()
    assert backend.currentData() == window.project.settings.backend == "auto"
    assert window.settings.mesh_choice.currentIndex() == 1
    window.settings.mesh_choice.activated.emit(0)
    assert window.project.settings.size == "10"
    assert window.mesh is first
    window.actions_by_key["solve"].trigger()
    _wait(window)
    assert "Verified the selected initial mesh" in window.messages.toPlainText()
    assert window.viewer and window.views.currentIndex() == 3
    assert "Current run" in window.mesh_label.text()
    assert len(fem.load(path).mesh_data.elements) == len(window.mesh.elements)
    window.actions_by_key["study"].trigger()
    assert window.mesh is first
    window.actions_by_key["final"].trigger()
    assert window.mesh is window.final_mesh and window.mesh is not first
    window.views.setCurrentIndex(1)
    assert "mesh" in window.viewport.plotter.actors
    window.edit("features", 0)
    window.editor.submit(True)
    window._cancel_editor()
    assert window.views.currentIndex() == 1 and "mesh" in window.viewport.plotter.actors
    window.change(
        replace(window.project, settings=replace(window.project.settings, size="9")), "Edited"
    )
    assert window.mesh is None and not window.views.isTabEnabled(1)
    window.views.setCurrentIndex(3)
    assert "Previous model" in window.mesh_label.text()
    window.open_path(path)
    assert "Saved archive" in window.mesh_label.text()
    assert window.project != initial
    window.parameters.item(3, 1).setText("5")
    assert not panel.options
