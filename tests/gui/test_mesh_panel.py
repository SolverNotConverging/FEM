"""Offscreen comparison of mesh previews and the independently configured study."""

from dataclasses import replace
from math import sqrt

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from fem.gui import mesh_panel
from fem.gui.jobs import JobResult
from fem.gui.project import PHYSICS_PRESETS, Project, antenna_project, validate
from tests.gui.models import insert_project


@pytest.fixture
def panel():
    app = QApplication.instance() or QApplication([])
    panel = mesh_panel.MeshPanel()
    panel.reset(insert_project())
    panel.resize(292, 630)
    panel.show()
    app.processEvents()
    try:
        yield panel
    finally:
        panel.close()


def _mesh(scale=1):
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]) * (scale * 1e-3)
    return JobResult(points, np.array([[0, 1, 2, 3]]), None, None)


def test_custom_size_presets_and_expressions(panel):
    project = insert_project()
    fixed = replace(
        project,
        domain=("-45", "45", "-40", "40", "-30", "40"),
        settings=replace(project.settings, auto_domain=False, pml_thickness="3"),
    )
    panel.reset(fixed)
    builds = []
    panel.build_requested.connect(lambda *args: builds.append(args))
    assert panel.size_edit.text() == "10"
    assert panel.options == ()
    assert panel.active is panel.preview is None
    sizes = []
    for i in range(1, panel.preset.count()):
        panel.preset.setCurrentIndex(i)
        sizes.append(float(panel.size_edit.text()))
    assert sizes == [15, 9, 5.625, 3.75]
    panel.size_edit.setText("0")
    panel.build_button.click()
    assert not builds and panel.error.isVisible()
    panel.size_edit.setText("unknown")
    panel.build_button.click()
    assert not builds and "unknown" in panel.error.text()
    panel.size_edit.selectAll()
    QTest.keyClicks(panel.size_edit, "width / 6")
    assert panel.preset.currentText() == "Custom"
    panel.order.setCurrentIndex(1)
    panel.refinements.setValue(3)
    panel.build_button.click()
    assert not panel.error.isVisible()
    assert builds == [("width / 6", 2, 2, 3)]


def test_manual_sizes_in_auto_antenna_use_outer_pml_dimensions(panel):
    guide = antenna_project()
    # Dormant manual fields must not be evaluated, even when they contain stale names.
    guide = replace(guide, domain=("unused",) * 6)
    panel.reset(guide)
    for thickness in (None, "wall * 2"):
        if thickness:
            guide = replace(guide, settings=replace(guide.settings, pml_thickness=thickness))
            panel.sync(guide, validate(guide))
        limits = np.asarray(validate(guide).domain).reshape(3, 2)
        longest = np.max(limits[:, 1] - limits[:, 0]) * 1000
        sizes = [float(panel.preset.itemData(i)) for i in range(1, panel.preset.count())]
        np.testing.assert_allclose(sizes, longest / np.array([6, 10, 16, 24]))


def test_new_antenna_starts_with_physics_sizing(panel):
    panel.reset(Project())
    assert panel.sizing.currentText() == "Physics-controlled"
    assert panel.physics_preset.currentText() == "Coarse"
    assert panel.frequency.text() == "8 GHz"
    assert not panel.size_edit.isVisible()


def test_physics_sizing_tracks_frequency_order_and_refinements(panel):
    assert panel.sizing.isVisible() and not panel.physics_preset.isVisible()
    assert panel.size_edit.isVisible()
    project = antenna_project()
    builds = []
    panel.build_requested.connect(lambda *args: builds.append(args))
    panel.reset(project)
    assert panel.sizing.isVisible()
    panel.size_edit.setText("width / 4")
    panel.sizing.setCurrentText("Physics-controlled")
    assert panel.physics_preset.isVisible() and panel.frequency.isVisible()
    assert not panel.size_edit.isVisible() and not panel.preset.isVisible()
    assert panel.frequency.text() == "8 GHz"
    assert panel.physics_preset.currentText() == "Normal"
    assert "10 elements per wavelength" in panel.note.text()
    panel.order.setCurrentIndex(1)
    assert "5 elements per wavelength" in panel.note.text()
    QTest.keyClick(panel.refinements, Qt.Key_Up)
    for index, expected in enumerate(PHYSICS_PRESETS):
        panel.physics_preset.setCurrentIndex(index)
        panel.build_button.click()
        assert builds[-1] == (f"Physics:{expected}", 2, 2, 1)
    panel.sizing.setCurrentText("Manual size")
    assert panel.size_edit.text() == "width / 4"
    panel.build_button.click()
    assert builds[-1] == ("width / 4", 2, 2, 1)


def test_physics_sweep_and_mixed_manual_previews(panel):
    study = antenna_project()
    study = replace(
        study, settings=replace(study.settings, size="Physics:Fine", sweep_stop="width / 2")
    )
    other = replace(study, settings=replace(study.settings, size="width / 6"))
    assert mesh_panel.mesh_size_label(study.settings.size) == "Physics · Fine"
    assert mesh_panel.mesh_size_label(other.settings.size) == "width / 6 mm"
    first, second = _mesh(), _mesh(2)
    panel.add(study, first)
    assert panel.physics_preset.currentText() == "Fine"
    assert panel.frequency.text() == "10 GHz"
    assert panel.form.labelForField(panel.frequency).text() == "Sweep maximum"
    assert "Physics · Fine" in panel.table.item(0, 0).text()
    assert "mm" not in panel.table.item(0, 0).toolTip()
    panel.add(other, second, activate=False)
    assert panel.size_edit.isVisible() and panel.size_edit.text() == "width / 6"
    assert panel.table.item(1, 0).text() == "width / 6 mm"
    panel.sync(other)
    panel.table.setCurrentCell(0, 0)
    assert panel.physics_preset.currentText() == "Fine"
    assert panel.preview is first and panel.active is second
    assert panel.choose_button.isEnabled()
    panel.physics_preset.setCurrentText("Coarse")
    assert not panel.choose_button.isEnabled()
    panel.physics_preset.setCurrentText("Fine")
    choices = []
    panel.choose_requested.connect(lambda *args: choices.append(args))
    panel.choose_button.click()
    assert choices == [("Physics:Fine", 1, 2, 0)]
    panel.reset(insert_project())
    assert panel.sizing.isVisible() and not panel.physics_preset.isVisible()
    assert panel.size_edit.isVisible() and panel.size_edit.text() == "10"


def test_inspection_is_independent_of_study_and_replacement(panel):
    study = insert_project()
    other = replace(
        study, settings=replace(study.settings, order=2, size="width / 6", refinements=2)
    )
    first, second, replacement = _mesh(), _mesh(2), _mesh(3)
    previews, chosen = [], []
    panel.inspect_requested.connect(lambda: previews.append(panel.preview))
    panel.choose_requested.connect(lambda *args: chosen.append(args))
    panel.add(study, first)
    panel.add(other, second, activate=False)
    assert panel.active is first and panel.preview is second
    assert panel.table.currentRow() == 1 and panel.table.item(0, 0).font().bold()
    assert panel.size_edit.text() == "width / 6"
    assert panel.order.currentIndex() == 1 and panel.refinements.value() == 2
    panel.add(other, replacement, activate=False)
    assert panel.options == (("10", 1, 2, first), ("width / 6", 2, 2, replacement))
    assert panel.preview is replacement and not previews
    panel.choose_button.click()
    assert chosen == [("width / 6", 2, 2, 2)]
    assert panel.active is first
    panel.sync(other)
    assert panel.preview is panel.active is replacement
    assert not panel.remove_button.isEnabled() and not panel.choose_button.isEnabled()
    assert not previews
    point = panel.table.visualItemRect(panel.table.item(0, 1)).center()
    QTest.mouseClick(panel.table.viewport(), Qt.LeftButton, pos=point)
    assert previews == [first]
    assert panel.active is replacement and panel.preview is first
    panel.table.setCurrentCell(0, 2)
    assert len(previews) == 1
    panel.remove_button.click()
    assert previews == [first, replacement]
    assert panel.active is panel.preview is replacement
    panel.sync(study)
    assert panel.active is panel.preview is None
    assert len(panel.options) == 1
    panel.reset(other)
    assert panel.options == ()
    assert panel.active is panel.preview is None
    assert len(previews) == 2


def test_geometry_orders_are_distinct_mesh_choices(panel):
    study = insert_project()
    cubic = replace(study, settings=replace(study.settings, geometry_order=3))
    first, second = _mesh(), _mesh()
    panel.add(study, first)
    assert panel.geometry_order.currentText() == "Q2 (quadratic)"
    builds, chosen = [], []
    panel.build_requested.connect(lambda *args: builds.append(args))
    panel.choose_requested.connect(lambda *args: chosen.append(args))
    panel.geometry_order.setCurrentIndex(2)
    panel.build_button.click()
    assert builds == [("10", 1, 3, 0)]
    panel.add(cubic, second, activate=False)
    assert panel.options == (("10", 1, 2, first), ("10", 1, 3, second))
    assert panel.active is first and panel.preview is second
    panel.choose_button.click()
    assert chosen == builds
    panel.sync(cubic)
    assert panel.active is second


def test_refinements_are_study_settings(panel):
    project = insert_project()
    result = _mesh()
    panel.add(project, result)
    chosen = []
    panel.choose_requested.connect(lambda *args: chosen.append(args))
    panel.refinements.setValue(4)
    panel.choose_button.click()
    assert chosen == [("10", 1, 2, 4)]
    panel.sync(replace(project, settings=replace(project.settings, refinements=4)))
    assert panel.active is panel.preview is result
    assert not panel.choose_button.isEnabled()
    assert len(panel.options) == 1


def test_statistics_use_all_cells_in_bounded_views(panel, monkeypatch):
    p = np.array([[0, 0, 0], [1, 0, 0], [0.5, sqrt(3) / 2, 0], [0.5, sqrt(3) / 6, sqrt(2 / 3)]])
    points = np.vstack((p * 1e-3, _mesh(2).points))
    cells = np.tile(np.arange(4), (32769, 1))
    cells[-1] += 4
    batches = []
    quality = mesh_panel.mesh_quality

    def measure(mesh):
        assert np.shares_memory(mesh.t, cells)
        assert np.shares_memory(mesh.p, points)
        batches.append(mesh.t.shape[1])
        return quality(mesh)

    monkeypatch.setattr(mesh_panel, "mesh_quality", measure)
    panel.add(insert_project(), JobResult(points, cells, None, None))
    assert len(batches) > 1 and sum(batches) == len(cells)
    assert [widget.text() for widget in panel.values] == [
        "8",
        "32,769",
        "1 mm",
        "2.828 mm",
        "0.8399",
    ]
