"""The material-first antenna GUI presents material models and preserves expressions."""

from dataclasses import replace

import pytest
from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QApplication

from fem.gui import editors
from fem.gui.project import (
    Material,
    Parameter,
    Project,
    antenna_project,
    material_names,
    material_preset,
    validate,
)
from fem.gui.window import Workbench


@pytest.fixture
def app():
    application = QApplication.instance() or QApplication([])
    yield application
    application.sendPostedEvents(None, QEvent.DeferredDelete)
    application.processEvents()


def _items(combo):
    return [combo.itemText(i) for i in range(combo.count())]


def test_material_editor_switches_fields_and_persists_only_relevant_inputs(app):
    panel = editors.item_editor(None, antenna_project(), "materials", None, None)
    try:
        panel.show()
        fields = panel.fields

        def visible():
            return {key for key, field in fields.items() if field.isVisible()} - {"name", "kind"}

        assert _items(fields["kind"]) == ["Dielectric", "Conductor", "Impedance"]
        assert visible() == {"epsilon", "loss_tangent", "mu"}
        fields["name"].setText("Custom")
        fields["epsilon"].setText("4.4")
        fields["mu"].setText("1.1")
        fields["loss_tangent"].setText("0.02")
        assert panel.make() == Material("Custom", "4.4", mu="1.1", loss_tangent="0.02")
        fields["kind"].setCurrentText("Conductor")
        assert visible() == {"conductivity", "mu"}
        fields["conductivity"].setText("2 * 1e7")
        assert panel.make() == Material(
            "Custom", kind="Conductor", conductivity="2 * 1e7", mu="1.1"
        )
        fields["kind"].setCurrentText("Impedance")
        assert visible() == {"resistance", "reactance"}
        fields["reactance"].setText("-0.2")
        assert panel.make() == Material(
            "Custom", kind="Impedance", resistance="0.05", reactance="-0.2"
        )
        fields["kind"].setCurrentText("Dielectric")
        assert panel.make().loss_tangent == "0.02"
    finally:
        panel.close()
        panel.deleteLater()


def test_parameter_rename_preserves_all_material_expressions():
    project = replace(
        antenna_project(),
        materials=(
            Material("Dielectric", "width/10", mu="width/20", loss_tangent="width*1e-3"),
            Material("Metal", kind="Conductor", conductivity="width*1e6", mu="width/20"),
            Material("Film", kind="Impedance", resistance="width/100", reactance="-width/100"),
        ),
    )
    renamed = editors.update_item(project, "parameters", 0, Parameter("span", "20"))
    dielectric, metal, film = renamed.materials
    assert (dielectric.epsilon, dielectric.mu, dielectric.loss_tangent) == (
        "span/10",
        "span/20",
        "span*1e-3",
    )
    assert (metal.conductivity, metal.mu) == ("span*1e6", "span/20")
    assert (film.resistance, film.reactance) == ("span/100", "-span/100")
    validate(renamed)


def test_material_library_selection_and_conductor_placement(app, monkeypatch):
    window = Workbench()
    errors = []
    monkeypatch.setattr(window, "_error", errors.append)
    try:
        window.new("antenna")
        nav, settings = window.nav, window.settings
        assert not nav.metals.isExpanded()
        names = material_names(window.project)
        assert len(names) == len(set(names)) == len(nav.materials)
        assert _items(settings.active_choice) == list(names) == _items(settings.material)
        for i in range(nav.metals.childCount()):
            item = nav.metals.child(i)
            name = item.material
            assert item is nav.materials[name]
            assert f"{material_preset(name).conductivity:.6g} S/m" in item.toolTip(0)
        assert {"Copper", "Aluminium", "Gold", "Silver"} <= set(names)
        assert "PMC" not in nav.materials
        nav.search.setText("Gold")
        assert nav.metals.isExpanded() and not nav.materials["Gold"].isHidden()
        nav.search.clear()
        nav.tree.setCurrentItem(nav.materials["Gold"])
        assert window.active_material == "Gold"
        assert "S/m" in settings.properties.text() and "Read only" in settings.properties.text()
        window.actions_by_key["block"].trigger()
        assert window.editor.read("material") == "Gold"
        window.editor.apply.click()
        assert window.project.features[-1].name in window.viewport._conductors

        window.actions_by_key["material"].trigger()
        fields = window.editor.fields
        fields["name"].setText("Alloy")
        fields["kind"].setCurrentText("Conductor")
        fields["conductivity"].setText("7.5e6")
        fields["mu"].setText("2")
        window.editor.apply.click()
        assert window.active_material == "Alloy"
        assert "7.5e6 S/m" in settings.details.text() and "μr = 2" in settings.properties.text()
        assert "7.5e6 S/m" in nav.materials["Alloy"].toolTip(0)
        assert nav.materials["Alloy"].parent() is not nav.metals
        window.actions_by_key["edit_material"].trigger()
        assert window.editor.make() == window.project.materials[-1]
        window._cancel_editor()
        window.actions_by_key["block"].trigger()
        assert window.editor.read("material") == "Alloy"
        window.editor.fields["2"].setText("0")
        window.editor.fields["5"].setText("20")
        window.editor.apply.click()
        name = window.project.features[-1].name
        assert name in window.viewport._conductors and name in window.viewport._sheets
        assert settings.material_in_use
        assert not errors
    finally:
        window.runner.close()
        if window.editor:
            window._cancel_editor()
        window.saved = window.project
        window.close()


def test_new_antenna_preserves_dielectric_loss_and_has_all_material_models(app):
    project = Project(materials=(Material("Ceramic", "3.5", loss_tangent="0.003", mu="1.5"),))
    panel = editors.item_editor(None, project, "materials", 0, None)
    try:
        assert _items(panel.fields["kind"]) == ["Dielectric", "Conductor", "Impedance"]
        assert panel.fields["conductivity"].isHidden() and panel.fields["resistance"].isHidden()
        assert panel.make() == project.materials[0]
        assert "Copper" in material_names(project) and "PMC" not in material_names(project)
        validate(project)
    finally:
        panel.close()
        panel.deleteLater()
