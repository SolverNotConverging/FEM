"""Workbench backend availability, local preflight and portable solver settings."""

from dataclasses import replace
from unittest.mock import Mock

import pytest
from PySide6.QtWidgets import QApplication, QLabel

from fem.common import linalg
from fem.common.errors import BackendCapabilityError
from fem.gui import editors, project
from fem.gui.circular import circular_project, dipole_project
from fem.gui.patch import lumped_patch_project, patch_project


@pytest.mark.parametrize(
    "template",
    [
        lumped_patch_project,
        dipole_project,
        project.antenna_project,
        circular_project,
        lambda: circular_project(open_end=True),
        patch_project,
    ],
)
def test_auto_is_deferred_until_the_solver_knows_the_mesh(template, monkeypatch):
    def premature_probe(request):
        pytest.fail(f"GUI resolved {request} before the numerical solver")

    monkeypatch.setattr(linalg, "resolve_backend", premature_probe)
    p = template()
    assert p.settings.backend == "auto"
    assert "backend='auto'" in project.python_source(p)
    solver = Mock()
    project.solve(p, solver)
    method = solver.sweep if p.settings.sweep_stop else solver.solve
    assert method.call_args.kwargs["backend"] == "auto"


@pytest.fixture
def capabilities(monkeypatch):
    """An unavailable resident backend should leave other supported choices enabled."""

    def direct(request):
        if request.startswith("sparta"):
            raise BackendCapabilityError("SPARTA missing")
        if request in ("cuda-resident", "gpu"):
            raise BackendCapabilityError("cuDSS unavailable")
        return request

    monkeypatch.setattr(linalg, "resolve_backend", direct)


def test_antenna_setup_switches_study_and_disables_unsupported_backends(capabilities):
    app = QApplication.instance() or QApplication([])
    p = project.Project()
    panel = editors.setup_editor(None, p)
    try:
        assert not {"family", "boundary"} & panel.fields.keys()
        assert panel.make() == p
        assert panel.read("modes") == "1"
        panel.fields["range"].setCurrentText("Linear sweep")
        panel.fields["stop"].setText("10")
        panel.fields["points"].setText("5")
        assert panel.make().settings == replace(p.settings, sweep_stop="10", sweep_points=5)
        panel.fields["range"].setCurrentText("Single frequency")
        assert panel.make() == p
        combo = panel.fields["backend"]
        assert combo.currentText() == "Auto"
        assert combo.currentData() == "auto"
        sparta = combo.model().item(combo.findData("sparta-metal"))
        assert not sparta.isEnabled() and "Apple" in sparta.toolTip()
        row = combo.findData("cuda-resident")
        resident = combo.model().item(row)
        assert not resident.isEnabled() and "cuDSS" in resident.toolTip()
        combo.setCurrentIndex(row)
        assert not panel.apply.isEnabled()
        assert any("cuDSS" in label.text() for label in panel.findChildren(QLabel))
        assert combo.model().item(combo.findData("cuda-hybrid")).isEnabled()
        combo.setCurrentIndex(combo.findData("cuda-hybrid"))
        assert panel.make().settings.backend == "cuda-hybrid"
        assert panel.apply.isEnabled()
    finally:
        panel.close()
        app.processEvents()


@pytest.mark.parametrize("request_name", ["gpu", "cuda-resident"])
def test_saved_unavailable_backend_round_trips_but_cannot_run(tmp_path, capabilities, request_name):
    p = project.antenna_project()
    p = replace(p, settings=replace(p.settings, backend=request_name))
    path = tmp_path / "other-machine.json"
    project.save_project(p, path)
    loaded = project.load_project(path)
    assert loaded == p
    assert f"backend={request_name!r}" in project.python_source(loaded)
    solver = Mock()
    with pytest.raises(ValueError, match="cuDSS.*Auto"):
        project.solve(loaded, solver)
    solver.solve.assert_not_called()
    app = QApplication.instance() or QApplication([])
    panel = editors.setup_editor(None, loaded)
    try:
        combo = panel.fields["backend"]
        assert combo.currentData() == request_name
        assert not panel.apply.isEnabled()
        combo.setCurrentIndex(combo.findData("scipy"))
        assert panel.apply.isEnabled()
        project.solve(panel.make(), solver)
        assert solver.solve.call_args.kwargs["backend"] == "scipy"
    finally:
        panel.close()
        app.processEvents()


def test_compute_checks_explicit_backend_before_asking_for_output(capabilities, monkeypatch):
    from fem.gui.window import Workbench

    app = QApplication.instance() or QApplication([])
    window = Workbench()
    destination = Mock(return_value=None)
    monkeypatch.setattr(window, "_destination", destination)
    try:
        p = project.antenna_project()
        window._install(replace(p, settings=replace(p.settings, backend="gpu")), "Saved project")
        window._study()
        assert "cuDSS" in window.settings.method.text()
        picker = window.settings.backend
        assert picker.currentData() == "gpu"
        disabled = picker.model().item(picker.findData("cuda-resident"))
        assert not disabled.isEnabled() and "cuDSS" in disabled.toolTip()
        assert picker.model().item(picker.findData("scipy")).isEnabled()
        with pytest.raises(ValueError, match="cuDSS.*Auto"):
            window.run(True)
        destination.assert_not_called()
        picker.activated.emit(picker.findData("auto"))
        assert window.project.settings.backend == "auto"
        assert picker.findData("gpu") < 0 and "cuDSS" not in window.settings.method.text()
        window.run(True)
        destination.assert_called_once()
    finally:
        window.runner.close()
        window.saved = window.project
        window.close()
        app.processEvents()
