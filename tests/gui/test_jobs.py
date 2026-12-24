"""Exercise the workbench's process boundary using the installed FEM interpreter."""

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication

import fem
from fem.common._view_model import _Source
from fem.gui import jobs, worker
from fem.gui.circular import circular_project
from fem.gui.patch import lumped_patch_project
from fem.gui.project import antenna_project, save_project


@pytest.fixture
def runner():
    app = QApplication.instance() or QApplication([])
    job = jobs.JobRunner()
    try:
        yield job
    finally:
        job.close()
        app.processEvents()


def wait_for_job(job):
    if not job.busy:
        return
    loop = QEventLoop()
    timeout = QTimer(loop)
    timeout.setSingleShot(True)
    timeout.timeout.connect(loop.quit)
    job.finished.connect(loop.quit)
    job.failed.connect(loop.quit)
    job.cancelled.connect(loop.quit)
    timeout.start(60_000)
    loop.exec()
    assert not job.busy, "Timed out waiting for the FEM worker"


@pytest.mark.gmsh
@pytest.mark.parametrize("sweep", [False, pytest.param(True, marks=pytest.mark.slow)])
def test_mesh_then_solve_publishes_final_mesh_and_archive(runner, tmp_path, sweep):
    results, errors, log = [], [], []
    runner.finished.connect(results.append)
    runner.failed.connect(errors.append)
    runner.message.connect(log.append)
    project = antenna_project()
    if sweep:
        project = replace(
            project, settings=replace(project.settings, sweep_stop="8.2", sweep_points=2)
        )
    runner.start(project)
    wait_for_job(runner)
    assert not errors
    (preview,) = results
    assert preview.output is None
    assert preview.port is None and preview.port_modes is None
    assert preview.points.shape[1] == 3
    assert preview.elements.shape[1] == 4
    assert len(preview.tags) == len(preview.elements)
    assert preview.background == 0 and preview.background in preview.tags
    assert len(preview.metal) > 0 and preview.metal.shape[1] == 3
    assert any("[Mesh] PML thickness" in line for line in log)

    output = tmp_path / "selected mesh.h5"
    output.write_bytes(b"old")
    runner.start(project, output, expected_mesh=preview)
    wait_for_job(runner)
    assert not errors
    assert len(results) == 2
    assert results[1].output == output
    verified = next(i for i, line in enumerate(log) if "Verified the selected initial mesh" in line)
    solve = next(i for i, line in enumerate(log) if line.startswith("[Solve]"))
    assert verified < solve
    assert any(line.startswith("[Results]") for line in log)
    result = fem.load(output)
    if sweep:
        assert isinstance(result, fem.AntennaSweep)
        np.testing.assert_allclose(result.frequencies, [8e9, 8.2e9])
        assert result.s_parameters.shape == (2, 2, 2)
        assert any("2-point sweep" in message for message in log)
        result = result[-1]
    assert isinstance(result, fem.AntennaResult)
    assert result.s_parameters.shape == (2, 2)
    saved = result.mesh_data
    np.testing.assert_array_equal(saved.coordinates, results[1].points)
    np.testing.assert_array_equal(saved.elements, results[1].elements)
    np.testing.assert_array_equal(saved.metadata["element_tags"], results[1].tags)
    assert list(tmp_path.iterdir()) == [output]


@pytest.mark.gmsh
def test_port_preview_keeps_fields_after_scratch_cleanup(runner, tmp_path, monkeypatch):
    # A fresh interpreter should run the worker belonging to the open GUI,
    # even if the calling shell points to another install.
    (tmp_path / "fem.py").write_text("raise RuntimeError('wrong FEM installation')")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    results, errors, log = [], [], []
    runner.finished.connect(results.append)
    runner.failed.connect(errors.append)
    runner.message.connect(log.append)
    project = antenna_project()
    project = replace(
        project, settings=replace(project.settings, pml_thickness="wall*5", pml_distance="height")
    )
    runner.start(project)
    wait_for_job(runner)
    assert not errors
    mesh = results.pop()
    log.clear()
    runner.start(project, port="input", frequency=7.75e9, expected_mesh=mesh)
    scratch = Path(runner._scratch.name)
    wait_for_job(runner)
    assert not errors and not scratch.exists()
    (preview,) = results
    assert preview.port == "input" and preview.output is None
    assert any("PML thickness 10 mm, distance 8 mm" in line for line in log)
    assert any("Verified the selected initial mesh" in line for line in log)
    assert any(line.startswith("[Port]") for line in log)
    assert not any(line.startswith(("[Solve]", "[Results]")) for line in log)
    np.testing.assert_array_equal(preview.elements, mesh.elements)
    modes = preview.port_modes
    assert isinstance(modes, fem.ModeSet)
    assert modes.frequency == 7.75e9 and modes.dimension == 2
    assert len(modes) >= project.settings.modes
    assert modes.metadata["port_name"] == "input"
    assert modes.mesh_data.axes == ("x", "y")
    assert np.isfinite(modes.neff).all() and modes.neff[0].real > 0
    fields = _Source(modes).selected_mode(modes, 0).fields
    assert np.linalg.norm(fields.component("Ey")) > 0
    assert np.linalg.norm(fields.component("Hx")) > 0

    changed = replace(mesh, points=mesh.points + 0.001)
    log.clear()
    runner.start(project, port="input", expected_mesh=changed)
    wait_for_job(runner)
    assert len(errors) == 1 and "node coordinates" in errors[0]
    assert not any(line.startswith("[Port]") for line in log)


def test_port_preview_rejects_invalid_combinations(runner, tmp_path):
    errors = []
    runner.failed.connect(errors.append)
    output = tmp_path / "unchanged.h5"
    output.write_bytes(b"previous result")
    runner.start(antenna_project(), output, port="input")
    runner.start(antenna_project(), port="input", frequency=float("nan"))
    runner.start(antenna_project(), frequency=8e9)
    runner.start(lumped_patch_project(), port="Feed")
    assert len(errors) == 4 and not runner.busy
    assert "waveguide" in errors[-1]
    assert output.read_bytes() == b"previous result"


@pytest.mark.gmsh
def test_preview_and_port_job_share_cubic_geometry(runner):
    results, errors = [], []
    runner.finished.connect(results.append)
    runner.failed.connect(errors.append)
    project = circular_project()
    project = replace(project, settings=replace(project.settings, geometry_order=3))
    runner.start(project)
    wait_for_job(runner)
    assert not errors
    mesh = results.pop()
    assert mesh.geometry["vertices"].shape[1] == 3
    assert np.linalg.norm(mesh.geometry["offsets"]) > 0
    runner.start(project, port="Input", expected_mesh=mesh)
    wait_for_job(runner)
    assert not errors
    preview = results.pop()
    for name in ("vertices", "offsets"):
        np.testing.assert_array_equal(preview.geometry[name], mesh.geometry[name])
    assert preview.port_modes.mesh_data.info["geometry_order"] == 3

    changed = dict(mesh.geometry, offsets=mesh.geometry["offsets"] * 0.5)
    runner.start(project, port="Input", expected_mesh=replace(mesh, geometry=changed))
    wait_for_job(runner)
    assert len(errors) == 1 and "geometry offsets" in errors[0]


def test_non_antenna_job_rejected_before_starting_worker(runner, tmp_path):
    errors = []
    runner.failed.connect(errors.append)
    project = antenna_project()
    project = replace(project, settings=replace(project.settings, family="Eigenfrequency"))
    runner.start(project, tmp_path / "run.h5")
    assert not runner.busy and len(errors) == 1
    assert "antenna" in errors[0].lower()
    assert not list(tmp_path.iterdir())


@pytest.mark.gmsh
def test_port_worker_skips_driven_sweep(monkeypatch, tmp_path):
    def unexpected(*args, **kwargs):
        pytest.fail("A mode preview must not run the driven antenna study.")

    monkeypatch.setattr(fem.AntennaSolver3D, "solve", unexpected)
    monkeypatch.setattr(fem.AntennaSolver3D, "sweep", unexpected)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["worker", "port", "--port=output"])
    project = antenna_project()
    project = replace(project, settings=replace(project.settings, sweep_stop="8.2"))
    save_project(project, tmp_path / "project.json")
    worker.main()
    assert not (tmp_path / "result.h5").exists()
    modes = fem.load(tmp_path / "port.h5")
    assert modes.metadata["port_name"] == "output" and modes.frequency == pytest.approx(8.2e9)


@pytest.mark.gmsh
def test_wrong_selected_mesh_prevents_solve_and_preserves_archive(runner, tmp_path):
    results, errors, log = [], [], []
    runner.finished.connect(results.append)
    runner.failed.connect(errors.append)
    runner.message.connect(log.append)
    project = antenna_project()
    runner.start(project)
    wait_for_job(runner)
    assert not errors
    preview = results.pop()
    output = tmp_path / "saved.h5"
    output.write_bytes(b"existing study")
    for field, label in (
        ("points", "node coordinates"),
        ("elements", "connectivity"),
        ("tags", "material tags"),
    ):
        changed = getattr(preview, field).copy()
        changed.flat[0] += 1
        runner.start(project, output, expected_mesh=replace(preview, **{field: changed}))
        wait_for_job(runner)
        assert len(errors) == 1 and label in errors.pop()
        assert not results
        assert not any(line.startswith("[Solve]") for line in log)
        assert output.read_bytes() == b"existing study"
        assert list(tmp_path.iterdir()) == [output]


@pytest.mark.parametrize("action", ["cancel", "close"])
def test_stop_during_startup_preserves_existing_archive(runner, tmp_path, action):
    output = tmp_path / "mine.h5"
    output.write_bytes(b"previous result")
    events = []
    runner.finished.connect(events.append)
    runner.failed.connect(events.append)
    runner.cancelled.connect(lambda: events.append("cancelled"))
    project = antenna_project()
    runner.start(project, output)
    with pytest.raises(RuntimeError, match="already running"):
        runner.start(project)
    getattr(runner, action)()
    if action == "close":
        assert not runner.busy
    wait_for_job(runner)
    assert events == ["cancelled"]
    assert output.read_bytes() == b"previous result"
    assert list(tmp_path.iterdir()) == [output]


def test_worker_failure_preserves_previous_archive(runner, tmp_path, monkeypatch):
    output = tmp_path / "mine.h5"
    output.write_bytes(b"previous result")
    errors = []
    runner.failed.connect(errors.append)
    monkeypatch.setattr(jobs, "save_project", lambda project, path: path.write_text("{}"))
    runner.start(antenna_project(), output)
    wait_for_job(runner)
    assert len(errors) == 1 and errors[0]
    assert output.read_bytes() == b"previous result"
    assert list(tmp_path.iterdir()) == [output]


@pytest.mark.gmsh
def test_archive_created_during_solve_is_not_overwritten(runner, tmp_path):
    output = tmp_path / "concurrent.h5"
    errors = []
    runner.failed.connect(errors.append)
    runner.start(antenna_project(), output)
    output.write_bytes(b"written by another job")
    wait_for_job(runner)
    assert len(errors) == 1 and "Output changed" in errors[0]
    assert output.read_bytes() == b"written by another job"
    assert list(tmp_path.iterdir()) == [output]
