"""Regression checks for the shared offscreen viewer and numerical inspection."""
from threading import Event

import numpy as np
import pytest

import fem
from fem.common._view_model import _Source, cell_materials
from fem.common._view_patterns import AngularCache
from fem.common._view_probe import Samples, field_samples
from fem.common.viewer import ResultViewer


def _network(frequency, degrees):
    return fem.AntennaResult(
        frequency=frequency, channels=(("P", 1),), incident=np.ones(1),
        modal_s_parameters={("P", 1): np.array([0.1 * np.exp(1j * np.deg2rad(degrees))])},
        huygens=None, radiated_power=0, _mesh_snapshot=None, electric_field=None,
        port_modes={}, current_facets=None, surface_current=None,
        accepted_power=0, metadata={},
    )


def test_network_phase_keeps_frequency_zoom_but_rescales_y():
    sweep = fem.AntennaSweep((_network(1e9, 90), _network(2e9, 135)))
    view = ResultViewer(sweep)
    try:
        assert view._component.currentText() == "Frequency sweep"
        assert not view._probe.isEnabled()
        ax = view._canvas.figure.axes[0]
        ax.set_xlim(1.1, 1.65)
        ax.set_ylim(-21., -19.)
        view._quantity.setCurrentText("phase")
        phase = view._canvas.figure.axes[0]
        assert phase.get_xlim() == pytest.approx((1.1, 1.65))
        np.testing.assert_allclose(phase.lines[0].get_ydata(), [90, 135])
        low, high = phase.get_ylim()
        assert low < 90 < 135 < high
        phase.set_xlim(1.2, 1.85)
        view._quantity.setCurrentText("dB")
        db = view._canvas.figure.axes[0]
        assert db.get_xlim() == pytest.approx((1.2, 1.85))
        assert db.get_ylim() == pytest.approx((-21., -19.))
    finally:
        view._clear_body()
        view._window.close()


def test_antenna_power_summary_and_face_losses():
    case = _network(3e9, 0)
    source = _Source(case)
    assert "surface loss" not in source.info(case, 0)
    case.metadata.update(surface_loss_w=0.025, face_impedance_losses_w={3: {"z+": 0.012}})
    assert "surface loss 0.025 W" in source.info(case, 0)
    assert "Region 3 · z+ face loss = 0.012 W" in source.details(case, 0)


def test_eigenfrequency_scalar_material_and_diagnostics():
    solver = fem.EigenfrequencySolver2D(x_range=1, z_range=1, polarization="TE")
    solver.add_circle(name="rod", center=(.5, .5), radius=.22, material=fem.Material(epsilon=4.-.2j))
    solver.mesh(max_element_size=.2)
    modes = solver.solve(backend="cpu", num_modes=2, target_frequency=3e8)
    assert "rod (εr=4-0.2j)" in cell_materials(modes.mesh_data)[1]
    view = ResultViewer(modes)
    try:
        view._component.setCurrentText("Ey")
        assert view._probe.isEnabled()
        from fem.common._mesh_display import triangulate
        mesh = modes.mesh_data
        _, _, parent = triangulate(mesh.nodes, mesh.elements, mesh.metadata["geometry"])
        np.testing.assert_array_equal(np.unique(parent), np.arange(len(mesh.elements)))
        expected = modes[0].fields.component("Ey")[parent]
        np.testing.assert_allclose(view._plane.scalars, expected.real)
        assert "TE" in view._info.text()
        assert modes.solve_info["method"] in view._info.text()
        assert "residual" in view._source.details(modes, 0)
        view._phase.setValue(90)
        np.testing.assert_allclose(view._plane.scalars, -expected.imag, atol=1e-10)
    finally:
        view._clear_body()
        view._window.close()


def test_lock_scalar_limits_across_modes():
    from fem.waveguide import SampledFields

    coordinates = (np.arange(4.), np.arange(3.))
    modes = [fem.Mode(neff=1., beta=2., index=i,
                      fields=SampledFields(coordinates, {"Ex": scale * np.ones((3, 4))}))
             for i, scale in enumerate((2., 7.))]
    view = ResultViewer(fem.ModeSet(modes, frequency=1e9))
    try:
        view._component.setCurrentText("Ex")
        assert view._colour_lock.isEnabled()
        view._colour_lock.click()
        view._mode.setValue(1)
        assert view._plane.scalar.mapper.GetScalarRange() == pytest.approx((-2., 2.))
        np.testing.assert_allclose(view._plane.scalars, 7.)
        view._colour_lock.click()
        assert view._plane.scalar.mapper.GetScalarRange() == pytest.approx((-7., 7.))
    finally:
        view._clear_body()
        view._window.close()


def test_probe_periodic_envelope_and_physical_phase(tmp_path):
    solver = fem.PeriodicModeSolver2D(frequency=fem.C_0, x_range=1, z_range=(2., 2.5), polarization="TE")
    solver.mesh(max_element_size=.25, element_order=1)
    result = solver.solve(num_modes=1, neff_guess=.86, backend="cpu", max_refinements=0)
    source = _Source(result)
    samples = field_samples(source, result, 0, "Ey", "real", 90)
    mode = result[0]
    physical = mode.component("Ey") * np.exp(-1j * mode.beta * (mode.fields.z - 2.))
    np.testing.assert_allclose(samples.values, -physical.imag, atol=1e-10)
    assert "physical" in samples.label
    assert samples.axes == ("x", "z")
    a, b = samples.points[[0, -1]]
    data = samples.profile(a, b, 7)
    np.testing.assert_allclose(data[[0, -1], -1], -physical.imag[[0, -1]], atol=1e-10)
    np.testing.assert_allclose(data[[0, -1], -2], 0., atol=1e-10)
    path = tmp_path / "profile.csv"
    samples.save(path, data)
    assert "sample z (m)" in path.read_text(encoding="utf-8")
    np.testing.assert_allclose(np.loadtxt(path, delimiter=",", skiprows=1), data)
    view = ResultViewer(result)
    try:
        view._component.setCurrentText("Ey")
        assert "envelope" in view._info.text()
        view._phase.setValue(90)
        np.testing.assert_allclose(view._plane.scalars, samples.values)
        assert view._physical.isChecked()
        view._physical.click()
        np.testing.assert_allclose(view._plane.scalars, mode.component("Ey").real)
    finally:
        view._clear_body()
        view._window.close()


def test_inspector_reports_true_sample_position_and_offset():
    samples = Samples(("x",), np.array([[0.], [1.]]), np.array([5., 7.]), "Potential (V)")
    np.testing.assert_allclose(samples.profile([.9]), [[0., .9, 1., .1, 7.]])
    with pytest.raises(ValueError):
        samples.profile([np.nan])


def test_cancelling_angular_work_cannot_overwrite_newer_data():
    import time

    entered, release = Event(), Event()

    class Case:
        dimension = 2

        def __init__(self, value):
            self.value = value
            self.calls = 0

        def radar_cross_section(self, directions):
            self.calls += 1
            entered.set()
            assert release.wait(5)
            return np.full(len(directions), self.value)

    cache = AngularCache()
    old, current = Case(1.), Case(2.)
    try:
        assert cache.request(old) is None
        assert entered.wait(5)
        assert cache.request(current) is None
        release.set()
        end = time.monotonic() + 5
        while not cache.ready and time.monotonic() < end:
            time.sleep(.005)
        values = cache.request(current)
        np.testing.assert_allclose(values, 2.)
        assert old.calls == 1
        assert cache.request(current) is values
    finally:
        release.set()
        cache.close()


def test_missing_viewer_extra_explains_install(monkeypatch):
    import importlib.util

    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    with pytest.raises(ImportError, match=r"electromagnetics-fem\[viewer\]"):
        ResultViewer(_network(1e9, 90))


def test_solved_and_archived_sweep_export_same_displayed_cut(tmp_path, monkeypatch):
    """Drive the public entry points and actual controls without a native file chooser."""
    from PySide6.QtWidgets import QDialog, QFileDialog, QPlainTextEdit, QPushButton

    solver = fem.EigenfrequencySolver2D(
        x_range=1, z_range=1, periodic_axes=("x", "z"), polarization="TE"
    )
    solver.mesh(max_element_size=.2, element_order=1)
    sweep = solver.sweep(kpoints=[(.1, .1), (.2, .1)], num_modes=2, backend="cpu")
    archive = sweep.save(tmp_path / "sweep.h5")
    expected = sweep[1][1].fields.component("Ey").real
    cut = tmp_path / "cut.csv"
    reports = []

    def interact(dialog):
        if dialog.windowTitle() == "Solve details":
            reports.append(dialog.findChild(QPlainTextEdit).toPlainText())
        else:
            buttons = {button.text(): button for button in dialog.findChildren(QPushButton)}
            for action in ("Probe start", "Plot line", "Save CSV…"):
                buttons[action].click()

    monkeypatch.setattr(QDialog, "exec", interact)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(cut), ""))
    outputs = []
    for result in (sweep, archive):
        view = fem.show(result, block=False)
        try:
            view._app.processEvents()
            assert view._component.currentText() == "Band diagram"
            view._component.setCurrentText("Ey")
            view._case.setCurrentIndex(1)
            view._mode.setValue(1)
            view._app.processEvents()
            assert not view._status.currentMessage()
            np.testing.assert_allclose(view._plane.scalars, expected)
            view._details.click()
            view._probe.click()
            outputs.append(np.loadtxt(cut, delimiter=",", skiprows=1))
            cut.unlink()
            view._component.setCurrentText("Band diagram")
            assert not view._status.currentMessage()
        finally:
            view._clear_body()
            view._window.close()
    assert len(reports) == 2 and all("residual" in report for report in reports)
    assert outputs[0].shape == (101, 7)
    np.testing.assert_allclose(outputs[0], outputs[1])
