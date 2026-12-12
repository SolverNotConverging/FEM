"""Physical poles, Bloch constraints, loss sign and archive contracts."""

import os

import h5py
import numpy as np
import pytest

import fem
from fem.common import linalg
from fem.common.viewer import _Source


@pytest.mark.parametrize("dimension", [2, 3])
def test_lossy_cavity_and_lifecycle(dimension, tmp_path, capsys):
    index = 1.5 - 0.015j
    medium = fem.Material(name="dielectric", epsilon=index**2)
    options = dict(x_range=0.10, z_range=0.08, background_material=medium)
    solver = (
        fem.EigenfrequencySolver2D(**options, polarization="TE")
        if dimension == 2
        else fem.EigenfrequencySolver3D(**options, y_range=0.04)
    )
    solver.mesh(max_element_size=0.025, element_order=2)
    result = solver.solve(num_modes=1, backend="cpu")
    output = capsys.readouterr().err
    assert (
        f"EigenfrequencySolver{dimension}D  {dimension}D  backend={result.solve_info['backend']}"
        in output
    )
    assert f"elements={solver.mesh_data.mesh.nelements}  field_dofs=" in output
    assert "free_field_dofs=" in output and "requested_modes=1" in output
    assert "mode=0" in output and "Q=50" in output and "residual=" in output
    assert "Bloch sweep" not in output
    exact = fem.C_0 / (2 * index) * np.hypot(1 / 0.10, 1 / 0.08)
    mode = result[0]
    assert mode.frequency == pytest.approx(exact, rel=0.012)
    assert mode.quality_factor == pytest.approx(50.0)
    assert mode.residual < 1e-7
    assert _Source(result).info(result, 0).startswith("f =")
    path = result.save(tmp_path / "cavity.h5")
    loaded = fem.load(path)
    assert loaded.frequencies == pytest.approx(result.frequencies)
    assert loaded[0].fields.metadata["field_representation"] == "physical"
    for component in mode.fields.components:
        np.testing.assert_array_equal(
            loaded[0].fields.component(component), mode.fields.component(component)
        )
    solver.set_boundary(material=fem.materials.PMC)
    assert solver.result is None and solver.mesh_data is None
    with h5py.File(path, "a") as handle:
        del handle["cases/0/modes/0/field"]
    with pytest.raises(fem.PersistenceError):
        fem.load(path)


@pytest.mark.parametrize("order", [1, 2])
def test_vector_bloch_phases(order):
    solver = fem.EigenfrequencySolver3D(
        x_range=1, y_range=1, z_range=1, periodic_axes=("z", "x", "y")
    )
    solver.mesh(max_element_size=0.32, element_order=order)
    point = np.array([0.11, 0.17, 0.23])
    result = solver.solve(
        phase_rad=dict(zip(solver.periodic_axes, 2 * np.pi * point, strict=True)),
        num_modes=2,
        backend="cpu",
    )
    np.testing.assert_allclose(result.frequencies / fem.C_0, np.linalg.norm(point), rtol=0.025)
    assert result.kpoint == pytest.approx(point)


def test_rod_crystal_gap_and_sweep_archive(tmp_path, capsys):
    solver = fem.EigenfrequencySolver2D(
        x_range=(-0.5, 0.5), z_range=(-0.5, 0.5), periodic_axes=("x", "z"), polarization="TE"
    )
    solver.add_circle(center=(0, 0), radius=0.2, material=fem.Material(name="rod", epsilon=12))
    solver.mesh(max_element_size=0.11, element_order=2)
    points = [(0, 0), (0.5, 0), (0.5, 0.5), (0.2, 0.11)]
    result = solver.sweep(kpoints=points, num_modes=2, backend="cpu")
    output = capsys.readouterr().err
    assert "Bloch sweep" in output and "4/4" in output and "k=(0.2, 0.11)" in output
    assert "wavevectors=4  modes_per_wavevector=2" in output
    assert result[0][0].frequency == 0
    (gap,) = result.sampled_gaps()
    assert gap.lower_frequency / fem.C_0 == pytest.approx(0.2826, abs=0.006)
    assert gap.upper_frequency / fem.C_0 == pytest.approx(0.4193, abs=0.006)
    assert gap.lower_kpoint == (0.5, 0.5) and gap.upper_kpoint == (0.5, 0)
    loaded = fem.load(result.save(tmp_path / "bands.h5"))
    assert loaded.sampled_gaps() == result.sampled_gaps()
    view = loaded.show(block=False)
    try:
        assert view._component.currentText() == "Band diagram"
        axes = view._canvas.figure.axes[0]
        assert len(axes.lines) == 2
        np.testing.assert_array_equal(axes.lines[0].get_ydata(), result.frequencies[:, 0].real)
        (span,) = axes.patches
        limits = span.get_path().transformed(span.get_transform() - axes.transData).get_extents()
        np.testing.assert_allclose(
            [limits.ymin, limits.ymax], [gap.lower_frequency, gap.upper_frequency]
        )
        assert "Bands 1–2" in axes.get_legend().get_texts()[0].get_text()
        assert not view._case.isEnabled() and not view._mode.isEnabled()
        view._component.setCurrentText("E")
        view._case.setCurrentIndex(1)
        assert view._case.isEnabled() and view._mode.isEnabled() and view._plotter is not None
        view._component.setCurrentText("Band diagram")
        assert view._canvas is not None and not view._status.currentMessage()
    finally:
        view._window.close()
    assert _Source(loaded).case_labels()[1].startswith("k =")
    assert solver.mesh_data is not None
    with pytest.raises(fem.ConfigurationError):
        solver.solve(phase_rad={"y": 1}, backend="cpu")


@pytest.mark.parametrize("budget", [0, 3])
def test_sweep_refines_only_at_first_wavevector(budget, monkeypatch):
    solver = fem.EigenfrequencySolver2D(
        x_range=1, z_range=1, periodic_axes=("x",), polarization="TE"
    )
    solver.mesh(max_element_size=0.35)
    initial_mesh = solver.mesh_data
    solves = []
    solve_once = solver._solve_once

    def record_solve(phase, *args):
        solves.append((phase[0] / (2 * np.pi), solver.mesh_data))
        return solve_once(phase, *args)

    monkeypatch.setattr(solver, "_solve_once", record_solve)
    points = [0.25, 0.0, 0.5]
    result = solver.sweep(
        kpoints=np.array(points)[:, None], num_modes=1, backend="cpu", max_refinements=budget
    )
    if budget:
        kpoint, mesh = solves.pop(0)
        assert kpoint == pytest.approx(points[0]) and mesh is initial_mesh
        assert solver.mesh_data is not initial_mesh
        assert isinstance(result[0].solve_info["mesh_converged"], bool)
    else:
        assert solver.mesh_data is initial_mesh
        assert result[0].solve_info["mesh_converged"] is None
    assert [kpoint for kpoint, _ in solves] == pytest.approx(points)
    assert all(mesh is solver.mesh_data for _, mesh in solves)
    assert [case.kpoint[0] for case in result] == pytest.approx(points)
    assert all(case.solve_info["mesh_refinements"] == min(budget, 1) for case in result)
    assert all(case.solve_info["mesh_converged"] is None for case in list(result)[1:])


def test_lossy_sweep_plots_sampled_poles():
    solver = fem.EigenfrequencySolver2D(
        x_range=1,
        z_range=1,
        periodic_axes=("z",),
        polarization="TE",
        background_material=fem.Material(name="lossy", epsilon=2 - 0.02j),
    )
    sweep = solver.sweep(kpoints=[(0.1,), (0.2,)], num_modes=2, backend="cpu")
    axes = sweep.plot_dispersion().axes[0]
    assert axes.get_title() == "Sampled resonances"
    assert len(axes.lines) == 2 and not axes.patches
    assert all(line.get_linestyle() == "None" for line in axes.lines)


def slab(index, dimension=2):
    options = dict(x_range=0.025, z_range=(-0.31, 0.31))
    if dimension == 2:
        solver = fem.EigenfrequencySolver2D(**options, periodic_axes=("x",), polarization="TE")
        solver.add_rectangle(
            x_range=(0, 0.025),
            z_range=(-0.05, 0.05),
            material=fem.Material(name="slab", epsilon=index**2),
        )
    else:
        solver = fem.EigenfrequencySolver3D(**options, y_range=0.025, periodic_axes=("x", "y"))
        solver.add_box(
            x_range=(0, 0.025),
            y_range=(0, 0.025),
            z_range=(-0.05, 0.05),
            material=fem.Material(name="slab", epsilon=index**2),
        )
    solver.add_pml(direction="z", thickness=0.18)
    solver.mesh(max_element_size=0.012 if dimension == 2 else 0.025, element_order=2)
    return solver


@pytest.mark.parametrize("index, dimension", [(3.0, 2), (3.0 - 0.03j, 2), (3.0 - 0.03j, 3)])
def test_slab_radiation_and_absorption(index, dimension):
    solver = slab(index, dimension)
    mode = solver.solve(num_modes=1, target_frequency=500e6, backend="cpu")[0]
    exact = fem.C_0 / (2 * index * 0.1) * (1 + 1j * np.log((index + 1) / (index - 1)) / np.pi)
    assert mode.frequency.real == pytest.approx(exact.real, rel=0.005)
    assert mode.frequency.imag == pytest.approx(exact.imag, rel=0.005)
    assert mode.pml_frequency_change is not None
    assert abs(mode.pml_frequency_change.imag) < 0.01 * exact.imag
    assert mode.quality_factor == pytest.approx(exact.real / (2 * exact.imag), rel=0.005)


@pytest.mark.skipif(os.environ.get("FEM_TEST_CUDA") != "1", reason="optional CUDA hardware")
@pytest.mark.parametrize("backend", ["gpu", "hybrid"])
def test_cuda_matches_complex_slab(backend):
    solver = slab(3.0 - 0.03j)
    result = solver.solve(num_modes=1, target_frequency=500e6, backend=backend)
    assert result.solve_info["method"].startswith("cudss")
    cpu = solver.solve(num_modes=1, target_frequency=500e6, backend="cpu")
    assert result[0].frequency == pytest.approx(cpu[0].frequency, rel=1e-7)


def test_scipy_fallback_and_validation(monkeypatch):
    monkeypatch.setattr("fem.common._pardiso.is_available", lambda: False)
    s = fem.EigenfrequencySolver2D(
        x_range=0.1, z_range=0.1, polarization="TE", periodic_axes=("x",)
    )
    with pytest.raises(fem.ConfigurationError):
        s.add_pml(direction="x", thickness=0.01)
    with pytest.raises(fem.ConfigurationError):
        s.add_pml(direction="z", thickness=0.06)
    for kpoint in ([0, 0], [complex(1, 1)], [np.nan]):
        with pytest.raises(fem.ConfigurationError):
            s.solve(kpoint=kpoint)
    assert linalg.resolve_eigen_backend("cpu") == "cpu"
    result = s.solve(backend="cpu", num_modes=1, max_refinements=1)
    assert result.solve_info["method"] == "sparse-shift-invert"
    assert result.solve_info["mesh_refinements"] == 1


@pytest.mark.skipif(
    os.environ.get("FEM_TEST_SPARTA") != "1", reason="optional native SPARTA hardware"
)
@pytest.mark.parametrize("backend,method", [("cpu", "sparta-cpu"), ("gpu", "sparta-metal")])
def test_sparta_complex_slab(backend, method):
    solver = slab(3.0 - 0.03j)
    modes = solver.solve(num_modes=1, target_frequency=500e6, backend=backend)
    assert modes.solve_info["method"] == method + "-shift-invert"
    assert modes[0].frequency.real == pytest.approx(497.309405e6, rel=0.005)
    assert modes[0].frequency.imag == pytest.approx(115.201158e6, rel=0.005)


def test_tm_diagonal_magnetic_and_dielectric_loss():
    # PMC fixes Hy on the x-z boundary. Its two derivatives use orthogonal
    # entries of inverse epsilon, and its mass uses mu_yy.
    eps_x, eps_z, mu_y = 2 - 0.03j, 3 - 0.08j, 1.2 - 0.02j
    medium = fem.Material(name="anisotropic", epsilon=(eps_x, 1, eps_z), mu=(1, mu_y, 1))
    solver = fem.EigenfrequencySolver2D(
        x_range=0.1,
        z_range=0.08,
        polarization="TM",
        boundary=fem.materials.PMC,
        background_material=medium,
    )
    solver.mesh(max_element_size=0.015, element_order=2)
    mode = solver.solve(num_modes=1, backend="cpu")[0]
    exact = fem.C_0 / 2 * np.sqrt((1 / (0.1**2 * eps_z) + 1 / (0.08**2 * eps_x)) / mu_y)
    assert mode.frequency.real == pytest.approx(exact.real, rel=0.002)
    assert mode.frequency.imag == pytest.approx(exact.imag, rel=0.002)
