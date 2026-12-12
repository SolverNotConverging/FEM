"""Sampling, zero-based indexing and ownership of CUDA sweep sessions."""
import os

import numpy as np
import pytest

import fem


def periodic_2d():
    s = fem.PeriodicModeSolver2D(frequency=fem.C_0, x_range=1, z_range=0.5, polarization="TE")
    s.mesh(max_element_size=0.25, element_order=1)
    return s


def test_index_round_trip(tmp_path):
    result = periodic_2d().solve(num_modes=1, neff_guess=0.86, backend="cpu", max_refinements=0)
    path = tmp_path / "periodic.h5"
    result.save(path)
    loaded = fem.load(path)
    assert (result[0].index, loaded[0].index) == (0, 0)
    assert result.mode(result[0].index) is result[0]
    assert result[0].rank == loaded[0].rank == 1


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("backend", ["scipy", "cuda-hybrid", "cuda-resident"])
def test_periodic_cell_mean_roundtrip(order, backend, tmp_path):
    if backend.startswith("cuda-") and os.getenv("FEM_TEST_CUDA") != "1":
        pytest.skip("needs CUDA/cuDSS")
    s = fem.PeriodicModeSolver3D(
        frequency=10e9,
        x_range=0.02,
        z_range=0.005,
        y_range=0.01,
        background_material=fem.Material(epsilon=2.25),
    )
    s.mesh(max_element_size=0.006, wavelength_elements=8, element_order=order)
    modes = s.solve(
        num_modes=1, neff_guess=1.3, max_refinements=0, eigensolver="sparse", backend=backend
    )
    mode = modes[0]
    basis = s.system.basis
    actual = np.stack([mode.fields.component(name) for name in ("Ex", "Ey", "Ez")])
    assert mode.fields.metadata["sampling"] == "cell-mean"
    loaded = fem.load(modes.save(tmp_path / "fields.h5"))
    assert loaded[0].fields.metadata["sampling"] == "cell-mean"
    assert loaded.solve_info["gauss_convention"] == "amplitude"
    assert loaded.solve_info["requested_backend"] == backend
    field = np.asarray(basis.interpolate(mode.coefficients))
    expected = (field * basis.dx[None]).sum(axis=2) / basis.dx.sum(axis=1)
    rel_error = np.linalg.norm(actual - expected) / np.linalg.norm(expected)
    assert rel_error < 1e-10


def test_dense_auto_works_on_cuda_host(monkeypatch):
    # Mimic only readiness. Dense QZ itself runs on the CPU.
    from fem.common import gpu, _gpu_arnoldi, linalg

    monkeypatch.setattr(linalg, "machine", lambda: "x86_64")
    monkeypatch.setattr(gpu, "is_available", lambda: True)
    monkeypatch.setattr(_gpu_arnoldi, "probe_hybrid_available", lambda: None)
    modes = periodic_2d().solve(
        num_modes=1,
        neff_guess=0.86,
        backend="auto",
        eigensolver="dense",
        max_refinements=0,
    )
    assert modes[0].metadata["eigensolver"] == "dense-qz"


@pytest.mark.skipif(os.getenv("FEM_TEST_CUDA") != "1", reason="needs CUDA/cuDSS")
@pytest.mark.parametrize("backend", ["hybrid", "gpu"])
def test_cuda_solve_after_adapted_sweep(backend):
    import gc

    s = fem.PeriodicModeSolver3D(
        frequency=10e9,
        x_range=0.02,
        z_range=0.005,
        y_range=0.01,
        background_material=fem.Material(epsilon=2.25),
    )
    s.mesh(max_element_size=0.006, wavelength_elements=8, element_order=1)
    options = dict(num_modes=1, neff_guess=1.3, backend=backend, eigensolver="sparse")
    sweep = s.sweep(
        frequencies=[9.8e9, 9.9e9, 10e9],
        max_refinements=2,
        adaptive_tolerance=10,
        **options,
    )
    assert sweep[2].metadata["backend"] == backend
    gc.collect()
    again = s.solve(max_refinements=0, **options)
    np.testing.assert_allclose(again.neff, sweep[2].neff, rtol=1e-7)


def test_modal_sweep_publishes_only_when_all_points_succeed(monkeypatch):
    solver = periodic_2d()
    options = dict(num_modes=1, neff_guess=.86, max_refinements=0, backend="scipy")
    previous = solver.solve(**options)
    mesh, operators = solver.mesh_data, solver.system
    native = type(solver).solve

    def fail_at_low_frequency(case, **kwargs):
        if case.frequency < solver.frequency:
            raise fem.SolverError("test failure on second case")
        return native(case, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(type(solver), "solve", fail_at_low_frequency)
        with pytest.raises(fem.SolverError, match="test failure on second case"):
            solver.sweep(frequencies=[.98 * solver.frequency, solver.frequency], **options)
    assert solver.result is previous
    assert solver.system is operators and solver.mesh_data is mesh
    second = solver.sweep(frequencies=[.98 * solver.frequency, solver.frequency], **options)
    np.testing.assert_allclose(second[1].neff, previous.neff, rtol=1e-9)
    assert second[-1] is second[1]
