"""Near-null eigenvalues, mesh studies and failure semantics."""

import os

import numpy as np
import pytest

import fem


def vacuum_cell():
    return fem.EigenfrequencySolver2D(
        x_range=1, z_range=1, periodic_axes=("x", "z"), polarization="TE"
    )


@pytest.mark.parametrize("order", [1, 2])
def test_lowest_vacuum_band_around_gamma(order):
    solver = vacuum_cell()
    solver.mesh(max_element_size=0.12, element_order=order)
    points = [-1e-3, -1e-5, -1e-8, 0, 1e-8, 1e-5, 1e-3]
    bands = solver.sweep(kpoints=[(k, 0) for k in points], num_modes=2, backend="scipy")
    np.testing.assert_allclose(bands.frequencies[:, 0] / fem.C_0, np.abs(points), rtol=1e-5)
    report = bands[2].solve_info["mode_diagnostics"][0]
    assert bands[2].solve_info["requested_backend"] == "scipy"
    assert bands[2].solve_info["method"] == "sparse-shift-invert"
    assert report["residual"] < 1e-7
    assert report["backward_error"] < 1e-14
    assert report["action_residual"] > 1e-7
    with pytest.raises(TypeError):
        report["residual"] = 1


@pytest.mark.parametrize("backend", ["cpu", "hybrid", "gpu"])
def test_near_gamma_transverse_pair(backend):
    if backend != "cpu" and os.getenv("FEM_TEST_CUDA") != "1":
        pytest.skip("optional CUDA hardware")
    solver = fem.EigenfrequencySolver3D(
        x_range=1, y_range=1, z_range=1, periodic_axes=("x", "y", "z")
    )
    solver.mesh(max_element_size=0.35, element_order=1)
    result = solver.solve(kpoint=(1e-5, 0, 0), num_modes=2, backend=backend)
    assert result.solve_info["requested_backend"] == backend
    if backend != "cpu":
        assert result.solve_info["backend"] == backend
        assert result.solve_info["method"].startswith("cudss")
    np.testing.assert_allclose(result.frequencies / fem.C_0, 1e-5, rtol=1e-4)
    for report in result.solve_info["mode_diagnostics"]:
        assert report["gauss_residual"] < 1e-7
    samples = [np.stack([m.fields.component(c) for c in ("Ey", "Ez")]).mean(axis=1) for m in result]
    assert abs(np.vdot(*samples)) < 1e-4 * np.prod(np.linalg.norm(samples, axis=1))


def test_rejected_closer_root_cannot_be_replaced(monkeypatch):
    from fem.eigenfrequency import solver as implementation

    original = implementation.generalized_eigenpairs

    def corrupt(*args, **kwargs):
        values, vectors, method = original(*args, **kwargs)
        vectors[0, np.argmin(abs(values - 1))] += 0.2
        return values, vectors, method

    monkeypatch.setattr(implementation, "generalized_eigenpairs", corrupt)
    with pytest.raises(fem.SolverError, match="Unresolved TE branch"):
        vacuum_cell().solve(num_modes=1, kpoint=(1e-5, 0), backend="scipy")


def test_explicit_mesh_settings_survive_refinement_and_edit():
    solver = vacuum_cell()
    solver.mesh(max_element_size=0.2, element_order=2)
    report = solver.solve(num_modes=1, backend="cpu", max_refinements=1).solve_info
    assert report["effective_max_element_size"] == 0.1
    solver.add_circle(center=(0.5, 0.5), radius=0.2, material=fem.Material(epsilon=12))
    edited = solver.solve(num_modes=1, backend="cpu")
    assert edited.solve_info["mesh_settings"] == dict(max_element_size=0.2, element_order=2, geometry_order=2)
    assert edited.solve_info["effective_max_element_size"] == 0.2
    assert edited.mesh_data.info["element_order"] == 2


def test_full_path_mesh_study_flags_homogeneous_zone_edge_split(tmp_path):
    solver = vacuum_cell()
    solver.mesh(max_element_size=0.25, element_order=1)
    result = solver.sweep(
        kpoints=[[0, 0], [0.25, 0], [0.5, 0]],
        num_modes=2,
        backend="cpu",
        max_refinements=1,
        refinement_policy="all",
    )
    assert all(len(r["mesh_frequency_changes"]) == 2 for r in result.solve_info)
    assert all(isinstance(r["mesh_converged"], bool) for r in result.solve_info)
    # A homogeneous vacuum has no actual gap. Exact degeneracy or a small
    # discretization split below the measured uncertainty are both valid.
    for gap in result.sampled_gaps():
        assert gap.mesh_resolved is False
        assert gap.mesh_uncertainty >= gap.upper_frequency - gap.lower_frequency
    restored = fem.load(result.save(tmp_path / "sweep.h5"))
    assert restored.sampled_gaps() == result.sampled_gaps()
    restored.plot_dispersion()
    assert restored.cases.mesh is None
    with pytest.raises(fem.ConfigurationError, match="refinement_policy"):
        solver.sweep(kpoints=[[0, 0]], refinement_policy="unknown")
