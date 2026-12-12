"""Check both sides of cutoff with physical and numerical reference values."""

import os

import numpy as np
import pytest

import fem


@pytest.mark.parametrize("ratio", [0.99999, 1.00001])
@pytest.mark.parametrize(
    "backend,dense_limit", [("cpu", 450), ("scipy", 4), ("hybrid", 450), ("gpu", 450)]
)
def test_pec_cutoff_branch(ratio, backend, dense_limit):
    if backend in ("hybrid", "gpu") and os.getenv("FEM_TEST_CUDA") != "1":
        pytest.skip("optional CUDA hardware")
    expected = np.sqrt(complex(1 - ratio**-2)).conjugate()
    solver = fem.ModeSolver1D(frequency=fem.C_0 * ratio / 2, x_range=1)
    solver.mesh(resolution=96, element_order=2)
    result = solver.solve(
        num_modes=1,
        neff_guess=expected,
        backend=backend,
        max_refinements=0,
        dense_limit=dense_limit,
    )
    assert result[0].neff == pytest.approx(expected, rel=1e-3)
    assert result[0].residual < result.solve_info["residual_tolerance"]
    assert result.solve_info["mode_diagnostics"][0]["backward_error"] < 2e-15
    assert result.solve_info["requested_backend"] == backend
    if backend == "cpu":
        assert set(result.solve_info["methods"].values()) == {"dense-generalized"}
    if backend == "scipy":
        assert set(result.solve_info["methods"].values()) == {"sparse-shift-invert"}
    if backend in ("hybrid", "gpu"):
        assert result.solve_info["backend"] == backend
        assert all(name.startswith("cudss") for name in result.solve_info["methods"].values())


def test_explicit_pardiso_respects_requested_factorizer():
    from fem.common import _pardiso

    if not _pardiso.is_available():
        pytest.skip("optional PARDISO")
    solver = fem.ModeSolver1D(frequency=fem.C_0, x_range=1)
    solver.mesh(resolution=32, element_order=2)
    result = solver.solve(num_modes=1, neff_guess=0.86, backend="pardiso", max_refinements=0)
    assert result.solve_info["requested_backend"] == result.solve_info["backend"] == "pardiso"
    assert set(result.solve_info["methods"].values()) == {"pardiso-shift-invert"}


def test_rejected_guide_cutoff_branch_raises(monkeypatch):
    solver = fem.ModeSolver1D(frequency=fem.C_0 * 1.00001 / 2, x_range=1)
    solver.mesh(resolution=48, element_order=2)
    original = solver._eigenpairs

    def corrupt(*args):
        values, vectors, method = original(*args)
        vectors[0, np.argmin(abs(values))] += 0.2
        return values, vectors, method

    monkeypatch.setattr(solver, "_eigenpairs", corrupt)
    with pytest.raises(fem.SolverError, match="Unresolved"):
        solver.solve(num_modes=1, neff_guess=0.0045, backend="cpu", max_refinements=0)
