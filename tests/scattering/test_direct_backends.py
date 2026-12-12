"""Selection and complex-field agreement for scattering's direct solvers."""

from contextlib import nullcontext

import numpy as np
import pytest

from scipy.sparse.linalg import spsolve

import fem
from fem.common import _pardiso, gpu

pytestmark = pytest.mark.usefixtures("x86_runtime")


@pytest.fixture
def copper_cylinder():
    extent = (-.06, .06)
    solver = fem.ScatteringSolver2D(frequency=3e9, x_range=extent, y_range=extent)
    solver.add_geometry(shape=fem.shapes.Circle(center=(0, 0), radius=.015),
                        material=fem.materials.copper)
    solver.mesh(max_element_size=.025, element_order=1)
    return solver


@pytest.mark.parametrize(("backend", "has_cuda", "has_pardiso", "method", "expected_calls"), [
    ("auto", True, True, "cudss-direct", ["probe CUDA", "solve CUDA"]),
    ("auto", False, True, "pardiso-direct", ["probe CUDA", "probe PARDISO", "solve PARDISO"]),
    ("auto", False, False, "scipy-direct", ["probe CUDA", "probe PARDISO"]),
    ("cpu", True, True, "pardiso-direct", ["probe PARDISO", "solve PARDISO"]),
    ("cpu", True, False, "scipy-direct", ["probe PARDISO"]),
])
def test_scattering_direct_priority(monkeypatch, copper_cylinder, backend, has_cuda,
                                    has_pardiso, method, expected_calls):
    from fem.common.backend_policy import Workload
    # Exercise availability ordering once size and memory checks pass.
    monkeypatch.setattr(Workload, "prefer_host", lambda work: False)
    monkeypatch.setattr(Workload, "fits_device", lambda work: True)
    calls = []

    def probe_cuda():
        calls.append("probe CUDA")
        return has_cuda

    def probe_pardiso():
        calls.append("probe PARDISO")
        return has_pardiso

    def solve_cuda(matrix, rhs):
        calls.append("solve CUDA")
        return spsolve(matrix.tocsc(), rhs)

    def solve_pardiso(matrix, rhs):
        calls.append("solve PARDISO")
        assert matrix.dtype == np.complex128 and np.any(matrix.data.imag)
        return spsolve(matrix.tocsc(), rhs)

    monkeypatch.setattr(gpu, "is_available", probe_cuda)
    monkeypatch.setattr(gpu, "solve_sparse", solve_cuda)
    monkeypatch.setattr(_pardiso, "is_available", probe_pardiso)
    monkeypatch.setattr(_pardiso, "solve_sparse", solve_pardiso)
    warning = (pytest.warns(RuntimeWarning, match="falling back to CPU")
               if backend == "auto" and method == "scipy-direct" else nullcontext())
    with warning:
        result = copper_cylinder.solve(backend=backend, max_refinements=0)
    assert result.solve_info["method"] == method
    assert calls == expected_calls
    assert bool(result.solve_info["fallback_reason"]) == (backend == "auto" and not has_cuda)


@pytest.mark.parametrize("backend", ["cpu", "auto"])
def test_scattering_pardiso_matches_scipy(monkeypatch, copper_cylinder, backend):
    from fem.common.backend_policy import Workload
    monkeypatch.setattr(Workload, "prefer_host", lambda work: False)
    if not _pardiso.is_available():
        pytest.skip("Optional oneMKL PARDISO runtime is unavailable")
    monkeypatch.setattr(gpu, "is_available", lambda: False)
    with monkeypatch.context() as baseline:
        baseline.setattr(_pardiso, "is_available", lambda: False)
        reference = copper_cylinder.solve(backend="cpu", max_refinements=0)
    assert reference.solve_info["method"] == "scipy-direct"
    accelerated = copper_cylinder.solve(backend=backend, max_refinements=0)
    assert accelerated.solve_info["backend"] == "pardiso"
    assert accelerated.solve_info["method"] == "pardiso-direct"
    np.testing.assert_allclose(accelerated.scattered, reference.scattered, rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(accelerated.radar_cross_section(-reference.direction),
                               reference.radar_cross_section(-reference.direction), rtol=1e-7)
