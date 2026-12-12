"""Common validation and immutable solver settings."""
import numpy as np
import pytest
from scipy.sparse import eye

import fem
from fem.common import _pardiso, _sparta
from fem.common.diagnostics import check_linear_solution


def test_reject_wrong_finite_direct_solution(monkeypatch):
    # Fault injection. This is independent of any specific numerical backend.
    from fem.scattering import solver as scattering

    s = fem.ScatteringSolver2D(frequency=fem.C_0, x_range=(-1, 1), y_range=(-1, 1), pml_layers=2)
    s.add_geometry(
        shape=fem.shapes.Circle(center=(0, 0), radius=0.22), material=fem.Material(epsilon=4)
    )
    s.mesh(max_element_size=0.12, element_order=1)
    calls = []

    def zero_solution(matrix, rhs, *args, **kwargs):
        calls.append(np.linalg.norm(rhs))
        return np.zeros_like(rhs)

    monkeypatch.setattr(scattering, "accelerated_solve", zero_solution)
    monkeypatch.setattr(scattering, "spsolve", zero_solution)
    with pytest.raises(fem.SolverError):
        s.solve(max_refinements=0, backend="cpu")
    assert calls and calls[0] > 0


def test_multiport_residual_checks_inactive_and_bad_columns():
    matrix = eye(4, format="csr")
    rhs = np.column_stack([np.zeros(4), np.ones(4)])
    assert check_linear_solution(matrix, rhs, rhs) == (0., 0.)
    with pytest.raises(fem.SolverError, match="column 1"):
        check_linear_solution(matrix, np.zeros_like(rhs), rhs)


def test_scattering_frequency_cannot_leave_a_stale_solution():
    s = fem.ScatteringSolver2D(frequency=fem.C_0, x_range=(-1, 1), y_range=(-1, 1), pml_layers=2)
    s.mesh(max_element_size=.2, element_order=1)
    solved = s.solve(backend="scipy", max_refinements=0)
    with pytest.raises(fem.ConfigurationError):
        s.frequency = fem.C_0 / 2
    assert s.result is solved
    assert isinstance(solved.solve_info, fem.SolveInfo)
    assert solved.solve_info["requested_backend"] == "scipy"
    assert solved.solve_info["method"] == "zero-load"
    assert solved.solve_info["factorizer"] is None
    with pytest.raises(TypeError):
        solved.solve_info["adaptive_history"][0]["status"] = "changed"


def test_workload_skips_small_cuda_and_honours_strict_choices(monkeypatch):
    from fem.common import gpu, linalg
    from fem.common.backend_policy import Workload

    monkeypatch.setattr(gpu, "is_available", lambda: pytest.fail("unexpected CUDA probe"))
    assert linalg.resolve_eigen_backend("auto", dofs=364, dimension=2) == "cpu"
    assert linalg.resolve_eigen_backend("auto", dense=True) == "cpu"
    monkeypatch.setattr(_pardiso, "is_available", lambda: False)
    with pytest.raises(fem.BackendCapabilityError):
        linalg.resolve_backend("pardiso")
    assert linalg.resolve_backend("scipy") == "cpu"
    work = Workload(8774, 3, modes=1, ncv=96, quadratic=True)
    assert not work.prefer_host()
    assert work.storage_floor() == 16 * 2 * 8774 * 97


def test_rejected_cuda_memory_preflight_is_visible(monkeypatch, x86_runtime):
    from fem.common import linalg
    from fem.common.backend_policy import Workload

    monkeypatch.setattr(linalg, "_probe_cuda", lambda *args: linalg._Backend.HYBRID)
    monkeypatch.setattr(_pardiso, "is_available", lambda: True)
    monkeypatch.setattr(Workload, "fits_device", lambda work: False)
    plan = linalg.eigen_plan("auto", dofs=12000, dimension=3, modes=2)
    assert plan.backend == "pardiso"
    assert "memory" in plan.fallback_reason
    assert linalg.eigen_plan("cuda-hybrid", dofs=12000, dimension=3).fallback_reason is None


def test_eigenfrequency_index_and_rank_survive_reload(tmp_path):
    solver = fem.EigenfrequencySolver2D(x_range=1, z_range=.8, polarization="TE")
    solver.mesh(max_element_size=.2)
    modes = solver.solve(num_modes=2, backend="auto")
    loaded = fem.load(modes.save(tmp_path / "eigen.h5"))
    for result in (modes, loaded):
        assert result.mode(1).index == 1
        assert result[1].rank == 2
        with pytest.raises(IndexError):
            result.mode(-1)
        assert "small system" in result.solve_info["selection_reason"]


def test_capabilities_cache_only_successes_and_distinguish_devices(monkeypatch):
    import sys
    from types import SimpleNamespace
    from fem.common import backend_policy

    device = [0]
    runtime = SimpleNamespace(getDevice=lambda: device[0], runtimeGetVersion=lambda: 13000)
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(cuda=SimpleNamespace(runtime=runtime)))
    calls = []

    @backend_policy.cuda_probe
    def probe():
        calls.append(device[0])
        if len(calls) == 1:
            raise RuntimeError("initial failure")

    with pytest.raises(RuntimeError):
        probe()
    probe()
    probe()
    device[0] = 1
    probe()
    fem.refresh_capabilities()
    probe()
    assert calls == [0, 0, 1, 1]
    fem.refresh_capabilities()


# Bind the real readiness functions at collection, before the session fixture
# hides SPARTA. The numerical routine is stubbed for both platforms.
@pytest.mark.parametrize("module,probe,args", [
    pytest.param(_pardiso, _pardiso.is_available, (), id="pardiso"),
    pytest.param(_sparta, _sparta.is_available, ("sparta-cpu",), id="sparta-cpu"),
])
def test_cpu_capability_retries_and_refresh(module, probe, args, monkeypatch):
    calls = []

    def check(*args):
        calls.append(True)
        return np.array([float(len(calls) > 1)])

    monkeypatch.setattr(module, "solve_sparse", check)
    fem.refresh_capabilities()
    try:
        assert not probe(*args)
        assert probe(*args)
        assert probe(*args)
        assert len(calls) == 2
        fem.refresh_capabilities()
        assert probe(*args)
        assert len(calls) == 3
    finally:
        fem.refresh_capabilities()
