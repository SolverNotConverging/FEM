"""Automatic selection and explicit backend behavior."""
import numpy as np
import pytest

from scipy.sparse import diags, eye
from fem.common import _pardiso, gpu
from fem.common.linalg import resolve_backend, resolve_eigen_backend, generalized_eigenpairs
from fem.common.errors import ConfigurationError

pytestmark = pytest.mark.usefixtures("x86_runtime")

_REAL_IS_AVAILABLE = gpu.is_available

@pytest.mark.parametrize("has_cuda, has_pardiso, expected", [
    (True, True, "hybrid"), (False, True, "pardiso"), (False, False, "cpu"),
])
def test_auto_selects_runtime(monkeypatch, has_cuda, has_pardiso, expected):
    monkeypatch.setattr(gpu, "is_available", lambda: has_cuda)
    monkeypatch.setattr(_pardiso, "is_available", lambda: has_pardiso)
    if expected != "cpu":
        assert resolve_backend() == expected
    else:
        with pytest.warns(RuntimeWarning, match="falling back to CPU"):
            assert resolve_backend() == expected

@pytest.mark.parametrize("has_pardiso, expected", [(True, "pardiso"), (False, "cpu")])
def test_explicit_cpu_does_not_probe_cuda(monkeypatch, has_pardiso, expected):
    def unexpected():
        raise AssertionError("CPU must not probe CUDA")
    monkeypatch.setattr(gpu, "require_available", unexpected)
    monkeypatch.setattr(gpu, "is_available", unexpected)
    monkeypatch.setattr(_pardiso, "is_available", lambda: has_pardiso)
    assert resolve_backend("cpu") == expected


def test_explicit_gpu_falls_back_to_scipy(monkeypatch):
    def missing():
        raise ImportError("cuDSS unavailable")
    monkeypatch.setattr(gpu, "require_available", missing)
    with pytest.warns(RuntimeWarning, match="backend='gpu'.*cuDSS unavailable"):
        assert resolve_backend("gpu") == "cpu"


@pytest.mark.parametrize("backend", ["cuda", "python", "cython", None, "GPU"])
def test_removed_backend_names(backend):
    with pytest.raises(ConfigurationError):
        resolve_backend(backend)

def test_unavailable_runtime_falls_back_to_scipy(monkeypatch):
    def missing(*args):
        raise ImportError("cuDSS unavailable")
    monkeypatch.setattr(gpu, "solve_sparse", missing)
    monkeypatch.setattr(_pardiso, "is_available", lambda: False)
    monkeypatch.setattr(gpu, "is_available", _REAL_IS_AVAILABLE)
    assert not gpu.is_available()
    with pytest.warns(RuntimeWarning, match="falling back to CPU"):
        values, vectors, method = generalized_eigenpairs(
            diags(np.arange(1., 21.)), eye(20), target=3.1, count=2)
    assert method == "sparse-shift-invert"
    np.testing.assert_allclose(np.sort(values.real), [3., 4.], atol=1e-9)


def test_auto_does_not_hide_numerical_failure(monkeypatch):
    from contextlib import contextmanager
    monkeypatch.setattr(gpu, "is_available", lambda: True)
    from fem.common import _gpu_resident_arnoldi as resident
    monkeypatch.setattr(resident, "probe_resident_available", lambda: None)
    from fem.common import _gpu_arnoldi as hybrid
    monkeypatch.setattr(hybrid, "probe_hybrid_available", lambda: None)
    @contextmanager
    def failed_factorization(*args):
        raise RuntimeError("Numerical factorization failed")
        yield
    monkeypatch.setattr(gpu, "generalized_operator", failed_factorization)
    with pytest.raises(RuntimeError, match="Numerical factorization failed"):
        generalized_eigenpairs(diags(np.arange(1., 21.)), eye(20), target=3.1, count=2)


@pytest.mark.parametrize('failure', ['CUDA geev unavailable', 'CUDA SVD unavailable', 'NVRTC compilation failed'])
def test_missing_resident_step_uses_hybrid_for_auto_and_falls_back_for_gpu(monkeypatch, failure):
    from fem.common import _gpu_resident_arnoldi as resident
    monkeypatch.setattr(gpu, 'is_available', lambda: True)
    monkeypatch.setattr(gpu, 'require_available', lambda: None)
    def unavailable():
        raise RuntimeError(failure)
    monkeypatch.setattr(resident, 'probe_resident_available', unavailable)
    from fem.common import _gpu_arnoldi as hybrid
    monkeypatch.setattr(hybrid, 'probe_hybrid_available', lambda: None)
    assert resolve_eigen_backend('auto') == 'hybrid'
    with pytest.warns(RuntimeWarning, match=failure):
        assert resolve_eigen_backend('gpu') == 'cpu'


def test_unsupported_cuda_geev_key_uses_hybrid_for_auto_and_falls_back_for_gpu(monkeypatch):
    import sys
    from types import SimpleNamespace
    from fem.common import _gpu_arnoldi as arnoldi
    def unavailable(name):
        raise KeyError(name)
    monkeypatch.setitem(sys.modules, 'cupy', SimpleNamespace(linalg=SimpleNamespace(eigvals=object())))
    monkeypatch.setitem(sys.modules, 'cupyx.cusolver', SimpleNamespace(check_availability=unavailable))
    monkeypatch.setattr(gpu, 'is_available', lambda: True)
    monkeypatch.setattr(gpu, 'require_available', lambda: None)
    monkeypatch.setattr(arnoldi, 'probe_hybrid_available', lambda: None)
    assert resolve_eigen_backend('auto') == 'hybrid'
    with pytest.warns(RuntimeWarning, match='CUDA geev'):
        assert resolve_eigen_backend('gpu') == 'cpu'


def test_resident_numerical_failure_does_not_retry_hybrid(monkeypatch):
    import sys
    from types import SimpleNamespace
    from fem.common import _gpu_arnoldi as arnoldi, _gpu_resident_arnoldi as resident
    from fem.common.errors import SolverError
    monkeypatch.setitem(sys.modules, 'cupy', SimpleNamespace())
    def fail(*args):
        raise SolverError('CUDA numerical failure')
    def forbidden(*args):
        pytest.fail('Numerical failures must not retry with the hybrid implementation')
    monkeypatch.setattr(resident, 'iterate_device', fail)
    monkeypatch.setattr(arnoldi, 'iterate_hybrid', forbidden)
    with pytest.raises(SolverError, match='CUDA numerical failure'):
        arnoldi.iterate(None, 0, 0, 1, 1e-8, None, None, 0)


def test_direct_gpu_does_not_require_eigenvalue_libraries(monkeypatch):
    from fem.common import _gpu_resident_arnoldi as resident
    monkeypatch.setattr(gpu, 'require_available', lambda: None)
    def forbidden():
        pytest.fail('Direct solves must not require CUDA geev/SVD')
    monkeypatch.setattr(resident, 'probe_resident_available', forbidden)
    assert resolve_backend('gpu') == 'gpu'


@pytest.mark.parametrize("sm", [60, 61, 70, 72, 75, 80, 86, 89, 90])
def test_cuda12_architecture_policy(sm):
    gpu._check_architecture(sm, 12090)


@pytest.mark.parametrize("sm", [75, 80, 86, 89, 90, 100, 120])
def test_cuda13_architecture_policy(sm):
    gpu._check_architecture(sm, 13030)


@pytest.mark.parametrize("sm", [60, 61, 70, 72])
def test_pascal_volta_require_cuda12(sm):
    with pytest.raises(RuntimeError, match="cuda12"):
        gpu._check_architecture(sm, 13000)


@pytest.mark.parametrize("runtime", [12090, 13030])
def test_maxwell_is_below_cudss_minimum(runtime):
    with pytest.raises(RuntimeError, match="Pascal"):
        gpu._check_architecture(52, runtime)
