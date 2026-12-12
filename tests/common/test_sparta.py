"""Device selection and numerical checks for optional SPARTA factors."""
from contextlib import nullcontext

import numpy as np
import pytest
from scipy.sparse import csc_matrix

from fem.common import _sparta, gpu, linalg

_real_probe = _sparta.is_available


@pytest.mark.parametrize("resolver", [linalg.resolve_backend, linalg.resolve_eigen_backend])
@pytest.mark.parametrize("request_name,available,expected,probes", [
    ("cpu", {"sparta-cpu"}, "sparta-cpu", ["sparta-cpu"]),
    ("cpu", set(), "cpu", ["sparta-cpu"]),
    ("gpu", {"sparta-metal"}, "sparta-metal", ["sparta-metal"]),
    ("gpu", {"sparta-cpu"}, None, ["sparta-metal"]),
    ("auto", {"sparta-metal"}, "sparta-metal", ["sparta-metal"]),
    ("auto", {"sparta-cpu"}, "sparta-cpu", ["sparta-metal", "sparta-cpu"]),
    ("auto", set(), "cpu", ["sparta-metal", "sparta-cpu"]),
])
def test_apple_selection(monkeypatch, resolver, request_name, available, expected, probes):
    calls = []
    def probe(backend):
        calls.append(backend)
        return backend in available
    monkeypatch.setattr(linalg, "machine", lambda: "arm64")
    monkeypatch.setattr(linalg, "system", lambda: "Darwin")
    monkeypatch.setattr(_sparta, "is_available", probe)
    if expected is None:
        with pytest.raises(linalg.BackendCapabilityError):
            resolver(request_name)
        assert calls == probes
        return
    warning = (pytest.warns(RuntimeWarning) if request_name != "cpu" and expected == "cpu"
               else nullcontext())
    with warning:
        selected = resolver(request_name)
    assert selected == expected
    assert resolver(selected) == selected
    assert calls == probes


def test_linux_arm_cuda_then_sparta_cpu(monkeypatch):
    monkeypatch.setattr(linalg, "machine", lambda: "aarch64")
    monkeypatch.setattr(linalg, "system", lambda: "Linux")
    monkeypatch.setattr(_sparta, "is_available", lambda backend: backend == "sparta-cpu")
    monkeypatch.setattr(gpu, "is_available", lambda: True)
    assert linalg.resolve_backend() == "hybrid"
    monkeypatch.setattr(gpu, "is_available", lambda: False)
    assert linalg.resolve_backend() == "sparta-cpu"


@pytest.mark.parametrize("backend", ["sparta-cpu", "sparta-metal"])
def test_sparta_reuses_unsymmetric_factors(backend):
    if backend == "sparta-metal" and linalg.system() != "Darwin":
        pytest.skip("Metal requires macOS")
    if not _real_probe(backend):
        pytest.skip(f"{backend} unavailable")
    a = csc_matrix([[2., 1j], [1., 4.]])
    rhs = np.array([[1., 3j], [2j, 4.]])
    with _sparta.factorized(a, backend) as solve:
        np.testing.assert_allclose(a @ solve(rhs), rhs, atol=1e-11)
        np.testing.assert_allclose(a @ solve(rhs[:, 0]), rhs[:, 0], atol=1e-11)
