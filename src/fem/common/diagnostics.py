"""Read-only solve reports and checks on the original driven equations."""
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np
from scipy.sparse.linalg import norm as sparse_norm

from .errors import SolverError


def _freeze(value):
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(map(_freeze, value))
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            return _freeze(value.tolist())
        return np.frombuffer(value.tobytes(), dtype=value.dtype).reshape(value.shape)
    return value


@dataclass(frozen=True, slots=True, eq=False, repr=False)
class SolveInfo(Mapping[str, Any]):
    """Snapshot of the execution method, convergence checks and family diagnostics."""

    _values: Mapping[str, Any]

    def __init__(self, values: Mapping[str, Any]):
        data = dict(values)
        history = data.get("adaptive_history")
        if history:
            data.setdefault("stopping_reason", history[-1].get("status"))
        if "backend" in data:
            backend = str(data["backend"])
            data["backend"] = backend
            data.setdefault("device", {"gpu": "cuda", "hybrid": "cuda",
                                       "sparta-metal": "metal"}.get(backend, "cpu"))
            data.setdefault("precision", "complex128")
            method = data.get("method", data.get("eigensolver"))
            methods = set(data.get("methods", {}).values()) if data.get("methods") else {method}
            if methods and all(str(item).startswith("dense") for item in methods):
                data.update(device="cpu", factorizer="lapack")
            elif method in ("prescribed", "zero-load"):
                data.update(device="cpu", factorizer=None)
            else:
                data.setdefault("factorizer", {"cpu": "superlu", "gpu": "cudss",
                                               "hybrid": "cudss"}.get(backend, backend))
            requested = data.get("requested_backend")
            if requested is not None:
                reason = ("automatic workload and availability checks" if requested == "auto"
                          else "requested CPU preference" if requested == "cpu"
                          else "explicit backend")
                data.setdefault("selection_reason", reason)
        object.__setattr__(self, "_values", _freeze(data))

    def __getitem__(self, name: str) -> Any:
        return self._values[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def __repr__(self) -> str:
        return f"SolveInfo({dict(self)!r})"


def check_linear_solution(matrix, solution, rhs, *, tolerance=1e-9):
    """Check the normwise backward error for each column before field recovery."""
    x, b = np.asarray(solution), np.asarray(rhs)
    if x.shape != b.shape or x.ndim not in (1, 2) or not np.isfinite(x).all():
        raise SolverError("Linear solve returned nonfinite coefficients or an invalid shape.")
    if x.ndim == 1:
        x, b = x[:, None], b[:, None]
    residual = np.linalg.norm(matrix @ x - b, axis=0)
    scale = sparse_norm(matrix) * np.linalg.norm(x, axis=0) + np.linalg.norm(b, axis=0)
    # The exact all-zero equation and solution have zero backward error.
    errors = residual / np.where(scale == 0, 1., scale)
    bad = np.flatnonzero(~np.isfinite(errors) | ~np.isfinite(scale) | (errors > tolerance))
    if bad.size:
        j = bad[0]
        raise SolverError(f"Linear solve backward error {errors[j]:.3e} for column {j} exceeds {tolerance:g}.")
    return tuple(map(float, errors))
