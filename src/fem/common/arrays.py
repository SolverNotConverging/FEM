"""Byte-backed immutable numerical snapshots."""
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray


def readonly(value: ArrayLike, dtype: Any, name: str) -> NDArray[Any]:
    array = np.asarray(value, dtype=dtype)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite values.")
    # Modes on a Bloch sweep can share byte-backed immutable mesh snapshots.
    base = array
    while isinstance(base, np.ndarray):
        base = base.base
    if isinstance(base, bytes) and array.flags.c_contiguous:
        return array
    snapshot = np.ascontiguousarray(array).tobytes()
    return np.frombuffer(snapshot, dtype=np.dtype(dtype)).reshape(array.shape)
