"""Typed numeric and string datasets used by the FEM archive codecs."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import h5py
import numpy as np
from numpy.typing import NDArray

from .errors import PersistenceError


_STRING_DTYPE = h5py.string_dtype(encoding="utf-8")
_FILTERS = {
    "compression": "gzip",
    "compression_opts": 4,
    "shuffle": True,
    "fletcher32": True,
}


def text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def scalar_text_attribute(group: h5py.Group, name: str) -> str:
    """Read a scalar HDF5 string attribute without coercing numeric values."""

    if name not in group.attrs:
        raise PersistenceError(f"{group.name} is missing text attribute {name!r}.")
    raw = np.asarray(group.attrs[name])
    if raw.shape != ():
        raise PersistenceError(f"{group.name}/{name} attribute must be scalar text.")
    value = raw.item()
    if not isinstance(value, (str, bytes, np.str_, np.bytes_)):
        raise PersistenceError(f"{group.name}/{name} attribute must use an HDF5 string type.")
    return text(value)


def read_complex(dataset: h5py.Dataset | NDArray[Any]) -> NDArray[np.complex128]:
    raw = np.asarray(dataset[...] if isinstance(dataset, h5py.Dataset) else dataset)
    name = dataset.name if isinstance(dataset, h5py.Dataset) else "selected complex data"
    if raw.dtype.kind == "c" and raw.dtype.itemsize == np.dtype(np.complex128).itemsize:
        result = np.asarray(raw, dtype=np.complex128)
    elif raw.dtype.fields is not None and set(raw.dtype.fields) == {"r", "i"}:
        member_dtypes = [raw.dtype.fields[member][0] for member in ("r", "i")]
        if any(dtype.kind != "f" or dtype.itemsize != 8 for dtype in member_dtypes):
            raise PersistenceError(
                f"{name} compound complex members r/i must both be float64."
            )
        result = np.asarray(raw["r"], dtype=np.float64) + 1j * np.asarray(
            raw["i"], dtype=np.float64
        )
    else:
        raise PersistenceError(
            f"{name} must use complex128 or an exact compound {{r, i}} encoding."
        )
    if not np.isfinite(result).all():
        raise PersistenceError(f"{name} contains a non-finite complex value.")
    return result


def read_real(dataset: h5py.Dataset) -> NDArray[np.float64]:
    raw = np.asarray(dataset[...])
    if raw.dtype.kind != "f":
        raise PersistenceError(f"{dataset.name} must contain floating-point values.")
    result = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(result).all():
        raise PersistenceError(f"{dataset.name} contains a non-finite value.")
    return result


def read_int(dataset: h5py.Dataset) -> NDArray[np.int64]:
    raw = np.asarray(dataset[...])
    if not np.issubdtype(raw.dtype, np.integer):
        raise PersistenceError(f"{dataset.name} must contain integers.")
    return np.asarray(raw, dtype=np.int64)


def read_strings(dataset: h5py.Dataset) -> tuple[str, ...]:
    raw = np.asarray(dataset.asstr()[...])
    if raw.ndim != 1:
        raise PersistenceError(f"{dataset.name} must be one-dimensional text.")
    return tuple(str(item) for item in raw.tolist())


def require_group(parent: h5py.Group | h5py.File, name: str) -> h5py.Group:
    if name not in parent or not isinstance(parent[name], h5py.Group):
        raise PersistenceError(f"Missing HDF5 group {parent.name.rstrip('/')}/{name}.")
    return parent[name]


def require_dataset(parent: h5py.Group, name: str) -> h5py.Dataset:
    if name not in parent or not isinstance(parent[name], h5py.Dataset):
        raise PersistenceError(f"Missing HDF5 dataset {parent.name}/{name}.")
    return parent[name]


def write_text(group: h5py.Group, name: str, values: Sequence[str]) -> h5py.Dataset:
    return group.create_dataset(name, data=np.asarray(tuple(values), dtype=object), dtype=_STRING_DTYPE)


def write_filtered(
    group: h5py.Group,
    name: str,
    values: Any,
    *,
    chunks: tuple[int, ...] | None = None,
) -> h5py.Dataset:
    data = np.asarray(values)
    if data.ndim == 0 or any(length == 0 for length in data.shape):
        return group.create_dataset(name, data=data)
    if chunks is None:
        chunks = tuple(max(1, min(int(length), 16_384)) for length in data.shape)
    return group.create_dataset(name, data=data, chunks=chunks, **_FILTERS)
