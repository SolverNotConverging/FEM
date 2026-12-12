"""Versioned envelopes and safe data-only HDF5 storage.

Readers supply an explicit type registry. Archives never select Python modules,
execute callbacks, or deserialize executable objects.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields, is_dataclass
import hashlib
import os
from pathlib import Path

import numpy as np

from .archive import atomic_h5, read_archive
from .errors import PersistenceError
from .schema import FAMILIES, write_envelope

__all__ = ["atomic_h5", "load", "read_archive", "read_value", "write_envelope", "write_value"]


def load(path: str | os.PathLike[str]):
    """Load a typed FEM archive. Sweep fields stay on disk until a case is accessed."""
    from importlib import import_module

    path = Path(path).expanduser()
    with read_archive(path) as handle:
        module = FAMILIES[handle.attrs["solver_family"]].module
    return import_module(f"{module}.result_api").load_result(path)


def content_digest(value):
    """Fingerprint a complete snapshot, including its labels, settings and geometry."""
    digest = hashlib.sha256()

    def visit(item):
        if isinstance(item, np.ndarray):
            digest.update(repr(("array", item.dtype.str, item.shape)).encode())
            digest.update(np.ascontiguousarray(item))
        elif isinstance(item, Mapping):
            digest.update(f"mapping:{len(item)}:".encode())
            for key, entry in item.items():
                visit(key)
                visit(entry)
        elif isinstance(item, (tuple, list)):
            digest.update(f"sequence:{len(item)}:".encode())
            for entry in item:
                visit(entry)
        elif is_dataclass(item):
            digest.update(type(item).__name__.encode())
            for descriptor in fields(item):
                visit(getattr(item, descriptor.name))
        else:
            raw = repr((type(item).__name__, item)).encode()
            digest.update(f"scalar:{len(raw)}:".encode())
            digest.update(raw)

    visit(value)
    return digest.hexdigest()


def write_value(parent, name, value):
    """Store arrays, scalars, mappings, sequences, and data records only."""
    from .contracts import MeshSnapshot

    # Link equal snapshots by content. Frequency cases can use distinct Python
    # objects, and even equivalent coordinates can carry different region tags.
    if isinstance(value, MeshSnapshot):
        snapshots = parent.file.require_group("mesh_snapshots")
        key = content_digest(value)
        if key in snapshots:
            parent[name] = snapshots[key]
            return
        group = snapshots.create_group(key)
        parent[name] = group
    else:
        group = parent.create_group(name)
    if value is None:
        group.attrs["type"] = "none"
    elif isinstance(value, (str, bytes)):
        group.attrs.update(type="text", value=value.decode() if isinstance(value, bytes) else str(value))
    elif isinstance(value, (bool, int, float, complex, np.bool_, np.number, np.ndarray)):
        array = np.asarray(value)
        if array.dtype.kind not in "biufc":
            raise PersistenceError(f"Unsupported array dtype {array.dtype} at {group.name}.")
        group.attrs["type"] = "array" if isinstance(value, np.ndarray) else "scalar"
        if array.ndim and array.size > 256:
            # Sampled field records can embed the same mesh arrays in every mode.
            pool = parent.file.require_group("arrays")
            key = content_digest(array)
            if key not in pool:
                pool.create_dataset(key, data=array, compression="gzip", shuffle=True, fletcher32=True)
            group["value"] = pool[key]
        else:
            group.create_dataset("value", data=array)
    elif isinstance(value, Mapping):
        group.attrs["type"] = "mapping"
        for index, (key, item) in enumerate(value.items()):
            entry = group.create_group(str(index))
            write_value(entry, "key", key)
            write_value(entry, "value", item)
    elif isinstance(value, (tuple, list, set, frozenset)):
        group.attrs["type"] = "sequence"
        for index, item in enumerate(value):
            write_value(group, str(index), item)
    elif is_dataclass(value):
        group.attrs.update(type="record", record=type(value).__name__)
        for descriptor in fields(value):
            write_value(group, descriptor.name, getattr(value, descriptor.name))
    else:
        raise PersistenceError(f"Unsupported non-data value {type(value).__name__} at {group.name}.")


def read_value(group, registry):
    tag = group.attrs.get("type")
    if tag == "none": return None
    if tag == "text": return str(group.attrs["value"])
    if tag == "array": return np.asarray(group["value"])
    if tag == "scalar": return group["value"][()].item()
    if tag == "sequence": return tuple(read_value(group[str(i)], registry) for i in range(len(group)))
    if tag == "mapping":
        items = {}
        for i in range(len(group)):
            entry = group[str(i)]
            key = read_value(entry["key"], registry)
            if key in items:
                raise PersistenceError(f"Duplicate mapping key at {entry.name}.")
            items[key] = read_value(entry["value"], registry)
        return items
    if tag == "record":
        name = group.attrs.get("record")
        if name not in registry:
            raise PersistenceError(f"Unsupported record type {name!r}.")
        return registry[name](**{key: read_value(value, registry) for key, value in group.items()})
    raise PersistenceError(f"Unsupported data tag {tag!r} at {group.name}.")


def read_reports(handle):
    """Restore diagnostic snapshots directly from the index, independently of field arrays."""
    from .diagnostics import SolveInfo

    reports = handle["index/solve_info"]
    if len(reports) != handle.attrs["case_count"]:
        raise PersistenceError("Inconsistent number of case reports.")
    return tuple(SolveInfo(read_value(reports[str(i)], {})) for i in range(len(reports)))
