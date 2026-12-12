"""HDF5 file lifetimes and lazy case readers common to all solver families."""

from collections.abc import Sequence
from contextlib import contextmanager
import os
from pathlib import Path
import tempfile

import h5py
import numpy as np

from .archive_arrays import read_real
from .errors import PersistenceError
from .schema import FAMILIES, validate_envelope


@contextmanager
def atomic_h5(path, **options):
    """Write a sibling file and publish a complete, closed archive with one replace."""
    target = Path(path).expanduser().resolve()
    temporary = None
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
        os.close(fd)
        with h5py.File(temporary, "w", **options) as handle:
            yield handle
            handle.flush()
        # Windows requires a writable descriptor for _commit.
        with open(temporary, "rb+") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, target)
        temporary = None
    except OSError as exc:
        raise PersistenceError(f"Cannot write FEM archive {target}: {exc}") from exc
    finally:
        if temporary is not None:
            Path(temporary).unlink(missing_ok=True)


@contextmanager
def read_archive(path, *, family=None, archive_id=None):
    """Check identity on the open handle used to read this case, including cached meshes."""
    try:
        with h5py.File(path, "r") as handle:
            if archive_id is not None and handle.attrs.get("archive_id") != archive_id:
                raise PersistenceError(
                    f"The FEM archive at {path} was replaced. Reopen it with fem.load(path)."
                )
            if family is None:
                family = handle.attrs.get("solver_family")
                if not isinstance(family, str) or family not in FAMILIES:
                    raise PersistenceError(f"Incompatible FEM archive {path}: solver_family={family!r}.")
            validate_envelope(handle, family=family)
            yield handle
    except PersistenceError:
        raise
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError) as exc:
        raise PersistenceError(f"Cannot read FEM archive {path}: {exc}") from exc


def archive_summary(path):
    """Inspect the header and compact frequency index without constructing any fields."""
    with read_archive(path) as handle:
        summary = {name: handle.attrs[name] for name in (
            "schema", "archive_id", "solver_family", "result_kind", "dimension", "case_count",
            "field_representation", "units", "time_convention",
        )}
        if "frequency" in handle.attrs:
            summary["frequency"] = handle.attrs["frequency"]
        if "index/frequency" in handle:
            dataset = handle["index/frequency"]
            if dataset.ndim == 1 and len(dataset):
                summary["first_frequency"] = dataset[0]
                summary["last_frequency"] = dataset[-1]
            elif dataset.ndim == 2:
                summary["bands"] = dataset.shape[1]
        return summary


def read_frequencies(handle):
    values = read_real(handle["index/frequency"])
    if (values.shape != (handle.attrs["case_count"],)
            or np.any(values <= 0) or np.any(np.diff(values) <= 0)):
        raise PersistenceError("Invalid sweep frequency index.")
    values.flags.writeable = False
    return values


class ArchiveCases(Sequence):
    """A file-backed sequence with no open file handles between reads."""

    def __init__(self, handle):
        self.path = Path(handle.filename).resolve()
        self.archive_id = handle.attrs["archive_id"]
        self.family = handle.attrs["solver_family"]
        self.dimension = int(handle.attrs["dimension"])
        self.count = int(handle.attrs["case_count"])

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        if isinstance(index, slice):
            return tuple(self[i] for i in range(self.count)[index])
        index = range(self.count)[index]
        with read_archive(self.path, family=self.family, archive_id=self.archive_id) as handle:
            return self.read_case(handle["cases"][str(index)], index)

    def read_case(self, group, index):
        raise NotImplementedError
