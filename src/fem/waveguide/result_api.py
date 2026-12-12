"""Presentation and persistence of completed waveguide mode results."""
from collections.abc import Sequence
from fem.tracking.api import BranchLookup
from itertools import chain
from pathlib import Path

import numpy as np

from fem.common import MeshSnapshot
from fem.common.archive import ArchiveCases, read_frequencies
from fem.common.archive_arrays import read_complex, read_int
from fem.common.errors import PersistenceError
from fem.common.persistence import atomic_h5, write_envelope, read_archive, write_value, read_value, read_reports
from .results import ModeSet, Mode, SampledFields
from .meshing import MeshInfo


def _sampled_fields(*, layout, sample_shape, **values):
    result = SampledFields(**values)
    if result.layout != layout or result.sample_shape != sample_shape:
        raise PersistenceError("Sampled-field layout does not match its coordinates.")
    return result


class _ModeCases(ArchiveCases):
    def __init__(self, handle):
        super().__init__(handle)
        self.frequencies = read_frequencies(handle)
        self.solve_info = read_reports(handle)
        index = handle["index"]
        offsets = read_int(index["mode_offsets"])
        neff = read_complex(index["neff"])
        if (offsets.shape != (len(self) + 1,) or offsets[0] != 0
                or np.any(np.diff(offsets) <= 0) or neff.shape != (offsets[-1],)):
            raise PersistenceError("Invalid waveguide sweep mode index.")
        neff.flags.writeable = False
        self.neff = tuple(neff[a:b] for a, b in zip(offsets[:-1], offsets[1:], strict=True))

    def read_case(self, group, index):
        result = _read_case(group, self.dimension)
        if (result.frequency != self.frequencies[index]
                or not np.array_equal(result.neff, self.neff[index])):
            raise PersistenceError("The waveguide case does not match its sweep index.")
        return result


class WaveguideSweepResult(BranchLookup, Sequence):
    """Frequency-ordered waveguide mode sets on the accepted mesh."""

    def __init__(self, cases):
        self._cases = tuple(cases)
        if not self._cases:
            raise ValueError("A waveguide sweep requires at least one case.")
        self.frequencies = np.asarray([case.frequency for case in self._cases])
        self.frequencies.flags.writeable = False
        self.neff = tuple(case.neff for case in self._cases)

    @classmethod
    def _from_archive(cls, handle):
        sweep = cls.__new__(cls)
        sweep._cases = _ModeCases(handle)
        sweep.frequencies = sweep._cases.frequencies
        sweep.neff = sweep._cases.neff
        return sweep

    def __len__(self):
        return len(self.frequencies)

    def __getitem__(self, index):
        return self._cases[index]

    @property
    def solve_info(self):
        if isinstance(self._cases, _ModeCases):
            return self._cases.solve_info
        return tuple(case.solve_info for case in self)

    @property
    def mesh_data(self):
        return tuple(case.mesh_data for case in self)

    def save(self, path):
        return save_result(self, path)

    def plot(self, *, case=0, component=None, quantity="real", mode=0):
        """Plot a field at one frequency in the sweep."""
        return self[case].plot(component=component, quantity=quantity, mode=mode)

    def plot_dispersion(self, *, show=False, connect=True):
        from fem.common.dispersion import plot_modal_sweep
        return plot_modal_sweep(self.frequencies, self.neff, connect=connect, show=show, reports=self.solve_info)

    def show(self, *, block=True):
        from fem.common.viewer import show
        return show(self, block=block)


def save_result(result, path):
    sweep = isinstance(result, WaveguideSweepResult)
    cases = iter(result if sweep else (result,))
    first = next(cases)
    with atomic_h5(path) as handle:
        write_envelope(handle, family="waveguide_modes", kind="sweep" if sweep else "modes",
                       dimension=first.dimension, case_count=len(result) if sweep else 1)
        if sweep:
            index = handle.create_group("index")
            index.create_dataset("frequency", data=result.frequencies)
            index.create_dataset("mode_offsets", data=np.cumsum([0] + [len(v) for v in result.neff]))
            index.create_dataset("neff", data=np.concatenate(result.neff))
            reports = index.create_group("solve_info")
            read_frequencies(handle)
            collection = handle.create_group("cases")
        else:
            handle.attrs["frequency"] = first.frequency
        for number, case in enumerate(chain((first,), cases)):
            if case.dimension != first.dimension:
                raise PersistenceError("Waveguide sweep dimensions do not match.")
            group = collection.create_group(str(number)) if sweep else handle
            if sweep:
                write_value(reports, str(number), case.solve_info)
            write_value(group, "result", case)
            write_value(group, "mesh", case.mesh_data)
    return Path(path).expanduser().resolve()


def _read_case(group, dimension):
    registry = {c.__name__: c for c in (ModeSet, Mode, MeshSnapshot, MeshInfo)}
    registry["SampledFields"] = _sampled_fields
    result = read_value(group["result"], registry)
    mesh = read_value(group["mesh"], registry)
    if not isinstance(result, ModeSet) or result.dimension != dimension:
        raise PersistenceError("Archive does not contain waveguide modes of the declared dimension.")
    if mesh is not None and (not isinstance(mesh, MeshSnapshot) or len(mesh.axes) != dimension):
        raise PersistenceError("Invalid waveguide mesh snapshot.")
    object.__setattr__(result, "_mesh_snapshot", mesh)
    return result


def load_result(path):
    with read_archive(path, family="waveguide_modes") as handle:
        if handle.attrs["result_kind"] == "sweep":
            return WaveguideSweepResult._from_archive(handle)
        case = _read_case(handle, handle.attrs["dimension"])
        if case.frequency != handle.attrs["frequency"]:
            raise PersistenceError("Waveguide frequency does not match the header.")
        return case


def plot_result(result, *, component=None, quantity="real", mode=0):
    if component in ("E vector", "H vector"):
        from fem.common.viewer import plot_mode_vector
        return plot_mode_vector(result, mode, component, quantity)
    from .visualization import visualize
    from matplotlib.figure import Figure
    selected = result.mode(mode)
    figure = Figure()
    visualize(selected, component=component or "Ey", quantity=quantity, show=False, axes=figure.subplots())
    return figure
