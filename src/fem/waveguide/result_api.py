"""Presentation and persistence of completed waveguide mode results."""
from pathlib import Path
from collections.abc import Sequence
import numpy as np
import h5py

from fem.common import MeshSnapshot
from fem.common.errors import PersistenceError
from fem.common.persistence import atomic_h5, write_envelope, validate_envelope, write_value, read_value
from .results import ModeSet, Mode, SampledFields
from .meshing import MeshInfo


def _sampled_fields(*, layout, sample_shape, **values):
    result = SampledFields(**values)
    if result.layout != layout or result.sample_shape != sample_shape:
        raise PersistenceError("Sampled-field layout does not match its coordinates.")
    return result


class WaveguideSweepResult(Sequence):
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
        sweep._cases = None
        sweep._path = Path(handle.filename).resolve()
        sweep.frequencies = handle["frequencies"][()]
        sweep.frequencies.flags.writeable = False
        sweep.neff = tuple(handle["cases"][str(i)]["neff"][()] for i in range(len(sweep.frequencies)))
        return sweep

    def __len__(self):
        return len(self.frequencies)

    def __getitem__(self, index):
        if self._cases is not None:
            return self._cases[index]
        if isinstance(index, slice):
            return tuple(self[i] for i in range(*index.indices(len(self))))
        index = range(len(self))[index]
        with h5py.File(self._path, "r") as handle:
            return _read_case(handle["cases"][str(index)])

    def save(self, path):
        return save_result(self, path)

    def plot(self, *, case=0, component=None, quantity="real", mode=0):
        """Plot a field at one frequency in the sweep."""
        return self[case].plot(component=component, quantity=quantity, mode=mode)

    def plot_dispersion(self, *, show=False, connect=True):
        from fem.common.dispersion import plot_modal_sweep
        return plot_modal_sweep(self.frequencies, self.neff, connect=connect, show=show)

    def show(self, *, block=True):
        return show_result(self, block=block)


def save_result(result, path):
    with atomic_h5(path) as handle:
        sweep = isinstance(result, WaveguideSweepResult)
        write_envelope(handle, family="waveguide_modes", kind="sweep" if sweep else "modes",
                       dimension=result[0].dimension if sweep else result.dimension,
                       representation="sampled-fields; exp(-i*beta*z)")
        cases = handle.create_group("cases") if sweep else None
        if sweep:
            handle.create_dataset("frequencies", data=result.frequencies)
        for index, case in enumerate(result if sweep else (result,)):
            group = cases.create_group(str(index)) if sweep else handle
            if sweep:
                group.create_dataset("neff", data=case.neff)
            write_value(group, "result", case)
            write_value(group, "mesh", case.mesh_data)
    return Path(path)


def _read_case(group):
    registry = {c.__name__: c for c in (ModeSet, Mode, MeshSnapshot, MeshInfo)}
    registry["SampledFields"] = _sampled_fields
    result = read_value(group["result"], registry)
    if not isinstance(result, ModeSet):
        raise PersistenceError("Archive does not contain waveguide modes.")
    object.__setattr__(result, "_mesh_snapshot", read_value(group["mesh"], registry))
    return result


def load_result(path):
    try:
        with h5py.File(path, "r") as handle:
            validate_envelope(handle, family="waveguide_modes")
            if handle.attrs["result_kind"] == "sweep":
                return WaveguideSweepResult._from_archive(handle)
            return _read_case(handle)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise PersistenceError(f"Cannot load waveguide mode result from {path}: {exc}") from exc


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


def show_result(result, *, block=True):
    from fem.common.viewer import show
    return show(result, block=block)
