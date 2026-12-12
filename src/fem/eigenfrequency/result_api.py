"""Indexed eigenfrequency archives with one shared mesh and lazy sweep fields."""

from itertools import chain
from pathlib import Path

import numpy as np

from fem.common.archive import ArchiveCases
from fem.common.archive_arrays import read_complex, read_real
from fem.common.contracts import MeshSnapshot
from fem.common.errors import PersistenceError
from fem.common.persistence import atomic_h5, read_archive, read_reports, read_value, write_envelope, write_value
from fem.periodic.results import PeriodicSampledFields
from .results import EigenfrequencyMode, EigenfrequencyModes, EigenfrequencySweep, sample_geometry


_COMPONENTS = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")


def save_result(result, path):
    sweep = isinstance(result, EigenfrequencySweep)
    cases = iter(result if sweep else (result,))
    first = next(cases)
    count = len(result) if sweep else 1
    with atomic_h5(path) as handle:
        write_envelope(handle, family="eigenfrequency", kind="sweep" if sweep else "modes",
                       dimension=first.dimension, case_count=count)
        if sweep:
            handle.attrs["lossless_bands"] = result.lossless_bands
        write_value(handle, "mesh", first.mesh_data)
        index = handle.create_group("index")
        points = index.create_dataset("kpoint", (count, len(first.kpoint)), dtype=float)
        frequencies = index.create_dataset("frequency", (count, len(first)), dtype=complex)
        diagnostics = index.create_group("solve_info")
        collection = handle.create_group("cases")
        for i, case in enumerate(chain((first,), cases)):
            if (case.mesh_data is not first.mesh_data or len(case) != len(first)
                    or len(case.kpoint) != len(first.kpoint)):
                raise PersistenceError("All eigenfrequency cases require one mesh and matching band counts.")
            points[i] = case.kpoint
            frequencies[i] = case.frequencies
            write_value(diagnostics, str(i), case.solve_info)
            modes = collection.create_group(str(i)).create_group("modes")
            for j, mode in enumerate(case):
                record = modes.create_group(str(j))
                record.attrs.update(
                    frequency=mode.frequency, polarization=mode.polarization,
                    residual=mode.residual, pml_fraction=mode.pml_fraction,
                )
                if mode.pml_frequency_change is not None:
                    record.attrs["pml_frequency_change"] = mode.pml_frequency_change
                record.create_dataset(
                    "field",
                    data=np.stack([mode.fields.component(k) for k in _COMPONENTS]),
                    compression="gzip", shuffle=True, fletcher32=True,
                )
    return Path(path).expanduser().resolve()


class _BandCases(ArchiveCases):
    def __init__(self, handle):
        super().__init__(handle)
        index = handle["index"]
        self.frequencies = read_complex(index["frequency"])
        points = read_real(index["kpoint"])
        if (self.frequencies.ndim != 2 or self.frequencies.shape[0] != len(self)
                or not self.frequencies.shape[1]
                or points.ndim != 2 or points.shape[0] != len(self)):
            raise PersistenceError("Invalid band sweep index.")
        self.frequencies.flags.writeable = False
        self.kpoints = tuple(map(tuple, points))
        self.solve_info = read_reports(handle)
        if any(len(info["periodic_axes"]) != points.shape[1] for info in self.solve_info):
            raise PersistenceError("Invalid eigenfrequency wavevector.")
        self.mesh = None

    def read_case(self, group, index):
        if self.mesh is None:
            mesh = read_value(group.file["mesh"], {"MeshSnapshot": MeshSnapshot})
            if (not isinstance(mesh, MeshSnapshot) or len(mesh.axes) != self.dimension
                    or mesh.elements.shape[1] != self.dimension + 1):
                raise PersistenceError("Invalid eigenfrequency mesh.")
            self.sampling = sample_geometry(mesh)
            self.mesh = mesh
        if len(group["modes"]) != self.frequencies.shape[1]:
            raise PersistenceError("Invalid eigenfrequency mode count.")
        modes = []
        for j, frequency in enumerate(self.frequencies[index]):
            record = group["modes"][str(j)]
            attrs = dict(record.attrs)
            if (
                attrs["polarization"] not in (("TE", "TM") if self.dimension == 2 else ("vector",))
                or attrs["frequency"] != frequency
                or not np.isfinite(attrs["residual"])
                or attrs["residual"] < 0
                or not 0 <= attrs["pml_fraction"] <= 1 + 1e-12
                or not np.isfinite(attrs.get("pml_frequency_change", 0))
            ):
                raise PersistenceError("Invalid eigenfrequency mode diagnostics.")
            values = dict(zip(_COMPONENTS, read_complex(record["field"]), strict=True))
            fields = PeriodicSampledFields(values=values, **self.sampling)
            modes.append(EigenfrequencyMode(fields=fields, **attrs))
        return EigenfrequencyModes(tuple(modes), self.mesh, self.kpoints[index], self.solve_info[index])


def load_result(path):
    with read_archive(path, family="eigenfrequency") as handle:
        cases = _BandCases(handle)
        if handle.attrs["result_kind"] == "modes":
            return cases.read_case(handle["cases/0"], 0)
        lossless = handle.attrs["lossless_bands"]
        if not isinstance(lossless, (bool, np.bool_)):
            raise PersistenceError("Invalid band sweep lossless flag.")
        return EigenfrequencySweep(cases, bool(lossless))
