"""Antenna archives with a compact network index and lazy 3D fields."""

from dataclasses import fields
from pathlib import Path
from types import MappingProxyType

import numpy as np

from fem.common.archive import ArchiveCases, read_frequencies
from fem.common.archive_arrays import read_complex
from fem.common.contracts import MeshSnapshot
from fem.common.errors import PersistenceError
from fem.common.persistence import atomic_h5, read_archive, read_reports, read_value, write_envelope, write_value
from fem.waveguide import ModeSet, Mode
from fem.waveguide.result_api import _sampled_fields
from .farfield import HuygensSurface
from .results import AntennaResult, AntennaSweep


def _restore_modes(**values):
    modes = ModeSet(**values)
    object.__setattr__(modes, "_mesh_snapshot", modes.metadata["port_mesh"])
    return modes


_REGISTRY = {c.__name__: c for c in (MeshSnapshot, AntennaResult, HuygensSurface)}
_REGISTRY.update(ModeSet=_restore_modes, Mode=Mode, SampledFields=_sampled_fields)
_INDEX_FIELDS = {"channels", "frequency", "incident", "modal_s_parameters"}


def save_result(result, path):
    sweep = isinstance(result, AntennaSweep)
    with atomic_h5(path) as archive:
        write_envelope(archive, family="antenna", kind="sweep" if sweep else "single",
                       dimension=3, case_count=len(result) if sweep else 1)
        if sweep:
            index = archive.create_group("index")
            index.create_dataset("frequency", data=result.frequencies)
            read_frequencies(archive)
            write_value(index, "channels", result.channels)
            write_value(index, "modal_s_parameters", result.modal_s_parameters)
            incident = index.create_dataset("incident", (len(result), len(result.channels)), complex)
            reports = index.create_group("solve_info")
            cases = archive.create_group("cases")
            for i, case in enumerate(result):
                incident[i] = case.incident
                write_value(reports, str(i), case.solve_info)
                group = cases.create_group(str(i))
                group.attrs["frequency"] = case.frequency
                payload = {item.name: getattr(case, item.name) for item in fields(case)
                           if item.name not in _INDEX_FIELDS}
                write_value(group, "result", payload)
        else:
            archive.attrs["frequency"] = result.frequency
            write_value(archive, "result", result)
    return Path(path).expanduser().resolve()


def _validate_result(result, frequency):
    if (not isinstance(result, AntennaResult) or result.frequency != frequency
            or result.incident.shape != (len(result.channels),)
            or any(key not in result.modal_s_parameters for key in result.channels)
            or any(row.shape != result.incident.shape for row in result.modal_s_parameters.values())):
        raise PersistenceError("Invalid antenna result.")
    mesh = result.mesh_data
    if mesh is not None and (not isinstance(mesh, MeshSnapshot) or len(mesh.axes) != 3):
        raise PersistenceError("Invalid antenna mesh.")
    return result


class _AntennaCases(ArchiveCases):
    def __init__(self, archive):
        super().__init__(archive)
        self.frequencies = read_frequencies(archive)
        self.solve_info = read_reports(archive)
        index = archive["index"]
        self.channels = read_value(index["channels"], {})
        self.incident = read_complex(index["incident"])
        rows = read_value(index["modal_s_parameters"], {})
        shape = (len(self), len(self.channels))
        if (not self.channels or len(set(self.channels)) != len(self.channels)
                or self.incident.shape != shape
                or any(key not in rows for key in self.channels)):
            raise PersistenceError("Invalid antenna network index.")
        for key, values in rows.items():
            if values.shape != shape or not np.all(
                np.isfinite(values).all(axis=1)
                | ((key not in self.channels) & np.isnan(values).all(axis=1))
            ):
                raise PersistenceError("Invalid antenna S-parameter index.")
            values.flags.writeable = False
        self.incident.flags.writeable = False
        self.modal_s_parameters = MappingProxyType(rows)

    def read_case(self, group, index):
        frequency = float(self.frequencies[index])
        payload = read_value(group["result"], _REGISTRY)
        rows = {key: values[index] for key, values in self.modal_s_parameters.items()
                if np.isfinite(values[index]).all()}
        case = AntennaResult(frequency=frequency, channels=self.channels,
                             incident=self.incident[index], modal_s_parameters=rows, **payload)
        return _validate_result(case, group.attrs["frequency"])


def load_result(path):
    with read_archive(path, family="antenna") as archive:
        if archive.attrs["result_kind"] == "sweep":
            return AntennaSweep(_AntennaCases(archive))
        return _validate_result(read_value(archive["result"], _REGISTRY), archive.attrs["frequency"])
