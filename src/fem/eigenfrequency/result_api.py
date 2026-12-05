"""Atomic, data-only eigenfrequency archives with one shared mesh per sweep."""

from pathlib import Path

import h5py
import numpy as np

from fem.common.contracts import MeshSnapshot
from fem.common.errors import PersistenceError
from fem.common.persistence import (
    atomic_h5,
    read_value,
    validate_envelope,
    write_envelope,
    write_value,
)
from fem.periodic.results import PeriodicSampledFields
from .results import EigenfrequencyMode, EigenfrequencyModes, EigenfrequencySweep, sample_geometry


_COMPONENTS = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")


def save_result(result, path):
    sweep = isinstance(result, EigenfrequencySweep)
    cases = result if sweep else (result,)
    with atomic_h5(path) as handle:
        write_envelope(
            handle,
            family="eigenfrequency",
            kind="sweep" if sweep else "modes",
            dimension=cases[0].dimension,
            representation="physical-bloch-field",
        )
        if sweep:
            handle.attrs["lossless_bands"] = result.lossless_bands
        write_value(handle, "mesh", cases[0].mesh_data)
        collection = handle.create_group("cases")
        for index, case in enumerate(cases):
            group = collection.create_group(str(index))
            group.attrs["kpoint"] = np.asarray(case.kpoint, dtype=float)
            write_value(group, "solve_info", case.solve_info)
            modes = group.create_group("modes")
            for j, mode in enumerate(case):
                record = modes.create_group(str(j))
                record.attrs.update(
                    frequency=mode.frequency,
                    polarization=mode.polarization,
                    residual=mode.residual,
                    pml_fraction=mode.pml_fraction,
                )
                if mode.pml_frequency_change is not None:
                    record.attrs["pml_frequency_change"] = mode.pml_frequency_change
                record.create_dataset(
                    "field",
                    data=np.stack([mode.fields.component(k) for k in _COMPONENTS]),
                    compression="gzip",
                    shuffle=True,
                )
    return Path(path).expanduser().resolve()


def load_result(path):
    try:
        with h5py.File(path, "r") as handle:
            validate_envelope(handle, family="eigenfrequency")
            mesh = read_value(handle["mesh"], {"MeshSnapshot": MeshSnapshot})
            dim = int(handle.attrs["dimension"])
            if (
                not isinstance(mesh, MeshSnapshot)
                or len(mesh.axes) != dim
                or mesh.elements.shape[1] != dim + 1
            ):
                raise PersistenceError("Invalid eigenfrequency mesh.")
            sampling = sample_geometry(mesh)
            cases = []
            for i in range(len(handle["cases"])):
                group = handle["cases"][str(i)]
                info = read_value(group["solve_info"], {})
                kpoint = tuple(group.attrs["kpoint"])
                if len(kpoint) != len(info["periodic_axes"]) or not np.all(np.isfinite(kpoint)):
                    raise PersistenceError("Invalid eigenfrequency wavevector.")
                modes = []
                for j in range(len(group["modes"])):
                    record = group["modes"][str(j)]
                    attrs = dict(record.attrs)
                    if (
                        attrs["polarization"] not in (("TE", "TM") if dim == 2 else ("vector",))
                        or not np.isfinite(attrs["frequency"])
                        or not np.isfinite(attrs["residual"])
                        or attrs["residual"] < 0
                        or not 0 <= attrs["pml_fraction"] <= 1 + 1e-12
                        or not np.isfinite(attrs.get("pml_frequency_change", 0))
                    ):
                        raise PersistenceError("Invalid eigenfrequency mode diagnostics.")
                    values = dict(zip(_COMPONENTS, record["field"][:], strict=True))
                    fields = PeriodicSampledFields(values=values, **sampling)
                    modes.append(EigenfrequencyMode(fields=fields, **attrs))
                if not modes:
                    raise PersistenceError("Empty eigenfrequency case.")
                cases.append(EigenfrequencyModes(tuple(modes), mesh, kpoint, info))
            kind = handle.attrs["result_kind"]
            if kind == "modes" and len(cases) == 1:
                return cases[0]
            if kind == "sweep" and cases:
                lossless = handle.attrs["lossless_bands"]
                if not isinstance(lossless, (bool, np.bool_)) or any(
                    len(c) != len(cases[0]) for c in cases
                ):
                    raise PersistenceError("Invalid band sweep shape or lossless flag.")
                return EigenfrequencySweep(tuple(cases), bool(lossless))
            raise PersistenceError("Invalid eigenfrequency result kind or case count.")
    except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
        raise PersistenceError(f"Invalid eigenfrequency archive {path}: {exc}") from exc
