"""Versioned, lazy HDF5 persistence for periodic FEM modes.

The schema is intentionally independent of Python object pickling.  Its index is
small enough to open eagerly; meshes, material states, coefficient vectors, and
field hyperslabs are read only when a case or mode is requested.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from numpy.typing import NDArray

from fem.common import MeshSnapshot
from fem.common.archive import atomic_h5, read_archive
from fem.common.archive_arrays import (
    read_complex, read_int, read_real, read_strings, require_dataset, require_group,
    scalar_text_attribute, text, write_filtered, write_text,
)
from fem.common.constants import C_0
from fem.common.persistence import content_digest, read_reports, read_value, write_envelope, write_value
from fem.common.schema import SCHEMA_MAJOR, SCHEMA_MINOR
from ._archive_mesh import (
    MeshCache, cell_materials, coefficient_count, coefficient_space, mesh_record,
    mesh_key, write_material, write_mesh,
)
from .exceptions import PersistenceError
from .results import PeriodicMode, PeriodicModeSet, PeriodicSampledFields


@dataclass(frozen=True, slots=True)
class H5ValidationReport:
    """Summary returned after a successful schema validation."""

    path: Path
    schema_major: int
    schema_minor: int
    case_count: int
    mode_count: int
    deep: bool

    def __bool__(self) -> bool:
        return True


def _mode_chunks(shape: tuple[int, ...], itemsize: int) -> tuple[int, ...]:
    if len(shape) == 2:
        # 49,152 complex128 values are 768 KiB.
        return (1, min(shape[1], 49_152))
    if len(shape) == 3:
        # 16,384 complex three-vectors are 768 KiB.
        return (1, min(shape[1], 16_384), shape[2])
    raise PersistenceError(f"Cannot construct mode-first chunks for shape {shape!r}.")


def _field_vectors(mode: PeriodicMode) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
    samples = mode.fields.coordinates.shape[0]
    zeros = np.zeros(samples, dtype=np.complex128)
    electric = np.column_stack(
        [np.asarray(mode.fields.values.get(name, zeros)) for name in ("Ex", "Ey", "Ez")]
    )
    magnetic = np.column_stack(
        [np.asarray(mode.fields.values.get(name, zeros)) for name in ("Hx", "Hy", "Hz")]
    )
    return np.asarray(electric, dtype=np.complex128), np.asarray(magnetic, dtype=np.complex128)


def _validate_case(mode_set: PeriodicModeSet) -> None:
    if not isinstance(mode_set, PeriodicModeSet):
        raise TypeError("Every saved case must be a PeriodicModeSet.")
    if not np.isfinite(mode_set.frequency) or mode_set.frequency <= 0.0:
        raise PersistenceError("Case frequency must be finite and positive.")
    coefficient_size = mode_set[0].coefficients.size
    for mode in mode_set:
        if mode.residual is None:
            raise PersistenceError("Every persisted solver mode must have a residual.")
        if mode.coefficients.size != coefficient_size:
            raise PersistenceError("All coefficient vectors in a case must have equal length.")


def _write_case(group, mode_set, mesh_index, material_index):
    write_value(group, "result_metadata", mode_set.metadata)
    write_value(group, "mesh_snapshot", mode_set.mesh_data)
    group.attrs["frequency"] = mode_set.frequency
    group.attrs["omega"] = 2.0 * np.pi * mode_set.frequency
    group.attrs["k0"] = 2.0 * np.pi * mode_set.frequency / C_0
    group.attrs["mesh_index"] = mesh_index
    group.attrs["material_state_index"] = material_index
    group.attrs["mode_count"] = len(mode_set)
    group.attrs["backend"] = str(
        mode_set.metadata.get("backend", mode_set.metadata.get("eigensolver", "unknown"))
    )

    coefficients = group.create_group("coefficients")
    order = int(mode_set.metadata.get("element_order", 1))
    coefficients.attrs["element_order"] = order
    coefficients.attrs["space"] = coefficient_space(mode_set.dimension, order)
    coefficients.attrs["full_expanded"] = 1
    primary = [
        "Ey" if mode.polarization == "TE" and mode_set.dimension == 2 else
        "Hy" if mode.polarization == "TM" and mode_set.dimension == 2 else "E"
        for mode in mode_set
    ]
    write_text(coefficients, "primary_unknown", primary)
    coefficient_values = np.stack([mode.coefficients for mode in mode_set])
    write_filtered(
        coefficients,
        "values",
        coefficient_values,
        chunks=_mode_chunks(coefficient_values.shape, coefficient_values.dtype.itemsize),
    )

    visualization = group.create_group("visualization")
    electric, magnetic = zip(*(_field_vectors(mode) for mode in mode_set), strict=True)
    electric_values = np.stack(electric)
    magnetic_values = np.stack(magnetic)
    write_filtered(
        visualization,
        "E",
        electric_values,
        chunks=_mode_chunks(electric_values.shape, electric_values.dtype.itemsize),
    )
    write_filtered(
        visualization,
        "H",
        magnetic_values,
        chunks=_mode_chunks(magnetic_values.shape, magnetic_values.dtype.itemsize),
    )
    metadata = group.create_group("mode_metadata")
    write_text(metadata, "sampling", [
        str(mode.fields.metadata.get("sampling", "archive-visualization")) for mode in mode_set
    ])
    write_value(metadata, "diagnostics", tuple(mode.metadata for mode in mode_set))
    if all("pml_rms_ratio" in mode.metadata for mode in mode_set):
        metadata.create_dataset("pml_rms_ratio", data=[mode.metadata["pml_rms_ratio"] for mode in mode_set])
    metadata.create_dataset(
        "has_power", data=np.asarray([mode.power is not None for mode in mode_set], dtype=np.uint8)
    )
    metadata.create_dataset(
        "power",
        data=np.asarray([0.0j if mode.power is None else mode.power for mode in mode_set]),
    )


def _write_archive(archive, mode_sets: Iterable[PeriodicModeSet], *, sweep=False) -> None:
    """Stream one field block at a time. Only digests and the modal index span cases."""
    meshes = archive.create_group("meshes", track_order=True)
    materials = archive.create_group("material_states", track_order=True)
    cases = archive.create_group("cases", track_order=True)
    index = archive.create_group("index", track_order=True)
    reports = index.create_group("solve_info")
    mesh_lookup, material_lookup, dimensions = {}, {}, set()
    mode_offsets = [0]
    frequencies, mesh_indices, material_indices = [], [], []
    modes = {name: [] for name in (
        "gamma_per_m", "neff", "neff_folded", "bloch_multiplier", "alpha_per_m",
        "beta_per_m", "beta_folded_per_m", "residual", "pml_fraction",
        "polarization", "direction", "normalization", "gauss_residual", "gauss_available",
    )}
    for number, mode_set in enumerate(mode_sets):
        _validate_case(mode_set)
        mesh = mesh_record(mode_set)
        order = int(mode_set.metadata.get("element_order", 1))
        expected_dofs = coefficient_count(mesh, order)
        if any(mode.coefficients.size != expected_dofs for mode in mode_set):
            raise PersistenceError("Expanded coefficient count does not match the mesh degree-of-freedom count.")
        geometry_key = mesh_key(mesh)
        if geometry_key not in mesh_lookup:
            mesh_lookup[geometry_key] = len(mesh_lookup)
            write_mesh(meshes.create_group(f"{mesh_lookup[geometry_key]:06d}"), mesh)
        mesh_index = mesh_lookup[geometry_key]
        epsilon, mu, pml = cell_materials(mode_set)
        key = content_digest((mesh_index, epsilon, mu, pml))
        if key not in material_lookup:
            material_lookup[key] = len(material_lookup)
            write_material(materials.create_group(f"{material_lookup[key]:06d}"),
                            dict(mesh_index=mesh_index, epsilon=epsilon, mu=mu, pml=pml))
        material_index = material_lookup[key]
        _write_case(cases.create_group(f"{number:06d}"), mode_set, mesh_index, material_index)
        write_value(reports, str(number), mode_set.solve_info)
        dimensions.add(mode_set.dimension)
        frequencies.append(mode_set.frequency)
        mesh_indices.append(mesh_index)
        material_indices.append(material_index)
        mode_offsets.append(mode_offsets[-1] + len(mode_set))
        for mode in mode_set:
            modes["gamma_per_m"].append(mode.gamma)
            modes["neff"].append(mode.neff)
            modes["neff_folded"].append(mode.folded_neff)
            modes["bloch_multiplier"].append(mode.bloch_multiplier)
            modes["alpha_per_m"].append(mode.gamma.real)
            modes["beta_per_m"].append(mode.beta.real)
            modes["beta_folded_per_m"].append(mode.folded_beta.real)
            modes["residual"].append(float(mode.residual))
            modes["pml_fraction"].append(float(mode.pml_fraction))
            modes["polarization"].append(mode.polarization or "unknown")
            modes["direction"].append(mode.direction)
            modes["normalization"].append(mode.normalization)
            modes["gauss_available"].append(int(mode.gauss_residual is not None))
            modes["gauss_residual"].append(float(mode.gauss_residual or 0.0))

    if not frequencies:
        raise PersistenceError("A periodic archive must contain at least one mode set.")
    write_envelope(archive, family="periodic_modes", kind="sweep" if sweep else "modes",
                   dimension=next(iter(dimensions)) if len(dimensions) == 1 else 0,
                   case_count=len(frequencies))
    archive.attrs.update(kind="sweep" if sweep else "single", length_unit="m",
                         frequency_unit="Hz", complex_storage="compound-r-i")
    index.create_dataset("frequency", data=frequencies, dtype=float)
    index.create_dataset("mode_offsets", data=mode_offsets)
    index.create_dataset("mesh_index", data=mesh_indices)
    index.create_dataset("material_state_index", data=material_indices)
    if not any(modes["gauss_available"]):
        del modes["gauss_available"], modes["gauss_residual"]
    for name, values in modes.items():
        if name in ("polarization", "direction", "normalization"):
            write_text(index, name, values)
        else:
            index.create_dataset(name, data=values)


def _atomic_save(mode_sets: Iterable[PeriodicModeSet], path: str | os.PathLike[str], *, sweep=False) -> Path:
    destination = Path(path).expanduser().resolve()
    # Cap the object formats at the viewer's documented HDF5 1.10 floor.
    with atomic_h5(destination, libver=("v110", "v110"), track_order=True) as archive:
        _write_archive(archive, mode_sets, sweep=sweep)
    return destination


def save_periodic_h5(mode_set: PeriodicModeSet, path: str | os.PathLike[str]) -> Path:
    """Atomically save one periodic FEM result case."""

    return _atomic_save((mode_set,), path)


def save_periodic_sweep_h5(
    mode_sets: Iterable[PeriodicModeSet], path: str | os.PathLike[str]
) -> Path:
    """Atomically save a nonempty frequency/parameter sweep with deduplicated states."""

    return _atomic_save(mode_sets, path, sweep=True)


def _mode_selector(selector: int | slice | Iterable[int] | None, count: int) -> tuple[int, ...]:
    if selector is None:
        return tuple(range(count))
    if isinstance(selector, slice):
        return tuple(range(count))[selector]
    if isinstance(selector, (int, np.integer)):
        values = (int(selector),)
    else:
        values = tuple(int(value) for value in selector)
    normalized: list[int] = []
    for value in values:
        index = value + count if value < 0 else value
        if index < 0 or index >= count:
            raise IndexError(f"Mode index {value} is outside a case with {count} modes.")
        if index not in normalized:
            normalized.append(index)
    if not normalized:
        raise ValueError("modes cannot select an empty result.")
    return tuple(normalized)


class PeriodicH5Archive:
    """Lazy reader whose constructor touches only root metadata and ``/index``."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path).expanduser().resolve()
        if not self.path.is_file():
            raise PersistenceError(f"Periodic HDF5 file does not exist: {self.path}")
        self._cache = MeshCache()
        with read_archive(self.path, family="periodic_modes") as archive:
            self.archive_id = archive.attrs["archive_id"]
            self.schema_major, self.schema_minor = SCHEMA_MAJOR, SCHEMA_MINOR
            self.kind = "sweep" if archive.attrs["result_kind"] == "sweep" else "single"
            self.case_count = int(archive.attrs["case_count"])
            self.dimension = int(archive.attrs["dimension"])
            if archive.attrs["kind"] != self.kind:
                raise PersistenceError("Periodic result kind is inconsistent.")
            index = require_group(archive, "index")
            self.solve_info = read_reports(archive)
            self.frequency = read_real(require_dataset(index, "frequency"))
            self.mode_offsets = read_int(require_dataset(index, "mode_offsets"))
            self.mesh_indices = read_int(require_dataset(index, "mesh_index"))
            self.material_indices = read_int(require_dataset(index, "material_state_index"))
            self.gamma = read_complex(require_dataset(index, "gamma_per_m"))
            self.neff = read_complex(require_dataset(index, "neff"))
            self.folded_neff = read_complex(require_dataset(index, "neff_folded"))
            self.bloch_multiplier = read_complex(require_dataset(index, "bloch_multiplier"))
            self.alpha = read_real(require_dataset(index, "alpha_per_m"))
            self.beta = read_real(require_dataset(index, "beta_per_m"))
            self.folded_beta = read_real(require_dataset(index, "beta_folded_per_m"))
            self.residual = read_real(require_dataset(index, "residual"))
            self.pml_fraction = read_real(require_dataset(index, "pml_fraction"))
            self.polarization = read_strings(require_dataset(index, "polarization"))
            self.direction = read_strings(require_dataset(index, "direction"))
            self.normalization = read_strings(require_dataset(index, "normalization"))
            self.gauss_residual = (
                read_real(index["gauss_residual"]) if "gauss_residual" in index else None
            )
            if "gauss_available" in index:
                if self.gauss_residual is None:
                    raise PersistenceError(
                        "gauss_available requires a matching gauss_residual dataset."
                    )
                raw_gauss_available = read_int(index["gauss_available"])
                if np.any((raw_gauss_available != 0) & (raw_gauss_available != 1)):
                    raise PersistenceError("gauss_available must contain only zero or one.")
                self.gauss_available = np.asarray(raw_gauss_available, dtype=bool)
            else:
                self.gauss_available = (
                    None
                    if self.gauss_residual is None
                    else np.ones(self.gauss_residual.shape, dtype=bool)
                )
        self._validate_index()
        for array in (
            self.frequency, self.mode_offsets, self.mesh_indices, self.material_indices,
            self.gamma, self.neff, self.folded_neff, self.bloch_multiplier, self.alpha,
            self.beta, self.folded_beta, self.residual, self.pml_fraction,
        ):
            array.setflags(write=False)
        if self.gauss_residual is not None:
            self.gauss_residual.setflags(write=False)
        if self.gauss_available is not None:
            self.gauss_available.setflags(write=False)

    def _validate_index(self) -> None:
        if self.frequency.shape != (self.case_count,) or np.any(self.frequency <= 0.0):
            raise PersistenceError("frequency is inconsistent with case_count.")
        if self.mode_offsets.shape != (self.case_count + 1,):
            raise PersistenceError("mode_offsets has the wrong length.")
        if self.mode_offsets[0] != 0 or np.any(np.diff(self.mode_offsets) <= 0):
            raise PersistenceError("mode_offsets must start at zero and be strictly increasing.")
        if self.mesh_indices.shape != (self.case_count,) or self.material_indices.shape != (
            self.case_count,
        ):
            raise PersistenceError("Case mesh/material indexes have the wrong length.")
        if np.any(self.mesh_indices < 0) or np.any(self.material_indices < 0):
            raise PersistenceError("Mesh and material indexes cannot be negative.")
        total = int(self.mode_offsets[-1])
        arrays = (
            self.gamma, self.neff, self.folded_neff, self.bloch_multiplier, self.alpha,
            self.beta, self.folded_beta, self.residual, self.pml_fraction,
        )
        strings = (self.polarization, self.direction, self.normalization)
        if any(value.shape != (total,) for value in arrays) or any(
            len(value) != total for value in strings
        ):
            raise PersistenceError("One or more modal index datasets have the wrong length.")
        if self.gauss_residual is not None and self.gauss_residual.shape != (total,):
            raise PersistenceError("gauss_residual has the wrong length.")
        if self.gauss_available is not None and self.gauss_available.shape != (total,):
            raise PersistenceError("gauss_available has the wrong length.")
        if np.any(self.residual < 0.0) or np.any(
            (self.pml_fraction < 0.0) | (self.pml_fraction > 1.0)
        ):
            raise PersistenceError("Residual or PML fraction is outside its valid range.")

    @property
    def mode_count(self) -> int:
        return int(self.mode_offsets[-1])

    def __enter__(self) -> PeriodicH5Archive:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def close(self) -> None:
        """Release cached arrays; no HDF5 handle is kept open between operations."""

        self._cache.clear()

    def load_case(
        self,
        case: int = 0,
        *,
        modes: int | slice | Iterable[int] | None = None,
    ) -> PeriodicModeSet:
        """Load selected zero-based modes from one case using mode hyperslabs."""

        case = int(case)
        if case < 0:
            case += self.case_count
        if case < 0 or case >= self.case_count:
            raise IndexError(f"Case index {case} is outside {self.case_count} cases.")
        start = int(self.mode_offsets[case])
        count = int(self.mode_offsets[case + 1] - start)
        selected = _mode_selector(modes, count)
        with read_archive(self.path, family="periodic_modes", archive_id=self.archive_id) as archive:
            mesh_index = int(self.mesh_indices[case])
            material_index = int(self.material_indices[case])
            mesh = self._cache.read_mesh(archive, mesh_index)
            material = self._cache.read_material(archive, material_index)
            if material["mesh_index"] != mesh_index or material["epsilon"].shape[0] != mesh["cells"].shape[0]:
                raise PersistenceError("The case mesh and material state are inconsistent.")
            cases = require_group(archive, "cases")
            group = require_group(cases, f"{case:06d}")
            frequency = float(self.frequency[case])
            k0 = 2.0 * np.pi * frequency / C_0
            if ((self.dimension and mesh["dimension"] != self.dimension)
                    or group.attrs["frequency"] != frequency
                    or not np.isclose(group.attrs["k0"], k0, rtol=1e-12, atol=0)
                    or group.attrs["mesh_index"] != mesh_index
                    or group.attrs["material_state_index"] != material_index
                    or group.attrs["mode_count"] != count):
                raise PersistenceError("Periodic case data does not match the sweep index.")
            coefficients = require_group(group, "coefficients")
            visualization = require_group(group, "visualization")
            coefficient_values = require_dataset(coefficients, "values")
            electric_values = require_dataset(visualization, "E")
            magnetic_values = require_dataset(visualization, "H")
            if coefficient_values.ndim != 2 or coefficient_values.shape[0] != count:
                raise PersistenceError("Coefficient data has the wrong modal shape.")
            full_expanded = np.asarray(coefficients.attrs.get("full_expanded", 0))
            if (
                full_expanded.shape != ()
                or not np.issubdtype(full_expanded.dtype, np.integer)
                or int(full_expanded) != 1
            ):
                raise PersistenceError("Coefficients must declare full_expanded=1.")
            order = coefficients.attrs.get("element_order", 1)
            if order not in (1, 2):
                raise PersistenceError("Invalid coefficient element order.")
            expected_space = coefficient_space(mesh["dimension"], order)
            space = scalar_text_attribute(coefficients, "space")
            if space != expected_space:
                raise PersistenceError(
                    f"Coefficient space {space!r} is incompatible with the case mesh."
                )
            expected_dofs = coefficient_count(mesh, order)
            if coefficient_values.shape[1] != expected_dofs:
                raise PersistenceError(
                    "Expanded coefficient count does not match the mesh degree-of-freedom count."
                )
            expected_field_shape = (count, mesh["samples"].shape[0], 3)
            if electric_values.shape != expected_field_shape or magnetic_values.shape != expected_field_shape:
                raise PersistenceError("E/H visualization datasets have the wrong shape.")
            if "primary_unknown" in coefficients:
                primary = read_strings(require_dataset(coefficients, "primary_unknown"))
                if len(primary) != count:
                    raise PersistenceError("primary_unknown has the wrong length.")
            elif "primary_unknown" in coefficients.attrs:
                primary = (scalar_text_attribute(coefficients, "primary_unknown"),) * count
            else:
                raise PersistenceError("Coefficients are missing primary_unknown metadata.")
            powers: NDArray[np.complex128] | None = None
            has_power: NDArray[np.bool_] | None = None
            pml_ratios = None
            metadata = require_group(group, "mode_metadata")
            sampling = read_strings(require_dataset(metadata, "sampling"))
            diagnostics = read_value(metadata["diagnostics"], {})
            if len(sampling) != count or len(diagnostics) != count:
                raise PersistenceError("Invalid number of per-mode diagnostics.")
            if "pml_rms_ratio" in metadata:
                pml_ratios = read_real(require_dataset(metadata, "pml_rms_ratio"))
                if pml_ratios.shape != (count,) or not np.all(np.isfinite(pml_ratios) & (pml_ratios >= 0)):
                    raise PersistenceError("mode_metadata/pml_rms_ratio must contain one nonnegative finite ratio per mode.")
            has_power_dataset = "has_power" in metadata
            power_dataset = "power" in metadata
            if has_power_dataset != power_dataset:
                raise PersistenceError(
                    "mode_metadata must provide has_power and power together."
                )
            if has_power_dataset:
                raw_has_power = np.asarray(
                    require_dataset(metadata, "has_power")[...]
                )
                if (
                    raw_has_power.shape != (count,)
                    or not np.issubdtype(raw_has_power.dtype, np.integer)
                    or not np.all(np.isin(raw_has_power, (0, 1)))
                ):
                    raise PersistenceError(
                        "mode_metadata/has_power must be an integer 0/1 vector of length M."
                    )
                powers = read_complex(require_dataset(metadata, "power"))
                if powers.shape != (count,):
                    raise PersistenceError(
                        "mode_metadata/power must be a complex128 vector of length M."
                    )
                has_power = np.asarray(raw_has_power, dtype=bool)
            points = mesh["points"][:, (0, 2)] if mesh["dimension"] == 2 else mesh["points"]
            samples = mesh["samples"][:, (0, 2)] if mesh["dimension"] == 2 else mesh["samples"]
            field_material = material["epsilon"][mesh["owners"]]
            entries: list[PeriodicMode] = []
            for local in selected:
                global_index = start + local
                electric = read_complex(electric_values[local:local + 1])[0]
                magnetic = read_complex(magnetic_values[local:local + 1])[0]
                coefficient = read_complex(coefficient_values[local:local + 1])[0]
                field_metadata: dict[str, Any] = {
                    "sampling": sampling[local],
                    "time_convention": "exp(+1j*omega*t - 1j*k0*neff*z)",
                    "cell_epsilon_r": material["epsilon"],
                    "cell_mu_r": material["mu"],
                    "cell_pml_fraction": material["pml"],
                    "mesh_element_tags": mesh["optional"].get(
                        "cell_region_id", np.zeros(mesh["cells"].shape[0], dtype=np.int64)
                    ),
                    "physical_names": mesh["physical_names"],
                }
                field_metadata.update(
                    {name: value for name, value in mesh["optional"].items() if name != "cell_region_id"}
                )
                field_metadata["boundary_facets"] = mesh["boundaries"]
                fields = PeriodicSampledFields(
                    samples,
                    {
                        "Ex": electric[:, 0], "Ey": electric[:, 1], "Ez": electric[:, 2],
                        "Hx": magnetic[:, 0], "Hy": magnetic[:, 1], "Hz": magnetic[:, 2],
                    },
                    dimension=mesh["dimension"],
                    mesh_points=points,
                    mesh_cells=mesh["cells"],
                    sample_element_indices=mesh["owners"],
                    material=field_material,
                    metadata=field_metadata,
                )
                power = None
                if powers is not None and has_power is not None and has_power[local]:
                    power = complex(powers[local])
                entries.append(
                    PeriodicMode(
                        neff=complex(self.neff[global_index]),
                        k0=k0,
                        period=mesh["period"],
                        fields=fields,
                        coefficients=coefficient,
                        index=len(entries),
                        polarization=self.polarization[global_index],
                        power=power,
                        direction=self.direction[global_index],
                        normalization=self.normalization[global_index],
                        residual=float(self.residual[global_index]),
                        gauss_residual=(
                            None
                            if self.gauss_residual is None
                            or (self.gauss_available is not None and not self.gauss_available[global_index])
                            else float(self.gauss_residual[global_index])
                        ),
                        pml_fraction=float(self.pml_fraction[global_index]),
                        metadata={
                            **diagnostics[local],
                            "archive_case_index": case,
                            "archive_mode_index": local,
                            **({"pml_rms_ratio": float(pml_ratios[local])} if pml_ratios is not None else {}),
                            "primary_unknown": primary[local],
                            "coefficient_space": text(coefficients.attrs.get("space", "unknown")),
                        },
                    )
                )
            result_metadata: dict[str, Any] = {
                "archive_path": str(self.path),
                "archive_case_index": case,
                "backend": text(group.attrs.get("backend", "unknown")),
                "mesh_element_tags": field_metadata["mesh_element_tags"],
                "physical_names": mesh["physical_names"],
            }
            result_metadata.update(
                {name: value for name, value in mesh["optional"].items() if name != "cell_region_id"}
            )
            result_metadata["boundary_facets"] = mesh["boundaries"]
            result_metadata.update(read_value(group["result_metadata"], {}))
            result = PeriodicModeSet(
                entries,
                frequency=float(self.frequency[case]),
                period=mesh["period"],
                dimension=mesh["dimension"],
                metadata=result_metadata,
            )
            object.__setattr__(result, "_mesh_snapshot", MeshSnapshot(points, mesh["cells"],
                ("x", "z") if mesh["dimension"] == 2 else ("x", "y", "z"), {},
                {"boundary_facets": mesh["boundaries"], "physical_names": mesh["physical_names"]}))
            snapshot = read_value(group["mesh_snapshot"], {"MeshSnapshot": MeshSnapshot}) if "mesh_snapshot" in group else None
            if snapshot is not None:
                object.__setattr__(result, "_mesh_snapshot", snapshot)
            return result


def open_periodic_h5(path: str | os.PathLike[str]) -> PeriodicH5Archive:
    """Open only the archive root and index, returning a lazy reader."""

    return PeriodicH5Archive(path)


def load_periodic_h5(
    path: str | os.PathLike[str],
    modes: int | slice | Iterable[int] | None = None,
) -> PeriodicModeSet | tuple[PeriodicModeSet, ...]:
    """Load one archive; sweeps return one immutable mode set per case."""

    with open_periodic_h5(path) as archive:
        loaded = tuple(archive.load_case(index, modes=modes) for index in range(archive.case_count))
    return loaded[0] if archive.kind == "single" else loaded


def _validate_filter_contract(dataset: h5py.Dataset) -> None:
    if (
        dataset.compression != "gzip"
        or dataset.compression_opts != 4
        or not dataset.shuffle
        or not dataset.fletcher32
        or dataset.chunks is None
        or dataset.chunks[0] != 1
    ):
        raise PersistenceError(f"{dataset.name} violates the mode-first filter contract.")
    chunk_bytes = int(np.prod(dataset.chunks)) * dataset.dtype.itemsize
    if chunk_bytes > 1024 * 1024:
        raise PersistenceError(f"{dataset.name} uses a chunk larger than 1 MiB.")


def validate_periodic_h5(
    path: str | os.PathLike[str], *, deep: bool = False
) -> H5ValidationReport:
    """Validate schema/index data and optionally every referenced heavy dataset."""

    with open_periodic_h5(path) as archive:
        if deep:
            with read_archive(archive.path, family="periodic_modes", archive_id=archive.archive_id) as handle:
                for case in range(archive.case_count):
                    group = require_group(require_group(handle, "cases"), f"{case:06d}")
                    coefficients = require_group(group, "coefficients")
                    visualization = require_group(group, "visualization")
                    _validate_filter_contract(require_dataset(coefficients, "values"))
                    _validate_filter_contract(require_dataset(visualization, "E"))
                    _validate_filter_contract(require_dataset(visualization, "H"))
                    archive.load_case(case)
        return H5ValidationReport(
            path=archive.path,
            schema_major=archive.schema_major,
            schema_minor=archive.schema_minor,
            case_count=archive.case_count,
            mode_count=archive.mode_count,
            deep=bool(deep),
        )


__all__ = [
    "H5ValidationReport",
    "PeriodicH5Archive",
    "load_periodic_h5",
    "open_periodic_h5",
    "save_periodic_h5",
    "save_periodic_sweep_h5",
    "validate_periodic_h5",
]
