"""Typed HDF5 archive headers, independent of the family-specific field codecs."""

from dataclasses import dataclass
from uuid import UUID, uuid4

import numpy as np

from .errors import PersistenceError


FORMAT = "fem-results"
SCHEMA_MAJOR, SCHEMA_MINOR = 2, 0
SCHEMA = f"{SCHEMA_MAJOR}.{SCHEMA_MINOR}"
EM_CONVENTION = "exp(+i*omega*t)"


@dataclass(frozen=True)
class Family:
    module: str
    dimensions: tuple[int, ...]
    kinds: tuple[str, ...]
    representation: str
    convention: str = EM_CONVENTION


FAMILIES = {
    "eigenfrequency": Family("fem.eigenfrequency", (2, 3), ("modes", "sweep"), "physical-bloch-field"),
    "antenna": Family("fem.antenna", (3,), ("single", "sweep"), "power-waves-and-huygens-currents"),
    "waveguide_modes": Family("fem.waveguide", (1, 2), ("modes", "sweep"), "sampled-fields; exp(-i*beta*z)"),
    "periodic_modes": Family("fem.periodic", (0, 2, 3), ("modes", "sweep"), "periodic-envelope"),
    "plane_wave_scattering": Family("fem.scattering", (2, 3), ("single",), "plane-wave-phasors"),
    "electrostatics": Family("fem.electrostatics", (1, 2, 3), ("potential",),
                             "nodal-potential; nodal-and-cell-fields", "static"),
}


def write_envelope(handle, *, family, kind, dimension, case_count=1):
    spec = FAMILIES[family]
    handle.attrs.update(
        format=FORMAT, schema=SCHEMA, archive_id=uuid4().hex, solver_family=family,
        result_kind=kind, case_count=case_count, units="SI", dimension=dimension,
        time_convention=spec.convention, field_representation=spec.representation,
    )


def _integer(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def validate_envelope(handle, *, family):
    """Validate before accessing fields, including single-case sweeps and mixed meshes."""
    spec = FAMILIES[family]
    expected = {"format": FORMAT, "schema": SCHEMA, "solver_family": family,
                "units": "SI", "time_convention": spec.convention,
                "field_representation": spec.representation}
    attrs = handle.attrs
    for name, value in expected.items():
        actual = attrs.get(name)
        if not isinstance(actual, str) or actual != value:
            raise PersistenceError(f"Incompatible FEM archive: {name} must be {value!r}, "
                                   f"received {actual!r}. Legacy archives are unsupported.")
    archive_id = attrs.get("archive_id")
    try:
        if not isinstance(archive_id, str) or UUID(archive_id).hex != archive_id:
            raise ValueError
    except ValueError as exc:
        raise PersistenceError("Missing or invalid FEM archive_id.") from exc
    kind = attrs.get("result_kind")
    if not isinstance(kind, str) or kind not in spec.kinds:
        raise PersistenceError(f"Unsupported result_kind {kind!r} for {family}.")
    dimension = attrs.get("dimension")
    if (not _integer(dimension) or dimension not in spec.dimensions
            or (dimension == 0 and kind != "sweep")):
        raise PersistenceError("Invalid archive mesh dimension.")
    count = attrs.get("case_count")
    if not _integer(count) or count < 1 or (kind != "sweep" and count != 1):
        raise PersistenceError("Invalid archive case_count.")
    has_cases = kind == "sweep" or family in ("periodic_modes", "eigenfrequency")
    if has_cases != ("cases" in handle) or (has_cases and len(handle["cases"]) != count):
        raise PersistenceError("The archive case collection does not match its header.")
