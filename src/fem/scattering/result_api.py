"""Data-only HDF5 persistence for plane-wave solutions."""
from pathlib import Path


from fem.common.contracts import MeshSnapshot
from fem.common.errors import PersistenceError
from fem.common.persistence import atomic_h5, read_value, read_archive, write_envelope, write_value
from .results import ScatteringResult

FAMILY = "plane_wave_scattering"


def save_result(result, path):
    with atomic_h5(path) as handle:
        write_envelope(handle, family=FAMILY, kind="single", dimension=result.dimension)
        handle.attrs["frequency"] = result.frequency
        write_value(handle, "result", result)
    return Path(path).expanduser().resolve()


def load_result(path):
    with read_archive(path, family=FAMILY) as handle:
        result = read_value(handle["result"], {"ScatteringResult": ScatteringResult,
                                              "MeshSnapshot": MeshSnapshot})
        if (not isinstance(result, ScatteringResult) or result.dimension != handle.attrs["dimension"]
                or result.frequency != handle.attrs["frequency"]
                or len(result.mesh_data.axes) != result.dimension):
            raise PersistenceError("Invalid plane-wave result.")
        return result
