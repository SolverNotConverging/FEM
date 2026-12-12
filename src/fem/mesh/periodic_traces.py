"""Boundary facets and oriented periodic edge correspondences."""
import numpy as np
from numpy.typing import NDArray

from fem.common.errors import MeshError


def dirichlet_facets(mesh, polarization: str) -> NDArray[np.int64]:
    kind = "pec" if polarization == "TE" else "pmc"
    parts = [
        values
        for name, values in mesh.boundary_facets.items()
        if (name == kind or name == f"outer_{kind}") and values.size
    ]
    if not parts:
        return np.empty(0, dtype=np.int64)
    return np.unique(np.concatenate(parts)).astype(np.int64, copy=False)


def periodic_edge_pairs(
    edges: NDArray[np.int64], node_pairs: NDArray[np.int64]
) -> NDArray[np.int64]:
    """Pair translated traces with the sign of the actual master orientation."""
    node_map = {int(slave): int(master) for slave, master in node_pairs}
    if len(node_map) != len(node_pairs) or len(set(node_map.values())) != len(node_map):
        raise MeshError("Periodic trace nodes must have one-to-one correspondence.")
    edge_lookup = {tuple(int(value) for value in edge): index for index, edge in enumerate(edges)}
    result: list[tuple[int, int, int]] = []
    for slave_edge, (first, second) in enumerate(edges):
        if int(first) not in node_map or int(second) not in node_map:
            continue
        mapped = (node_map[int(first)], node_map[int(second)])
        if mapped in edge_lookup:
            master_edge, sign = edge_lookup[mapped], 1
        elif mapped[::-1] in edge_lookup:
            master_edge, sign = edge_lookup[mapped[::-1]], -1
        else:
            raise MeshError("A periodic slave edge has no translated master edge.")
        result.append((slave_edge, master_edge, sign))
    return np.asarray(result, dtype=np.int64).reshape(-1, 3)
