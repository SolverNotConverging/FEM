"""Display simplex meshes with the same Lagrange coordinate map used for assembly.

Keep the original cells and fields untouched. Only non-affine faces need fine
tessellation. Wireframes follow original edges, never the rendering triangles.
"""

from functools import lru_cache
from itertools import combinations

import numpy as np

from fem.mesh.curved import _shape, _terms


def _controls(points, entities, geometry):
    if geometry is None or not len(entities):
        return []
    vertices = geometry["vertices"]
    nodes = dict(zip(map(tuple, vertices), geometry["offsets"], strict=True))
    return _terms(entities.T, nodes, vertices.shape[1], len(points))


def _active(terms):
    return np.unique(np.concatenate([ids for _, ids, _ in terms]))


def _map(points, entities, terms, active, bary):
    """Sample a set of reference points on each selected edge or triangle."""
    xyz = np.einsum("qi,fid->fqd", bary, points[entities[active]])
    for key, ids, offsets in terms:
        phi = _shape(key, bary[:, 1:].T, False)
        xyz[np.searchsorted(active, ids)] += offsets.T[:, None, :] * phi[None, :, None]
    return xyz


def face_points(points, faces, geometry, bary):
    """Physical points per original face at the specified barycentric coordinates."""
    faces = np.asarray(faces)
    return _map(points, faces, _controls(points, faces, geometry), np.arange(len(faces)), bary)


def _edges(cells):
    cells = np.asarray(cells)
    if cells.shape[1] == 2:
        return cells
    pairs = list(combinations(range(cells.shape[1]), 2))
    edges = cells[:, pairs].reshape(-1, 2)
    return np.unique(np.sort(edges, axis=1), axis=0)


def _edge_positions(geometry):
    # Include all interpolation nodes, even for cubic edges with an inflection.
    t = np.linspace(0.0, 1.0, 4 * geometry["vertices"].shape[1] + 1)
    return np.column_stack((1 - t, t))


def sample_edges(points, cells, geometry=None):
    """Polyline coordinates for triangle/tetrahedron edges or an explicit list of segments."""
    edges = _edges(cells)
    terms = _controls(points, edges, geometry)
    if not terms:
        return points[edges]
    return _map(points, edges, terms, np.arange(len(edges)), _edge_positions(geometry))


def _xyz(points):
    return points if points.shape[1] == 3 else np.column_stack((points, np.zeros(len(points))))


def edge_lines(points, cells, geometry=None):
    """One VTK polyline per mesh edge. Straight edges retain their two endpoints."""
    import pyvista as pv

    edges = _edges(cells)
    terms = _controls(points, edges, geometry)
    lines = []
    if terms:
        curved = _active(terms)
        bary = _edge_positions(geometry)[1:-1]
        local = _map(points, edges, terms, curved, bary)
        interior = np.arange(local.shape[0] * local.shape[1]).reshape(local.shape[:2]) + len(points)
        points = np.vstack((points, local.reshape(-1, points.shape[1])))
        lines.append(
            np.column_stack(
                (np.full(len(curved), len(bary) + 2), edges[curved, 0], interior, edges[curved, 1])
            ).ravel()
        )
        edges = np.delete(edges, curved, axis=0)
    lines.append(np.column_stack((np.full(len(edges), 2), edges)).ravel())
    return pv.PolyData(_xyz(points), lines=np.concatenate(lines))


@lru_cache(maxsize=4)
def _reference_triangles(n):
    """Uniform lattice in the reference triangle, with consistent face orientation."""
    nodes = [(i, j) for i in range(n + 1) for j in range(n + 1 - i)]
    index = {pair: k for k, pair in enumerate(nodes)}
    faces = []
    for i, j in nodes:
        if i + j < n:
            a, b = index[i + 1, j], index[i, j + 1]
            faces.append((index[i, j], a, b))
            if i + j < n - 1:
                faces.append((a, index[i + 1, j + 1], b))
    uv = np.array(nodes) / n
    return np.column_stack((1 - uv.sum(axis=1), uv)), np.asarray(faces)


def triangulate(points, faces, geometry=None, *, values=None, quadratic=None, corner_values=None):
    """Return sampled points, triangles and their original face IDs.

    Optionally return a fourth array of sampled nodal data. For a P2 field,
    quadratic holds the three edge values per triangle in local 01, 12, 02 order.
    For a discontinuous trace use corner_values with one row per face.
    """
    points, faces = np.asarray(points), np.asarray(faces)
    terms = _controls(points, faces, geometry)
    nodes, indices = points, faces
    if corner_values is not None:
        # Keep one-sided traces distinct even at a shared vertex.
        nodes = points[faces].reshape(-1, points.shape[1])
        indices = np.arange(faces.size).reshape(faces.shape)
        values = corner_values.reshape((-1, *corner_values.shape[2:]))
    if not terms and quadratic is None:
        base = nodes, indices, np.arange(len(faces))
        return base if values is None else (*base, values)
    curved = _active(terms) if terms else np.empty(0, int)
    straight = np.delete(np.arange(len(faces)), curved)
    xyz, triangles, parent, data = [nodes], [], [], []
    if values is not None:
        data.append(np.asarray(values))

    def sample(ids, n, controls):
        if not len(ids):
            return
        bary, local = _reference_triangles(n)
        start = sum(map(len, xyz))
        ref = start + np.arange(len(ids))[:, None, None] * len(bary) + local
        triangles.append(ref.reshape(-1, 3))
        parent.append(np.repeat(ids, len(local)))
        p = _map(points, faces, controls, ids, bary)
        xyz.append(p.reshape(-1, points.shape[1]))
        if values is not None:
            weights = bary
            nodal = data[0][indices[ids]]
            if quadratic is not None:
                weights = np.column_stack(
                    (bary * (2 * bary - 1), 4 * bary[:, [0, 1, 0]] * bary[:, [1, 2, 2]])
                )
                nodal = np.concatenate((nodal, quadratic[ids]), axis=1)
            sampled = np.einsum("qi,fi...->fq...", weights, nodal)
            data.append(sampled.reshape((-1, *values.shape[1:])))

    if quadratic is None:
        triangles.append(indices[straight])
        parent.append(straight)
    else:
        sample(straight, 2, [])
    if len(curved):
        sample(curved, 4 * geometry["vertices"].shape[1], terms)
    base = np.concatenate(xyz), np.concatenate(triangles), np.concatenate(parent)
    return base if values is None else (*base, np.concatenate(data))


def triangle_surface(points, faces, geometry=None):
    """Compact surface for VTK. Unused vertices must not affect the camera bounds."""
    import pyvista as pv

    xyz, triangles, parent = triangulate(points, faces, geometry)
    used, local = np.unique(triangles, return_inverse=True)
    return pv.PolyData.from_regular_faces(_xyz(xyz[used]), local.reshape(-1, 3)), parent


def exterior_faces(elements):
    """Original triangular faces on the skin of a tetrahedron selection."""
    # Use the linear topology here, before sampling any curved boundary.
    from skfem import MeshTet
    from skfem.refdom import RefTet

    facets, t2f = MeshTet.build_entities(elements.T, RefTet.facets)
    return facets[:, np.bincount(t2f.ravel()) == 1].T


def _node_offsets(keys, geometry):
    """Look up sparse displacements by sorted global vertex IDs."""
    vertices = geometry["vertices"]
    dtype = np.dtype([(str(i), np.int64) for i in range(keys.shape[1])])

    def records(ids):
        return np.ascontiguousarray(ids, dtype=np.int64).view(dtype).ravel()

    ordered = records(keys)
    requested = records(vertices)
    sort = np.argsort(ordered)
    idx = sort[np.searchsorted(ordered[sort], requested).clip(max=len(keys) - 1)]
    match = ordered[idx] == requested
    offsets = np.zeros((len(keys), 3))
    offsets[idx[match]] = geometry["offsets"][match]
    return offsets


def tetra_grid(
    points, elements, geometry=None, *, values=None, edge_values=None, track_curvature=False
):
    """Native VTK Lagrange tetrahedra. Each input cell retains its ID.

    Optional P1 or P2 field values are evaluated at the geometry nodes. Edge
    values use the global scikit-fem edge numbering.
    """
    import pyvista as pv
    from skfem import MeshTet

    points, elements = np.asarray(points), np.asarray(elements)
    if geometry is None and edge_values is None:
        grid = pv.UnstructuredGrid({pv.CellType.TETRA: elements}, points)
        return grid if values is None else (grid, values)
    mesh = MeshTet(np.ascontiguousarray(points.T), np.ascontiguousarray(elements.T), sort_t=False)
    edges = mesh.edges.T
    n = len(points)
    order = geometry["vertices"].shape[1] if geometry is not None else 2
    if order == 2:
        keys = edges
        connectivity = np.column_stack((elements, n + mesh.t2e.T))
        kind = pv.CellType.QUADRATIC_TETRA
        if values is not None:
            extra = values[edges].mean(axis=1) if edge_values is None else edge_values
    else:
        # VTK orders cubic nodes along 01,12,20,03,13,23, then faces 013,123,023,012.
        faces = mesh.facets.T
        keys = np.vstack((edges[:, [0, 0, 1]], edges[:, [0, 1, 1]], faces))
        a, b = elements[:, [0, 1, 2, 0, 1, 2]], elements[:, [1, 2, 0, 3, 3, 3]]
        ab = n + mesh.t2e.T + (a > b) * len(edges)
        ba = n + mesh.t2e.T + (a < b) * len(edges)
        face_ids = n + 2 * len(edges) + mesh.t2f[[1, 3, 2, 0]].T
        connectivity = np.column_stack(
            (elements, np.stack((ab, ba), axis=2).reshape(-1, 12), face_ids)
        )
        kind = pv.CellType.LAGRANGE_TETRAHEDRON
        if values is not None:
            if edge_values is None:
                extra = values[keys].mean(axis=1)
            else:
                u, v = values[edges].T
                center = 4 * edge_values[mesh.f2e.T].sum(axis=1) - values[faces].sum(axis=1)
                extra = (
                    np.concatenate(
                        (2 * u - v + 8 * edge_values, 2 * v - u + 8 * edge_values, center)
                    )
                    / 9
                )
    nodes = points[keys].mean(axis=1)
    if geometry is not None:
        offsets = _node_offsets(keys, geometry)
        nodes += offsets
    grid = pv.UnstructuredGrid({kind: connectivity}, np.vstack((points, nodes)))
    if track_curvature and order == 3:
        grid.point_data["_curvature"] = np.r_[np.zeros(n), np.linalg.norm(offsets, axis=1)]
    return grid if values is None else (grid, np.concatenate((values, extra)))
