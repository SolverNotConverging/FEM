"""Separate the traces of conducting sheets and numerical ports in a tetrahedral mesh."""

from collections import Counter
from itertools import combinations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from skfem import MeshTet

from fem.common.errors import GeometryError


def sheet_triangles(gmsh, surfaces, volumes, conductors):
    """Collect exposed triangles in the same Gmsh node numbering as solid walls."""
    # A later enclosing volume replaces a sheet in its interior. A substrate
    # ending at a sheet is different: the sheet is a boundary, not embedded.
    # Negative owners denote numerical cuts through the final material layout.
    hidden = set()
    for volume, owner in volumes.items():
        for face in gmsh.model.mesh.getEmbedded(*volume):
            if face in surfaces and (volume in conductors or 0 < surfaces[face] < owner):
                hidden.add(face)
    triangles = {}
    for face, owner in surfaces.items():
        if face in hidden:
            continue
        adjacent = [(3, tag) for tag in gmsh.model.getAdjacencies(*face)[0]]
        if adjacent and all(volume in conductors for volume in adjacent):
            continue
        # An earlier substrate or feed may leave an OCC partition inside
        # one later volume even though both sides now have the same owner.
        neighbors = {volumes[volume] for volume in adjacent}
        if len(adjacent) == 2 and len(neighbors) == 1 and 0 < owner < min(neighbors):
            continue
        _, nodes = gmsh.model.mesh.getElementsByType(2, face[1])
        for triangle in np.sort(nodes.reshape(-1, 3), axis=1):
            triangles[tuple(triangle)] = owner
    return triangles


def _local_faces(raw, used):
    if not raw:
        return {}
    faces = np.asarray(list(raw), dtype=used.dtype)
    local = np.searchsorted(used, faces)
    # Some solid conductor faces lie completely inside metal.
    visible = np.all(used[local.clip(max=len(used) - 1)] == faces, axis=1)
    owners = np.asarray(list(raw.values()))[visible]
    return dict(zip(map(tuple, local[visible]), owners, strict=True))


def _refine_rim(points, cells, labels, sheets, metals, gaps):
    """Make every interior sheet edge splittable, even on a single coarse triangle."""
    incidence = Counter(edge for face in sheets for edge in combinations(face, 2))
    # At a solid wall there is no path around the edge of the sheet. Only
    # the free rim can share a Nédélec DOF between the two sides.
    free = {edge for edge, count in incidence.items() if count == 1}
    free.difference_update(edge for face in metals for edge in combinations(face, 2))
    rim = {v for edge in free for v in edge}
    # A chord joining two rim vertices needs a splittable midpoint. This
    # includes a single edge spanning a feed strip on a port's metal backing.
    cuts = [e for e in incidence if e not in free and rim.issuperset(e)]
    cuts.extend(f for f in sheets if all(e in free for e in combinations(f, 2)))
    if not cuts:
        return points, cells, labels, sheets, metals
    added = {key: i for i, key in enumerate(sorted(cuts), start=len(points))}
    midpoints = [points[list(key)].mean(axis=0) for key in added]

    def split(simplex):
        # All incident cells and their boundary triangles use the same order.
        pieces = [simplex]
        for n in (2, 3):
            for key in combinations(simplex, n):
                if key not in added:
                    continue
                new = []
                for piece in pieces:
                    if all(v in piece for v in key):
                        for v in key:
                            new.append(tuple(added[key] if x == v else x for x in piece))
                    else:
                        new.append(piece)
                pieces = new
        return pieces

    def subdivide(faces):
        return {tuple(sorted(f)): owner for face, owner in faces.items() for f in split(face)}

    marked = np.zeros(len(points), dtype=bool)
    for key in cuts:
        marked[list(key)] = True
    extra, parents = [], []
    for index in np.flatnonzero(marked[cells].sum(axis=1) >= 2):
        first, *rest = split(tuple(cells[index]))
        cells[index] = first
        extra.extend(rest)
        parents.extend([index] * len(rest))
    if not extra:
        raise GeometryError("Sheet triangles do not conform to the volume mesh.")
    source = np.concatenate((np.arange(len(cells)), parents))
    for name, indices in gaps.items():
        gaps[name] = np.flatnonzero(np.isin(source, indices))
    return (
        np.vstack((points, midpoints)),
        np.vstack((cells, extra)),
        labels[source],
        subdivide(sheets),
        subdivide(metals),
    )


def _cut_stars(points, cells, sheets):
    """Give each connected sector of a sheet vertex's incident tetrahedra one ID."""
    marked = np.zeros(len(points), dtype=bool)
    marked[np.asarray(list(sheets))] = True
    touched = np.flatnonzero(marked[cells].any(axis=1))
    # Restrict adjacency construction to the stars, independent of air-box size.
    local = MeshTet(points.T, cells[touched].T, sort_t=True, validate=False)
    faces = local.facets
    free = local.f2t[1] >= 0
    candidates = np.flatnonzero(marked[faces].all(axis=0) & free)
    cuts = [f for f in candidates if tuple(faces[:, f]) in sheets]
    if len(cuts) != len(sheets):
        raise GeometryError("Each exposed sheet triangle must separate two tetrahedra.")
    free[cuts] = False

    # A graph node is a vertex occurrence in a tetrahedron. Link occurrences
    # of the same vertex across every shared face except the sheet itself.
    occurrences = np.flatnonzero(marked[local.t.T])
    rows, columns = np.nonzero(marked[faces] & free)
    vertices = faces[rows, columns]
    adjacent = local.f2t[:, columns]
    offsets = (local.t[:, adjacent] < vertices).sum(axis=0)
    links = np.searchsorted(occurrences, 4 * adjacent + offsets)
    graph = coo_matrix((np.ones(len(rows), dtype=bool), links), shape=(len(occurrences),) * 2)
    count, sector = connected_components(graph, directed=False)

    # Paths around the free rim keep its nodes shared. Interior vertices get
    # independent IDs at identical coordinates, including at sheet junctions.
    original = np.empty(count, dtype=int)
    original[sector] = local.t.T.ravel()[occurrences]
    _, first = np.unique(original, return_index=True)
    duplicate = np.ones(count, dtype=bool)
    duplicate[first] = False
    source = np.concatenate((np.arange(len(points)), original[duplicate]))
    copies = original.copy()
    copies[duplicate] = np.arange(len(points), len(source))
    cells[touched] = local.t.T
    cells[touched[occurrences // 4], occurrences % 4] = copies[sector]
    return source


def sheet_mesh(points, cells, labels, used, raw_sheets, raw_metals, gaps):
    """Retain region and feed ownership while separating the two traces of each sheet."""
    sheets = _local_faces(raw_sheets, used)
    if len(sheets) != len(raw_sheets):
        raise GeometryError("An exposed sheet is missing from the volume mesh.")
    metals = _local_faces(raw_metals, used)
    # A sheet on a solid metal face has only one exposed side. The solid
    # face wins over a numerical cut, e.g. at the end of a thick feed strip.
    for face in sheets.keys() & metals.keys():
        metals[face] = max(metals[face], sheets.pop(face))
    cells = np.sort(cells, axis=1)
    if sheets:
        points, cells, labels, sheets, metals = _refine_rim(
            points, cells, labels, sheets, metals, gaps
        )
        source = _cut_stars(points, cells, sheets)
    else:
        source = np.arange(len(points))
    native = MeshTet(points[source].T, cells.T, sort_t=True)
    boundary = native.boundary_facets()
    originals = np.sort(source[native.facets[:, boundary]].T, axis=1)
    sides = Counter()
    owners = np.zeros(len(boundary), dtype=int)
    for i, face in enumerate(map(tuple, originals)):
        if face in sheets:
            sides[face] += 1
            owners[i] = sheets[face]
        else:
            owners[i] = metals.get(face, 0)
    if any(sides[face] != 2 for face in sheets):
        raise GeometryError("Unable to separate the two sides of a sheet or port cut.")
    surfaces = {int(owner): boundary[owners == owner] for owner in np.unique(owners)}
    return native, surfaces, labels
