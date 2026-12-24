"""Lagrange geometry on simplex meshes with independent field spaces.

The mesh keeps its vertex topology. Each non-affine node is identified by
its integer barycentric weights, encoded as a sorted multiset of vertex IDs.
For instance (i, i, j) is the cubic node one third of the way from i to j.
Storing offsets from linear interpolation keeps the common straight mesh cheap.
"""

from dataclasses import dataclass, replace
from functools import cached_property, wraps
from itertools import combinations_with_replacement, product
from math import factorial

import numpy as np
from scipy.spatial import cKDTree
from skfem import MeshTet, MeshTri
from skfem.mapping import MappingAffine

from fem.common.errors import MeshError


class _InvalidJacobian(MeshError):
    """A CAD projection folded a previously valid linear cell."""


def retry_curved_mesh(build):
    """Regenerate the full tagged mesh on a finer CAD discretization after a fold."""

    @wraps(build)
    def generate(*args, **kwargs):
        for density in (24, 32):
            try:
                return build(*args, **kwargs, _curve_density=density)
            except _InvalidJacobian:
                continue
        return build(*args, **kwargs, _curve_density=44)

    return generate


def read_geometry(gmsh, dim, order, origin, scale):
    """Elevate after all topology and boundary tags have been read, before closing Gmsh."""
    if order == 1 or not any(
        gmsh.model.getType(d, tag) not in ("Line", "Plane")
        for axis in range(1, dim)
        for d, tag in gmsh.model.getEntities(axis)
    ):
        return None
    api = gmsh.model.mesh
    api.setOrder(order)
    kind = api.getElementType("Triangle" if dim == 2 else "Tetrahedron", order)
    _, _, _, count, local, corners = api.getElementProperties(kind)
    cells = api.getElementsByType(kind)[1].reshape(-1, count)
    if not len(cells):
        raise MeshError(f"Gmsh did not produce Q{order} geometry.")
    tags, coords, _ = api.getNodes(returnParametricCoord=False)
    ids = np.argsort(tags)
    points = coords.reshape(-1, 3)[ids, :dim]
    cells = np.searchsorted(tags[ids], cells)
    x = local.reshape(-1, dim)
    weights = np.rint(order * np.column_stack((1 - x.sum(axis=1), x))).astype(int)
    # Read the complete element, including cubic face nodes on interior facets.
    keys, values = [], []
    for j in range(corners, count):
        indices = np.repeat(np.arange(corners), weights[j])
        vertices = cells[:, indices]
        delta = points[cells[:, j]] - points[vertices].mean(axis=1)
        active = np.max(abs(delta), axis=1) > 2.0e-13
        if active.any():
            keys.append(np.sort(vertices[active], axis=1))
            values.append(delta[active])
    if not keys:
        return None
    keys, first = np.unique(np.vstack(keys), axis=0, return_index=True)
    used, inverse = np.unique(keys, return_inverse=True)
    return (
        points[used] / scale + origin,
        inverse.reshape(keys.shape),
        np.vstack(values)[first] / scale,
    )


def attach_geometry(mesh, raw):
    """Match corner coordinates after Gmsh renumbering, PEC removal and sheet splitting."""
    if raw is None:
        return mesh
    points, ids, offsets = raw
    tolerance = max(1.0e-12 * np.ptp(mesh.p, axis=1).max(), 8 * np.spacing(abs(mesh.p).max()))
    matches = cKDTree(mesh.p.T).query_ball_point(points, tolerance)
    keys, values = [], []
    for indices, delta in zip(ids, offsets, strict=True):
        unique = sorted(set(indices))
        # Coincident copies on the two sides of a sheet share physical geometry.
        for selection in product(*(matches[i] for i in unique)):
            local = dict(zip(unique, selection, strict=True))
            keys.append(sorted(local[i] for i in indices))
            values.append(delta)
    if not keys:
        return mesh
    geometry = dict(vertices=np.asarray(keys, dtype=np.int32), offsets=np.asarray(values))
    result = with_geometry(mesh, geometry)
    result.mapping().validate()
    return result


def with_geometry(mesh, geometry):
    if geometry is None:
        return mesh
    cls = _CurvedTri if mesh.dim() == 2 else _CurvedTet
    return cls(mesh.p, mesh.t, sort_t=False, affine=False, geometry=geometry)


def cell_measures(mesh):
    """Integrate the coordinate determinant independently of field quadrature."""
    from skfem.quadrature import get_quadrature

    mapping = mesh.mapping()
    if mesh.affine:
        return abs(mapping.detA) / factorial(mesh.dim())
    # On a degree-q simplex the determinant has degree at most dim * (q - 1).
    x, w = get_quadrature(mesh.elem, mesh.dim() * (mapping.order - 1))
    measures = np.empty(mesh.nelements)
    for start in range(0, mesh.nelements, 4096):
        cells = np.arange(start, min(start + 4096, mesh.nelements))
        measures[cells] = abs(mapping.detDF(x, cells)) @ w
    return measures


def section_geometry(mesh, nodes, uv):
    """Restrict the volume map to a planar port in the section's vertex numbering."""
    if not hasattr(mesh, "geometry"):
        return None
    parent = mesh.geometry
    indices = np.full(mesh.nvertices, -1, dtype=int)
    indices[nodes] = np.arange(len(nodes))
    local = indices[parent["vertices"]]
    active = np.all(local >= 0, axis=1)
    if active.any():
        return dict(vertices=local[active], offsets=parent["offsets"][active][:, uv])
    return None


class _Curved:
    def _mapping(self):
        if not hasattr(self, "_cached_mapping"):
            self._cached_mapping = _Mapping(self)
        return self._cached_mapping

    def scaled(self, factors):
        result = super().scaled(factors)
        return replace(
            result, geometry=dict(self.geometry, offsets=self.geometry["offsets"] * factors)
        )


@dataclass(repr=False)
class _CurvedTri(_Curved, MeshTri):
    geometry: dict | None = None


@dataclass(repr=False)
class _CurvedTet(_Curved, MeshTet):
    geometry: dict | None = None


def _terms(entities, nodes, order, npoints):
    """Group nonzero displacements by reference node, with a sparse cell index."""
    marked = np.zeros(npoints, dtype=bool)
    for key in nodes:
        marked[list(key)] = True
    candidates = np.flatnonzero(np.sum(marked[entities], axis=0) >= 2)
    terms = []
    for key in combinations_with_replacement(range(len(entities)), order):
        if key[0] == key[-1]:
            continue
        indices = np.sort(entities[list(key)][:, candidates], axis=0)
        found = [
            (cell, nodes[tuple(row)])
            for cell, row in zip(candidates, indices.T, strict=True)
            if tuple(row) in nodes
        ]
        if found:
            cells, delta = zip(*found, strict=True)
            terms.append((key, np.asarray(cells), np.asarray(delta).T))
    return terms


def _shape(key, X, gradient):
    """Simplex nodal polynomial or its derivative in reference coordinates."""
    order = len(key)
    bary = (1 - X.sum(axis=0), *X)
    value = 1.0
    if gradient:
        slopes = np.vstack((-np.ones(len(X)), np.eye(len(X))))
        derivative = 0.0
    for j, i in enumerate(key):
        n = key[:j].count(i)
        factor = (order * bary[i] - n) / (n + 1)
        if gradient:
            grad = slopes[i].reshape((len(X),) + (1,) * (X.ndim - 1))
            derivative = derivative * factor + value * grad * (order / (n + 1))
        value = value * factor
    return derivative if gradient else value


class _Mapping(MappingAffine):
    """Apply nonlinear corrections only to incident cells and facets."""

    def __init__(self, mesh):
        super().__init__(mesh)
        vertices = mesh.geometry["vertices"]
        self.nodes = dict(zip(map(tuple, vertices), mesh.geometry["offsets"], strict=True))
        self.order = vertices.shape[1]
        self.cells = _terms(mesh.t, self.nodes, self.order, mesh.p.shape[1])
        self._last = None

    @cached_property
    def faces(self):
        return _terms(self.mesh.facets, self.nodes, self.order, self.mesh.p.shape[1])

    def _correct(self, out, X, selected, terms, gradient=False):
        for key, indices, offsets in terms:
            if selected is None:
                target = indices
            else:
                idx = np.searchsorted(indices, selected)
                target = np.flatnonzero(indices[idx.clip(max=len(indices) - 1)] == selected)
                if not len(target):
                    continue
                offsets = offsets[:, idx[target]]
            local = X if X.ndim == 2 else X[:, target]
            shape = _shape(key, local, gradient)
            if gradient:
                if X.ndim == 2:
                    shape = shape[:, None, :]
                out[:, :, target] += offsets[:, None, :, None] * shape
            else:
                out[:, target] += offsets[:, :, None] * shape
        return out

    def F(self, X, tind=None):
        return self._correct(super().F(X, tind), X, tind, self.cells)

    def G(self, X, find=None):
        return self._correct(super().G(X, find), X, find, self.faces)

    def detDG(self, X, find=None):
        B = self.B if find is None else self.B[:, :, find]
        J = self._correct(np.repeat(B[..., None], X.shape[-1], axis=-1), X, find, self.faces, True)
        tangent = J[:, 0] if self.dim == 2 else np.cross(J[:, 0], J[:, 1], axis=0)
        return np.linalg.norm(tangent, axis=0)

    def _jacobian(self, X, tind):
        # Every field basis function requests the same three arrays.
        if self._last is not None and X is self._last[0] and tind is self._last[1]:
            return self._last[2]
        J = self._correct(super().DF(X, tind), X, tind, self.cells, True)
        if self.dim == 2:
            a, b = J[0]
            c, d = J[1]
            adj = np.array([[d, -b], [-c, a]])
        else:
            adj = np.array(
                [np.cross(J[:, i], J[:, j], axis=0) for i, j in ((1, 2), (2, 0), (0, 1))]
            )
        det = np.sum(J[:, 0] * adj[0], axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = J, det, adj / det
        self._last = X, tind, result
        return result

    def DF(self, X, tind=None):
        return self._jacobian(X, tind)[0]

    def detDF(self, X, tind=None):
        return self._jacobian(X, tind)[1]

    def invDF(self, X, tind=None):
        return self._jacobian(X, tind)[2]

    def invF(self, x, tind=None):
        X = super().invF(x, tind)
        for _ in range(15):
            step = np.einsum("ijcq,jcq->icq", self.invDF(X, tind), x - self.F(X, tind))
            X = X + step
            if np.all(abs(step) < 2.0e-12):
                return X
        # Element finders also test points outside the candidate element.
        failed = np.max(abs(step), axis=0) > 1.0e-9
        X[:, failed] = np.nan
        return X

    def validate(self):
        if not self.cells:
            return
        # Compare signs to each individual affine cell. Sorted edge bases use both orientations.
        cells = np.unique(np.concatenate([t[1] for t in self.cells]))
        grid = np.array(list(combinations_with_replacement(range(self.dim + 1), 4)))
        X = np.stack([(grid == i).mean(axis=1) for i in range(1, self.dim + 1)])
        for start in range(0, len(cells), 4096):
            indices = cells[start : start + 4096]
            relative = self.detDF(X, indices) / self.detA[indices, None]
            if not np.all(relative > 1.0e-9):
                raise _InvalidJacobian(
                    "Curved element folds or collapses. Refine the CAD boundary or reduce geometry_tolerance."
                )
        self._last = None
