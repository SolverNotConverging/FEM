"""Complex Bloch constraints on matching scalar and tangential traces."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from fem.common.errors import MeshError
from fem.mesh.periodic_traces import periodic_edge_pairs
from fem.periodic.periodic import trace_dof_pairs


class PotentialGauge:
    """Remove one constant potential per unanchored connected Bloch component."""

    def __init__(self, mesh, pairs, fixed_nodes):
        edges = mesh.edges
        graph = csr_matrix((np.ones(edges.shape[1]), edges), shape=(mesh.nvertices, mesh.nvertices))
        _, labels = connected_components(graph, directed=False)
        self.representatives = np.unique(labels, return_index=True)[1]
        self.anchored = set(labels[fixed_nodes])
        self.links = [np.unique(np.column_stack((labels[s], labels[m])), axis=0) for s, m in pairs]

    def pins(self, phases):
        neighbors = [[] for _ in self.representatives]
        for links, phase in zip(self.links, phases, strict=True):
            for slave, master in links:
                weight = np.exp(-1j * phase)
                neighbors[master].append((slave, weight))
                neighbors[slave].append((master, weight.conjugate()))
        weights = {}
        pins = []
        for root, node in enumerate(self.representatives):
            if root in weights:
                continue
            weights[root] = 1.0
            pending = [root]
            free = True
            while pending:
                component = pending.pop()
                free &= component not in self.anchored
                for neighbor, phase in neighbors[component]:
                    value = weights[component] * phase
                    if neighbor in weights:
                        free &= abs(value - weights[neighbor]) < 1e-14
                    else:
                        weights[neighbor] = value
                        pending.append(neighbor)
            if free:
                pins.append(node)
        return np.asarray(pins, dtype=int)


def seam_nodes(data, axes):
    points = data.mesh.p.T
    tolerance = 2e-8 * np.ptp(points, axis=0).max()
    matches = []

    def vertices(axis, side):
        facets = data.boundary_facets[f"axis{axis}{side}"]
        return np.unique(data.mesh.facets[:, facets])

    for axis in axes:
        masters, slaves = vertices(axis, "-"), vertices(axis, "+")
        if not len(masters) or len(masters) != len(slaves):
            raise MeshError("Incomplete translated periodic trace.")
        tangential = np.delete(points, axis, axis=1)
        distance, index = cKDTree(tangential[masters]).query(tangential[slaves])
        if np.max(distance) > tolerance or len(np.unique(index)) != len(masters):
            raise MeshError("Incomplete translated periodic trace.")
        matches.append((slaves, masters[index]))
    return matches


def trace_constraints(basis, node_pairs, *, vector=False):
    constraints = []
    for slaves, masters in node_pairs:
        if vector:
            edges = periodic_edge_pairs(basis.mesh.edges.T, np.column_stack((slaves, masters)))
            if basis.edge_dofs.shape[0] == 1:
                constraints.append(
                    (basis.edge_dofs[0, edges[:, 0]], basis.edge_dofs[0, edges[:, 1]], edges[:, 2])
                )
                continue
            if np.any(edges[:, 2] != 1):
                raise MeshError("Quadratic periodic traces require matching vertex order.")
        slave, master = trace_dof_pairs(basis, slaves, masters)
        constraints.append((slave, master, np.ones(len(slave))))
    return constraints


def prolongation(size, constraints, phases, fixed):
    # Each coefficient equals its parent times a complex weight. An intersection
    # of faces must have the same product along every path to the master.
    parents = np.arange(size)
    weights = np.ones(size, dtype=complex)

    def root(i):
        if parents[i] != i:
            parent = parents[i]
            parents[i] = root(parent)
            weights[i] *= weights[parent]
        return parents[i]

    for (slaves, masters, signs), phase in zip(constraints, phases, strict=True):
        for slave, master, multiplier in zip(
            slaves, masters, signs * np.exp(-1j * phase), strict=True
        ):
            left, right = root(slave), root(master)
            ratio = multiplier * weights[master] / weights[slave]
            if left != right:
                parents[left], weights[left] = right, ratio
            elif abs(ratio - 1) > 1e-8:
                raise MeshError("Inconsistent Bloch phase around a periodic seam.")
    for i in np.flatnonzero(parents != np.arange(size)):
        root(i)
    roots, columns = np.unique(parents, return_inverse=True)
    keep = ~np.isin(roots, parents[fixed])
    rows = np.flatnonzero(keep[columns])
    return csr_matrix(
        (weights[rows], (rows, np.cumsum(keep)[columns[rows]] - 1)),
        shape=(size, np.count_nonzero(keep)),
    )
