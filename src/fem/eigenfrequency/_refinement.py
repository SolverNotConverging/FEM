"""Compare complex resonances on distinct meshes of one geometry."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from fem.common._modal_pml import matched_subspace_overlaps, weighted_field_samples


def mesh_match(coarse, fine):
    """Pair coarse centroids with the nearest finer samples, weighted by cell volume."""
    vertices = coarse.nodes[coarse.elements]
    weights = abs(np.linalg.det(vertices[:, 1:] - vertices[:, :1]))
    points = fine.nodes[fine.elements].mean(axis=1)
    nearest = cKDTree(points).query(vertices.mean(axis=1))[1]
    return weights, nearest


def frequency_changes(old, new, match, tolerance):
    """Match by polarization, frequency and fields, allowing degenerate rotations."""
    weights, nearest = match
    first = weighted_field_samples(old, slice(None), weights)
    # Sample the fine fields at the matched cells. Repeated fine indices can
    # occur at grading transitions, so assign coarse weights after gathering.
    second = weighted_field_samples(new, slice(None), np.ones(len(new.mesh_data.elements))).reshape(
        6, -1, len(new)
    )[:, nearest, :]
    second = (second * np.sqrt(weights)[None, :, None]).reshape(-1, len(new))
    second /= np.maximum(np.linalg.norm(second, axis=0), np.finfo(float).tiny)
    overlap = np.minimum(1.0, abs(first.conj().T @ second))
    delta = new.frequencies[None, :] - old.frequencies[:, None]
    scale = np.maximum(abs(old.frequencies), 1.0)
    cost = abs(delta) / scale[:, None] + tolerance * (1 - overlap)
    for i, left in enumerate(old):
        for j, right in enumerate(new):
            if left.polarization != right.polarization:
                cost[i, j] = np.inf
    try:
        rows, cols = linear_sum_assignment(cost)
    except ValueError:
        return dict(mesh_converged=False, mesh_frequency_changes=None, mesh_field_overlaps=None)
    # Store changes in the final result's mode order.
    rows = rows[np.argsort(cols)]
    change = new.frequencies - old.frequencies[rows]
    matched = matched_subspace_overlaps(
        old.frequencies[rows], new.frequencies, first[:, rows], second
    )
    # At Gamma the transverse directions are not uniquely specified.
    static = (new.frequencies == 0) & (old.frequencies[rows] == 0)
    converged = (
        np.all(abs(change) <= tolerance * scale[rows])
        and np.all(
            abs(change.imag)
            <= np.maximum(tolerance * abs(old.frequencies[rows].imag), 1e-12 * scale[rows])
        )
        and np.all(static | (matched >= 0.9))
    )
    return dict(
        mesh_converged=bool(converged),
        mesh_frequency_changes=tuple(map(complex, change)),
        mesh_field_overlaps=tuple(map(float, matched)),
    )
