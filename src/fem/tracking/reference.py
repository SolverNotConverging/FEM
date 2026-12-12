"""Pair samples of a solved or archived reference with the current physical mesh."""

import numpy as np
from scipy.spatial import cKDTree

from fem.common.errors import ConfigurationError
from .core import normalize


def points(case):
    x = case[0].fields.coordinates
    return np.column_stack(x) if isinstance(x, tuple) else np.asarray(x)


def validate_reference(previous, current):
    if type(previous) is not type(current) or not len(previous):
        raise ConfigurationError(
            "reference must be a single nonempty mode set from the same solver family."
        )
    a, b = previous.mesh_data, current.mesh_data
    if a is None or b is None or a.axes != b.axes:
        raise ConfigurationError("reference must have compatible mesh axes.")
    bounds = lambda mesh: np.array([mesh.nodes.min(axis=0), mesh.nodes.max(axis=0)])
    if not np.allclose(bounds(a), bounds(b), rtol=1e-7, atol=1e-10 * np.ptp(b.nodes, axis=0).max()):
        raise ConfigurationError("reference and current mesh must cover the same physical domain.")
    if hasattr(current, "kpoint") and tuple(previous.solve_info["periodic_axes"]) != tuple(
        current.solve_info["periodic_axes"]
    ):
        raise ConfigurationError("reference has incompatible periodic axes.")
    if ("port_mesh" in previous.metadata) != ("port_mesh" in current.metadata):
        raise ConfigurationError("A numerical port reference requires another port mode set.")


def sample_indices(previous, current, mask, old_mask):
    """Transfer complex samples by nearest physical point on a different mesh.

    Use the target quadrature for both fields. Never sample a PML or inactive
    cell of the reference. An identical mesh needs no spatial index.
    """
    x, y = points(previous), points(current)
    if x.shape == y.shape and np.array_equal(x, y) and np.array_equal(mask, old_mask):
        return np.flatnonzero(mask)
    valid = np.flatnonzero(old_mask)
    if not len(valid) or not mask.any():
        raise ConfigurationError("No physical samples available for tracking.")
    _, nearest = cKDTree(x[valid]).query(y[mask])
    return valid[nearest]


def restore_frame(reference, samples, scales, phase_alignment):
    """Reconstruct the old gauge, including an unresolved transported span."""
    ids = []
    groups = {}
    native = samples.copy()
    for j, mode in enumerate(reference):
        meta = mode.metadata
        key = meta.get("mode_id", j)
        if meta.get("tracking_status") == "subspace":
            groups.setdefault(tuple(meta["branch_ids"]), []).append(j)
        elif phase_alignment:
            samples[:, j] *= meta.get("tracking_phase", 1.0)
        ids.append(key)
    for branches, group in groups.items():
        if len(group) != len(branches) or any(
            "field_coefficients" not in reference[j].metadata for j in group
        ):
            raise ConfigurationError("The reference is missing part of a transported subspace.")
        change = np.column_stack([reference[j].metadata["field_coefficients"] for j in group])
        samples[:, group] = normalize((native[:, group] * scales[group]) @ change)
        for j, key in zip(group, branches, strict=True):
            ids[j] = key
    known = [i for i in ids if i is not None]
    if len(known) != len(set(known)):
        raise ConfigurationError("reference has duplicate mode IDs.")
    return ids, max(reference.solve_info.get("next_mode_id", 0), max(known, default=-1) + 1)
