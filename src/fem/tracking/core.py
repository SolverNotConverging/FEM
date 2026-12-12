"""Small, rank-checked linear algebra shared by modal solvers."""

import numpy as np
from scipy.optimize import linear_sum_assignment


def hermitian(a):
    return (a + a.conj().T) / 2


def default_gap(order):
    """Search window in the solver's spectral coordinate, not a residual limit."""
    return 1e-4 if order == 1 else 1e-5


def clusters(values, tolerance, sectors=None, *, pair_windows=None, period=None):
    """Complete-link groups. A chain of small gaps cannot bridge distinct branches."""

    def distance(delta):
        if period is None:
            return abs(delta)
        return abs(delta - period * np.rint(delta.real / period))

    groups = []
    for i, z in enumerate(values):
        for group in groups:
            if sectors is not None and sectors[i] != sectors[group[0]]:
                continue
            if all(
                distance(values[j] - z)
                <= (tolerance if pair_windows is None else pair_windows[i, j])
                * max(1.0, abs(z), abs(values[j]))
                for j in group
            ):
                group.append(i)
                break
        else:
            groups.append([i])
    return groups


def normalize(samples):
    return samples / np.maximum(np.linalg.norm(samples, axis=0), np.finfo(float).tiny)


def frame(samples):
    """Thin polar factor. Rank loss must never manufacture missing partners."""
    u, s, vh = np.linalg.svd(samples, full_matrices=False)
    if len(s) < samples.shape[1] or not len(s) or s[-1] <= 1e-8 * s[0]:
        return None
    return u @ vh


def span_members(previous, basis, eligible):
    """Find a unique set of previous columns projecting onto an orthonormal block."""
    size = basis.shape[1]
    active = np.asarray(eligible, dtype=int)
    if len(active) < size:
        return None
    if len(active) == size:
        return list(map(int, active))
    power = np.sum(abs(previous[:, active].conj().T @ basis) ** 2, axis=1)
    order = np.argsort(-power, kind="stable")
    if power[order[size - 1]] - power[order[size]] < 1e-6:
        return None
    return sorted(map(int, active[order[:size]]))


def compare(left, right):
    """Worst squared principal cosine and right-to-left unitary transport."""
    if left.shape != right.shape:
        return 0.0, None
    a, b = frame(left), frame(right)
    if a is None or b is None:
        return 0.0, None
    u, s, vh = np.linalg.svd(b.conj().T @ a)
    return min(1.0, float(s[-1] ** 2)), u @ vh


def assign(scores, threshold):
    """A rejected edge must not prevent another mode taking a valid match."""
    eligible = np.where(scores >= threshold, scores, 0.0)
    old, new = linear_sum_assignment(-eligible)
    return {int(j): int(i) for i, j in zip(old, new, strict=True) if eligible[i, j] > 0}


def branch_columns(rows, reports):
    """Place valid matches in a common set of columns without changing spectral rank."""
    if not reports or not all("mode_tracking" in report for report in reports):
        return None
    ids = [[entry["mode_id"] for entry in report["mode_tracking"]] for report in reports]
    labels = sorted({key for row in ids for key in row if key is not None})
    columns = {key: i for i, key in enumerate(labels)}
    unresolved = []
    values = np.ma.masked_all((len(rows), len(labels)), dtype=np.asarray(rows[0]).dtype)
    for i, (row, keys) in enumerate(zip(rows, ids, strict=True)):
        for value, key in zip(row, keys, strict=True):
            if key is not None:
                values[i, columns[key]] = value
            else:
                unresolved.append((i, value))
    return values, labels, unresolved
