"""Carry individual identities and unresolved subspaces between two samples."""

from operator import eq

import numpy as np

from .core import assign, compare, frame, span_members


def advance(
    previous,
    samples,
    groups,
    sectors,
    threshold,
    next_id,
    ref=None,
    *,
    compatible=None,
    sector_match=eq,
    phase_alignment=True,
):
    """Transport the complete span through a merge, then resume its branches.

    An unresolved vector has no individual ID. Its parent retains IDs in an
    orthonormal reference frame for the following step. Never rotate a physical
    eigenpair just to improve the overlap.
    """
    records = [None] * len(sectors)
    ids = [None] * len(sectors)
    transported = np.array(samples, dtype=complex, copy=True)
    reserved = set()
    matches = {}
    frames = {g[0]: frame(samples[:, g]) for g in groups if len(g) > 1}
    deficient = {j for g in groups if len(g) > 1 and frames[g[0]] is None for j in g}
    if previous is not None:
        old, old_ids, old_sectors = previous
        inner = old.conj().T @ samples
        scores = np.minimum(1.0, abs(inner) ** 2)
        allowed = np.array(
            [
                [key is not None and sector_match(left, right) for right in sectors]
                for left, key in zip(old_sectors, old_ids, strict=True)
            ]
        )
        allowed[:, list(deficient)] = False
        scores[~allowed] = 0.0
        if compatible is not None:
            scores[~compatible] = 0.0
        # Search the union of earlier branches when separate roots coincide.
        # Principal angles are invariant to rotations in the new eigenspace.
        proposals = []
        for group in groups:
            if len(group) == 1:
                continue
            basis = frames[group[0]]
            if basis is None:
                continue
            eligible = allowed[:, group[0]]
            if compatible is not None:
                eligible = eligible & np.any(compatible[:, group], axis=1)
            indices = span_members(old, basis, np.flatnonzero(eligible))
            if indices is None:
                continue
            score, rotation = compare(old[:, indices], samples[:, group])
            if rotation is not None and score >= threshold:
                proposals.append((score, group, indices, basis @ rotation))
        for score, group, indices, aligned in sorted(proposals, key=lambda p: -p[0]):
            if reserved.intersection(indices):
                continue
            reserved.update(indices)
            local = scores[np.ix_(indices, group)]
            links = assign(local, threshold)
            # Report unique vector matches only where the basis is determined.
            # A near 45-degree rotation can give a nominal winner purely
            # through mesh error. Require a margin in both directions.
            resolved = len(links) == len(group) and all(
                local[i, j]
                > max(np.max(np.delete(local[:, j], i)), np.max(np.delete(local[i, :], j))) + 0.05
                for j, i in links.items()
            )
            for j, key in enumerate(group):
                i = indices[links[j]] if resolved else indices[j]
                matches[key] = (i, score, resolved)
                if not resolved:
                    transported[:, key] = aligned[:, j]
        rest = scores.copy()
        rest[list(reserved), :] = 0.0
        rest[:, list(matches)] = 0.0
        for j, i in assign(rest, threshold).items():
            matches[j] = (i, None, True)

    for number, group in enumerate(groups):
        for j in group:
            overlap = span = None
            phase = 1.0 + 0j
            if j in deficient:
                status = "rank_deficient"
            elif j in matches:
                i, span, resolved = matches[j]
                ids[j] = old_ids[i]
                if resolved:
                    overlap = float(scores[i, j])
                    if phase_alignment:
                        phase = complex(np.exp(-1j * np.angle(inner[i, j])))
                    transported[:, j] *= phase
                status = "matched" if resolved else "subspace"
            else:
                ids[j] = next_id
                next_id += 1
                status = "seed" if previous is None else "new"
            records[j] = dict(
                mode_id=ids[j] if status != "subspace" else None,
                tracking_status=status,
                tracking_overlap=overlap,
                tracking_phase=phase,
                subspace_overlap=span,
                reference_case=ref,
                tracking_cluster=number,
                tracking_cluster_size=len(group),
            )
        for j in group:
            records[j]["branch_ids"] = tuple(ids[k] for k in group if ids[k] is not None)
        if records[group[0]]["tracking_status"] == "subspace":
            # Save only small coefficients so an archive can seed the next
            # solve even when no individual native eigenvector has an ID.
            change = np.linalg.lstsq(samples[:, group], transported[:, group], rcond=1e-8)[0]
            for j, column in zip(group, change.T, strict=True):
                records[j]["transport_coefficients"] = column
    return records, (transported, ids, sectors), next_id
