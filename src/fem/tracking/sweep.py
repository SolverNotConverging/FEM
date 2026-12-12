"""Continuation on a shared mesh, independent of the order of numerical solves."""

from dataclasses import replace

import numpy as np

from fem.common._modal_pml import physical_quadrature, weighted_field_samples
from .reference import points, restore_frame, sample_indices, validate_reference
from .core import clusters
from .continuation import advance
from .selection import side


def _mask(solver, case):
    centres = points(case)
    physical = np.ones(len(centres), dtype=bool)
    if hasattr(case, "kpoint"):
        for side_name, p in solver._profiles.items():
            x = centres[:, case.mesh_data.axes.index(side_name[0])]
            lo, hi = getattr(solver, side_name[0] + "_range")
            physical &= x >= lo + p.thickness if side_name[1] == "-" else x <= hi - p.thickness
    else:
        for pml in solver.geometry.pmls:
            for face in pml.sides(solver._pml_axes):
                x = centres[:, solver._pml_axes.index(face[0])]
                lo, hi = getattr(solver.geometry, face[0] + "_span")
                physical &= x >= lo + pml.thickness if face[1] == "-" else x <= hi - pml.thickness
        physical &= np.asarray(case[0].fields.metadata.get("active_elements", True), dtype=bool)
    return physical


def _samples(solver, case, reference=None):
    """Compare Bloch-periodic parts on k paths and physical waves on frequency paths."""
    if hasattr(case, "kpoint"):
        mesh = case.mesh_data
        vertices = mesh.nodes[mesh.elements]
        weights = abs(np.linalg.det(vertices[:, 1:] - vertices[:, :1]))
        physical = _mask(solver, case)
    else:
        physical, weights = physical_quadrature(solver, case)
        physical &= np.asarray(case[0].fields.metadata.get("active_elements", True), dtype=bool)
    source = case if reference is None else reference
    indices = (
        np.flatnonzero(physical)
        if reference is None
        else sample_indices(reference, case, physical, _mask(solver, reference))
    )
    samples = weighted_field_samples(
        source, physical, weights, sample_indices=indices, normalize=False
    )
    scales = np.maximum(np.linalg.norm(samples, axis=0), np.finfo(float).tiny)
    samples /= scales
    if hasattr(source, "kpoint"):
        angle = np.zeros(len(indices))
        for axis, k in zip(solver.periodic_axes, source.kpoint, strict=True):
            lo, hi = getattr(solver, axis + "_range")
            angle += (
                k * (points(source)[indices, source.mesh_data.axes.index(axis)] - lo) / (hi - lo)
            )
        samples.reshape(6, -1, len(source))[:] *= np.exp(2j * np.pi * angle)[None, :, None]
    elif hasattr(source, "period"):
        # Include the longitudinal phase in the overlap. The envelope alone
        # changes gauge when beta crosses a reciprocal lattice boundary.
        z = points(source)[indices, -1] - solver.z_range[0]
        samples.reshape(6, -1, len(source))[:] *= np.exp(-1j * np.outer(z, source.beta.real))[
            None, :, :
        ]
    return samples, scales


def _sector(mode):
    meta = getattr(mode, "metadata", {})
    # Mirror partners share a representation. A mesh may resolve one basis
    # and split the next, so compare the full multiplet before assigning IDs.
    label = meta.get("symmetry_irrep")
    return (side(getattr(mode, "direction", meta.get("direction"))), mode.polarization, label)


def _match_sector(left, right):
    # An untracked seed has no symmetry label. Only conflicting known
    # representations rule out continuation within the same direction and polarization.
    return left[:2] == right[:2] and (None in (left[2], right[2]) or left[2] == right[2])


def _partition(case, gap):
    # Keep sectors independent even at a coincidence of squared eigenvalues.
    if "degenerate_cluster" in case[0].metadata:
        # The vector waveguide has already screened candidates using CAD
        # symmetry and the measured refinement drift.
        groups = {}
        for j, mode in enumerate(case):
            key = (
                mode.metadata["degenerate_cluster"],
                _sector(mode),
                mode.metadata.get("unresolved_block"),
            )
            groups.setdefault(key, []).append(j)
        return list(groups.values())
    values = case.frequencies if hasattr(case, "kpoint") else case.neff
    period = None
    if case.metadata.get("brillouin_zone") == "first":
        period = 2 * np.pi / (case.period * case[0].k0)
    return clusters(values, gap, [_sector(m) for m in case], period=period)


def _native_probes(solver):
    from fem.waveguide._mode_identity import _sample_operators, detect_symmetry

    symmetry = detect_symmetry(solver, solver._mode_reference[0][2])
    _, operators = _sample_operators(solver, solver.system, symmetry)
    return operators["identity"](solver.coefficients[solver.system.free_dofs])


def sync_reference(solver, result):
    """Carry the published frequency frame over to the next mesh refinement."""
    if solver._mode_reference is None:
        return
    key, state = solver._mode_reference
    samples = state["samples"].copy()
    scales = np.ones(len(result))
    if any(m.tracking.status == "subspace" for m in result):
        # The frequency coefficients act on the original fields, whereas the
        # mesh probes have already been normalized and possibly transported.
        samples = _native_probes(solver)
        scales = np.maximum(np.linalg.norm(samples, axis=0), np.finfo(float).tiny)
        samples /= scales
    ids, next_id = restore_frame(result, samples, scales, True)
    solver._mode_reference = (
        key,
        {**state, "samples": samples, "mode_ids": ids, "next_id": next_id},
    )


def report_native(solver, case):
    """Index a waveguide solve already identified during mesh refinement."""
    state = solver._mode_reference[1]
    keys = ("mode_id", "tracking_status", "tracking_overlap", "subspace_overlap", "branch_ids")
    rows = tuple(
        {
            **{k: m.metadata[k] for k in keys if k in m.metadata},
            "tracking_cluster": m.metadata["degenerate_cluster"],
            "tracking_cluster_size": m.metadata["cluster_size"],
        }
        for m in case
    )
    unresolved = {}
    for i, row in enumerate(rows):
        if row["tracking_status"] == "subspace":
            unresolved.setdefault(row["branch_ids"], []).append(i)
    if unresolved:
        native = _native_probes(solver)
        for group in unresolved.values():
            keys = tuple(state["mode_ids"][i] for i in group)
            change = np.linalg.lstsq(native[:, group], state["samples"][:, group], rcond=1e-8)[0]
            for j, column in zip(group, change.T, strict=True):
                rows[j].update(field_coefficients=column, branch_ids=keys)
    return _publish(case, rows, state["next_id"])


def _publish(case, records, next_id):
    """Keep a compact index in the solve report for lazy charts and archives."""
    if hasattr(case, "kpoint"):
        return replace(
            case,
            solve_info={
                **case.solve_info,
                "mode_tracking": tuple(records),
                "next_mode_id": next_id,
            },
        )
    modes = []
    for mode, row in zip(case, records, strict=True):
        meta = dict(mode.metadata)
        meta.pop("field_coefficients", None)
        modes.append(replace(mode, metadata={**meta, **row}))
    result = replace(
        case,
        modes=tuple(modes),
        metadata={**case.metadata, "mode_tracking": tuple(records), "next_mode_id": next_id},
    )
    object.__setattr__(result, "_mesh_snapshot", case.mesh_data)
    return result


def track_cases(solver, cases, config, reference=None):
    """Follow adjacent samples from an explicit reference or a well-separated seed."""
    gap = config.gap(solver.mesh_data.info.element_order)
    partitions = [_partition(case, gap) for case in cases]
    seed = min(range(len(cases)), key=lambda i: sum(len(g) ** 2 for g in partitions[i]))
    records = [None] * len(cases)
    initial = None
    next_id = 0
    if reference is not None:
        validate_reference(reference, cases[0])
        if hasattr(reference, "kpoint"):
            seed = min(
                range(len(cases)),
                key=lambda i: np.linalg.norm(np.subtract(cases[i].kpoint, reference.kpoint)),
            )
        else:
            seed = min(
                range(len(cases)), key=lambda i: abs(cases[i].frequency - reference.frequency)
            )
        old, scales = _samples(solver, cases[seed], reference)
        ids, next_id = restore_frame(reference, old, scales, config.phase_alignment)
        initial = old, ids, [_sector(m) for m in reference]

    def step(i, previous, next_id, ref):
        case = cases[i]
        samples, scales = _samples(solver, case)
        records[i], state, next_id = advance(
            previous,
            samples,
            partitions[i],
            [_sector(m) for m in case],
            config.overlap_threshold,
            next_id,
            ref,
            sector_match=_match_sector,
            phase_alignment=config.phase_alignment,
        )
        for group in partitions[i]:
            for j in group:
                row = records[i][j]
                if "transport_coefficients" in row:
                    row["field_coefficients"] = row.pop("transport_coefficients") / scales[group]
        return state, next_id

    start, next_id = step(seed, initial, next_id, None)
    for path in (range(seed + 1, len(cases)), range(seed - 1, -1, -1)):
        state, ref = start, seed
        for i in path:
            state, next_id = step(i, state, next_id, ref)
            ref = i
    return [_publish(case, rows, next_id) for case, rows in zip(cases, records, strict=True)]
