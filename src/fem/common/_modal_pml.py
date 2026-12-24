"""Configure a modal absorber and check matched complex indices on one mesh."""

from copy import copy
from dataclasses import asdict, replace

import numpy as np
from scipy.optimize import linear_sum_assignment

from .constants import ETA_0
from .errors import ConfigurationError, SolverError
from .pml import AutoModalPML
from .validation import finite_real, positive_integer, positive_real


def automatic_profile(solver, thickness, order, direction, target, relative, absolute, checks):
    order = positive_integer(order, "PML order")
    target = positive_real(target, "target_reflection")
    relative = finite_real(relative, "neff_relative_tolerance")
    absolute = finite_real(absolute, "neff_absolute_tolerance")
    checks = positive_integer(checks, "max_pml_checks")
    if target >= 1:
        raise ConfigurationError("target_reflection must lie strictly between zero and one.")
    if min(relative, absolute) < 0 or max(relative, absolute) == 0:
        raise ConfigurationError("Effective-index tolerances must be nonnegative with one positive.")
    geometry = solver.geometry
    index = np.sqrt(np.max(np.abs(geometry.background.eps_r)) * np.max(np.abs(geometry.background.mu_r)))
    wavelength = solver.wavelength / index
    if isinstance(thickness, str) and thickness == "auto":
        width = wavelength / 3
        for side in AutoModalPML.sides_for_direction(direction, solver._pml_axes):
            axis = solver._pml_axes.index(side[0])
            lo, hi = getattr(geometry, side[0] + "_span")
            width = min(width, (hi - lo) / 4)
            for item in (*geometry.regions, *geometry.boundaries):
                if getattr(item, "material", None) == geometry.background:
                    continue
                bounds = item.shape.bounds if hasattr(item.shape, "bounds") else item.shape.x
                gap = bounds[2*axis] - lo if side[1] == "-" else hi - bounds[2*axis + 1]
                if gap > 0:
                    width = min(width, gap / 2)
            for other in geometry.pmls:
                opposite = side[0] + ("+" if side[1] == "-" else "-")
                if opposite in other.sides(solver._pml_axes):
                    width = min(width, (hi - lo - other.thickness) / 2)
    else:
        width = positive_real(thickness, "PML thickness")
    # Normal-incidence round trip through s = 1 - i sigma (x/d)^order.
    strength = -(order + 1) * np.log(target) * wavelength / (4 * np.pi * width)
    spec = AutoModalPML(width, order, strength, direction, reference_frequency=solver.frequency,
                        relative_tolerance=relative, absolute_tolerance=absolute, max_checks=checks)
    spec.sides(solver._pml_axes)
    return spec


def material_geometry(solver, strength_step=None):
    geometry = solver.geometry
    if not any(isinstance(p, AutoModalPML) for p in geometry.pmls):
        return geometry
    if strength_step is None:
        strength_step = solver._pml_strength_step
    applied = copy(geometry)
    applied.pmls = [
        p.applied(solver.frequency, strength_step) if isinstance(p, AutoModalPML) else p
        for p in geometry.pmls
    ]
    return applied


def physical_quadrature(solver, result):
    fields = result[0].fields
    coordinates = fields.coordinates
    if isinstance(coordinates, tuple):
        coordinates = np.column_stack(coordinates)
    physical = np.ones(len(coordinates), dtype=bool)
    for pml in solver.geometry.pmls:
        for side in pml.sides(solver._pml_axes):
            x = coordinates[:, solver._pml_axes.index(side[0])]
            lo, hi = getattr(solver.geometry, side[0] + "_span")
            physical &= x >= lo + pml.thickness if side[1] == "-" else x <= hi - pml.thickness
    if fields.metadata.get("sampling") == "element-quadrature":
        weights = abs(solver.system.basis.dx).ravel()
    else:
        # Automatic PML trials precede the result snapshot. Both polarizations
        # of a periodic solve share this physical mesh and its cell measures.
        from fem.mesh.curved import cell_measures
        weights = cell_measures(solver.mesh_data.mesh)
    return physical, weights


def _physical_samples(solver, result):
    return weighted_field_samples(result, *physical_quadrature(solver, result))


def weighted_field_samples(result, physical, weights, *, normalize=True, sample_indices=None):
    """Weighted E/H columns on the physical part of a common mesh."""
    weights = np.sqrt(weights[physical])
    points = physical if sample_indices is None else sample_indices
    components = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")
    samples = np.empty((weights.size * len(components), len(result)), dtype=complex, order="F")
    for index, mode in enumerate(result):
        column = samples[:, index]
        for row, name in zip(column.reshape(len(components), weights.size), components, strict=True):
            np.multiply(weights, mode.fields.values[name][points], out=row)
            if name.startswith("H"):
                row *= ETA_0
        if normalize:
            norm = np.linalg.norm(column)
            if norm:
                column /= norm
    return samples


def matched_subspace_overlaps(original, values, first, second):
    """Compare aligned mode samples, allowing rotations in degenerate eigenspaces."""
    from fem.tracking.core import compare
    scores = np.abs(np.einsum("ij,ij->j", first.conj(), second))
    # Equal eigenvalues admit arbitrary basis rotations. Compare the span of
    # each matched degenerate cluster, preserving multiplicity.
    remaining = set(range(len(original)))
    while remaining:
        i = min(remaining)
        cluster = sorted(j for j in remaining
                         if np.isclose(original[j], original[i], rtol=1e-5, atol=1e-8)
                         and np.isclose(values[j], values[i], rtol=1e-5, atol=1e-8))
        remaining.difference_update(cluster)
        if len(cluster) > 1:
            score, _ = compare(first[:, cluster], second[:, cluster])
            scores[cluster] = np.sqrt(score)
    np.minimum(scores, 1., out=scores)
    return scores


def _compare(before, after, first, second, policies):
    overlaps = np.abs(first.conj().T @ second)
    rows, columns = linear_sum_assignment(-overlaps)
    original = before.neff
    values = after.neff[columns]
    scores = matched_subspace_overlaps(original[rows], values, first[:, rows], second[:, columns])
    old = np.column_stack((original.real, original.imag))
    new = np.column_stack((values.real, values.imag))
    delta = abs(new - old)
    scale = np.maximum(abs(old), abs(new))
    limits = np.minimum.reduce([p.absolute_tolerance + p.relative_tolerance * scale for p in policies])
    passed = (scores >= .9) & np.all(delta <= limits, axis=1)
    return dict(converged=bool(passed.all()), matched_indices=columns.tolist(),
                overlaps=scores.tolist(), real_changes=delta[:, 0].tolist(),
                imag_changes=delta[:, 1].tolist(), mode_converged=passed.tolist(),
                previous_neff=original, matched_neff=values)


def checked_solve(solver, options):
    automatic = [p for p in solver.geometry.pmls if isinstance(p, AutoModalPML)]
    if not automatic:
        return solver._solve_once(**options)
    history = []
    from fem.adaptivity._state import AcceptedState
    original = AcceptedState.capture(solver)
    try:
        if solver._pml_strength_step:
            solver._pml_strength_step = 0
            solver._reassemble_frequency()
        result = solver._solve_once(**options)
        samples = _physical_samples(solver, result)
        for step in range(1, min(p.max_checks for p in automatic) + 1):
            previous_state = AcceptedState.capture(solver)
            previous = material_geometry(solver).pmls
            solver._pml_strength_step = step
            profiles = material_geometry(solver).pmls
            record = dict(step=step, previous_strengths=[p.sigma_max for p in previous],
                          strengths=[p.sigma_max for p in profiles])
            try:
                solver._reassemble_frequency()
                trial = solver._solve_once(**options)
            except SolverError as exc:
                record.update(converged=False, reason=str(exc))
            else:
                trial_samples = _physical_samples(solver, trial)
                record.update(_compare(result, trial, samples, trial_samples, automatic))
                if min(record["overlaps"]) < .9:
                    record["reason"] = "A requested mode could not be matched in the physical region."
            history.append(record)
            if "reason" in record:
                # Publish the last usable operators and fields together.
                previous_state.restore(solver)
                break
            result, samples = trial, trial_samples
            if record["converged"]:
                break
    except Exception:
        original.restore(solver)
        raise
    updated = replace(result, metadata={
        **result.metadata, "pml_history": history, "pml_converged": history[-1]["converged"],
        "pml_profiles": [asdict(p) for p in material_geometry(solver).pmls],
        "pml_tolerances": [(p.relative_tolerance, p.absolute_tolerance) for p in automatic],
    })
    solver.modes = solver._result = updated
    resident = getattr(solver, "_gpu_resident_estimate", None)
    if resident is not None and resident[0] is result:
        solver._gpu_resident_estimate = (updated, *resident[1:])
    return updated
