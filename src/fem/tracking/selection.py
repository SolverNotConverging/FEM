"""Physical selection shared by NumPy and resident CuPy propagation solves."""

import numpy as np

from fem.common.constants import ETA_0


DIRECTIONS = {
    1: "forward",
    -1: "backward",
    2: "right-decaying",
    -2: "left-decaying",
    0: "indeterminate",
}
CODES = {name: code for code, name in DIRECTIONS.items()}


def direction_codes(power, neff, tolerance, xp=np):
    """Use physical flux first, then spatial decay with exp(-i beta z)."""
    propagating = (xp.abs(power) > np.finfo(float).tiny) & (
        xp.abs(power.real) >= tolerance * xp.abs(power)
    )
    threshold = 1e-10 * xp.maximum(1.0, xp.abs(neff))
    return xp.where(
        propagating,
        xp.where(power.real > 0, 1, -1),
        xp.where(neff.imag < -threshold, 2, xp.where(neff.imag > threshold, -2, 0)),
    )


def classify(power, neff, tolerance):
    code = int(direction_codes(power, neff, tolerance))
    return DIRECTIONS[code], abs(code) == 1


def side(direction):
    """Keep the identity of the outgoing branch as it crosses cutoff."""
    return {"right-decaying": "forward", "left-decaying": "backward"}.get(direction, direction)


def accept_direction(codes, selection):
    valid = abs(codes) == 1 if selection.propagating_only else abs(codes) <= 2
    if selection.direction == "forward":
        return valid & (codes > 0)
    if selection.direction == "backward":
        return valid & (codes < 0)
    return valid


def accept_pml(fraction, growth, selection):
    valid = (fraction >= 0) & (growth >= 0)
    if selection.max_pml_fraction is not None:
        valid &= fraction <= selection.max_pml_fraction
    if selection.max_pml_growth is not None:
        valid &= growth <= selection.max_pml_growth
    return valid


def face_bands(solver, basis, xp=np):
    if not solver.geometry.pmls:
        return {}
    return sample_bands(solver, basis.global_coordinates() / solver.k0, abs(basis.dx), xp)


def sample_bands(solver, coordinates, weights, xp=np):
    geometry = solver.geometry
    if not any(p.sigma_max > 0 for p in geometry.pmls):
        return {}
    depths = {}
    for layer in geometry.pmls:
        for side in layer.sides(solver._pml_axes):
            axis = solver._pml_axes.index(side[0])
            lo, hi = getattr(geometry, side[0] + "_span")
            distance = coordinates[axis] - lo if side[1] == "-" else hi - coordinates[axis]
            depths[side] = (1.0 - distance / layer.thickness, layer)
    bands = {}
    for side, (depth, layer) in depths.items():
        if layer.sigma_max == 0:
            continue
        # A Cartesian corner stretches in two directions. Measure each face
        # across the same physical aperture at its entrance and termination.
        aperture = np.ones(depth.shape, dtype=bool)
        for other, (other_depth, _) in depths.items():
            if other[0] != side[0]:
                aperture &= other_depth <= 0
        inner = weights * (aperture & (depth > 0) & (depth < 0.2))
        outer = weights * (aperture & (depth >= 0.8))
        if inner.sum() and outer.sum():
            bands[side] = (xp.asarray(inner / inner.sum()), xp.asarray(outer / outer.sum()))
    return bands


def rms_ratio(bands, *, primary=None, electric=None, magnetic=None, xp=np):
    """Largest outer/inner RMS ratio on an excited face; zero for negligible fields."""
    ratio = 0.0
    for side, (inner, outer) in bands.items():
        if primary is not None:
            density = abs(primary) ** 2
        else:
            # Tangential field components are continuous at a Cartesian stretch.
            tangents = [i for i in range(3) if "xyz"[i] != side[0]]
            density = (abs(electric[tangents]) ** 2 + abs(ETA_0 * magnetic[tangents]) ** 2).sum(
                axis=0
            )
        entrance, wall = (inner * density).sum(), (outer * density).sum()
        floor = xp.maximum(np.finfo(float).tiny, 1e-12 * density.max())
        face_ratio = xp.where(wall > floor, xp.sqrt(wall / xp.maximum(entrance, floor)), 0.0)
        ratio = xp.maximum(ratio, face_ratio)
    return ratio


def waveguide_pml(solver, coords, weights, fields, physical):
    """Energy-like PML fraction and maximum growth of tangential fields."""
    if not solver.geometry.pmls:
        return {}
    bands = sample_bands(solver, coords, weights)
    e, h = np.moveaxis(fields[..., :3], -1, 0), np.moveaxis(fields[..., 3:], -1, 0)
    energy = weights * (abs(e) ** 2 + abs(ETA_0 * h) ** 2).sum(axis=0)
    return dict(
        pml_fraction=float(
            energy[~physical.astype(bool)].sum() / max(energy.sum(), np.finfo(float).tiny)
        ),
        pml_rms_ratio=float(rms_ratio(bands, electric=e, magnetic=h)),
    )
