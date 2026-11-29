"""Check net transverse field growth across the excited faces of a modal PML."""

import numpy as np

from fem.common.constants import ETA_0


MAX_RMS_RATIO = 1.1


def face_bands(solver, basis, xp=np):
    geometry = solver.geometry
    if not any(p.sigma_max > 0 for p in geometry.pmls):
        return {}
    coordinates = basis.global_coordinates() / solver.k0
    depths = {}
    for layer in geometry.pmls:
        for side in layer.sides(solver._pml_axes):
            axis = solver._pml_axes.index(side[0])
            lo, hi = getattr(geometry, side[0] + "_span")
            distance = coordinates[axis] - lo if side[1] == "-" else hi - coordinates[axis]
            depths[side] = (1. - distance / layer.thickness, layer)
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
        inner = abs(basis.dx) * (aperture & (depth > 0) & (depth < .2))
        outer = abs(basis.dx) * (aperture & (depth >= .8))
        if inner.sum() and outer.sum():
            bands[side] = (xp.asarray(inner / inner.sum()), xp.asarray(outer / outer.sum()))
    return bands


def rms_ratio(bands, *, primary=None, electric=None, magnetic=None, xp=np):
    """Largest outer/inner RMS ratio on an excited face; zero for negligible fields."""
    ratio = 0.
    for side, (inner, outer) in bands.items():
        if primary is not None:
            density = abs(primary)**2
        else:
            # Tangential field components are continuous at a Cartesian stretch.
            tangents = [i for i in range(3) if "xyz"[i] != side[0]]
            density = (abs(electric[tangents])**2 + abs(ETA_0 * magnetic[tangents])**2).sum(axis=0)
        entrance, wall = (inner * density).sum(), (outer * density).sum()
        floor = xp.maximum(np.finfo(float).tiny, 1e-12 * density.max())
        face_ratio = xp.where(wall > floor, xp.sqrt(wall / xp.maximum(entrance, floor)), 0.)
        ratio = xp.maximum(ratio, face_ratio)
    return ratio
