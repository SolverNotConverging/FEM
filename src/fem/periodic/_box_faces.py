"""Identify exterior walls and install translated Gmsh face constraints."""

import numpy as np

from .exceptions import MeshError


def pair_box_faces(gmsh, dimension, entities, widths, periodic_axes):
    """Return wall entities and (slave, master) entity pairs for each axis.

    The OCC meshers place the scaled box's minimum corner at the origin.
    Internal material partitions can split a face into several entities.
    """
    sides = [[{}, {}] for _ in widths]
    tolerance = 2e-6 * max(widths)
    for entity in entities:
        bounds = np.asarray(gmsh.model.getBoundingBox(dimension - 1, entity)).reshape(2, 3)
        for axis, width in enumerate(widths):
            for side, position in enumerate((0, width)):
                if np.all(np.abs(bounds[:, axis] - position) <= tolerance):
                    sides[axis][side][entity] = np.delete(bounds, axis, axis=1)

    walls = set()
    pairs = {}
    for axis, (masters, slaves) in enumerate(sides):
        if axis not in periodic_axes:
            walls.update(masters)
            walls.update(slaves)
            continue
        transform = np.eye(4)
        transform[axis, 3] = widths[axis]
        available = dict(slaves)
        pairs[axis] = []
        for master, bounds in masters.items():
            matches = [
                s
                for s, other in available.items()
                if np.allclose(bounds, other, rtol=0, atol=tolerance)
            ]
            if len(matches) != 1:
                raise MeshError("Periodic face fragments must match after translation.")
            slave = matches[0]
            del available[slave]
            gmsh.model.mesh.setPeriodic(dimension - 1, [slave], [master], transform.ravel())
            pairs[axis].append((slave, master))
        if available or not masters:
            raise MeshError("Periodic faces must have matching nonempty topology.")
    return walls, pairs
