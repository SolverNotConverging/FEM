"""Bounded numerical workers for angular plots. All VTK operations stay on the UI thread."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Event

import numpy as np


def _directions(dimension):
    if dimension == 2:
        theta = np.linspace(0., 2 * np.pi, 361)
        return np.column_stack((np.cos(theta), np.sin(theta)))
    import pyvista as pv
    return np.asarray(pv.Sphere(radius=1., theta_resolution=48, phi_resolution=25).points, float)


def _evaluate(case, directions, stop):
    """Check cancellation between chunks and compute all three antenna quantities once."""
    antenna = hasattr(case, "far_field")
    if antenna:
        from fem.antenna.visualization import PATTERNS
        result = {name: np.empty(len(directions)) for name in PATTERNS.values()}
    else:
        result = np.empty(len(directions))
    for start in range(0, len(directions), 32):
        if stop.is_set():
            return None
        rows = slice(start, start + 32)
        if antenna:
            data = case.far_field(directions[rows])
            for name in result:
                result[name][rows] = getattr(data, name)
        else:
            result[rows] = case.radar_cross_section(directions[rows])
    return result


class AngularCache:
    """Keep the 3D sphere and the most recent plane cut for the current case."""

    def __init__(self):
        self._pool = None
        self._case = self._cut = self._future = None
        self._data = {}

    def request(self, case, cut=None):
        if case is not self._case:
            self.cancel()
            self._data.clear()
            self._case = case
        if cut != self._cut:
            self.cancel()
            self._cut = cut
        if cut in self._data:
            return self._data[cut]
        if self._future is None:
            if cut is None:
                vectors = _directions(case.dimension)
            else:
                from fem.antenna._polar import directions
                _, vectors = directions(*cut)
                # Sample directly on the requested plane, independently of
                # the coarser tessellation used for the 3D display.
                self._data = {k: v for k, v in self._data.items() if k is None}
            self._stop = Event()
            if self._pool is None:
                self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fem-pattern")
            self._future = self._pool.submit(_evaluate, case, vectors, self._stop)
        if self._future.done():
            future = self._future
            self._future = None
            self._data[cut] = future.result()
        return self._data.get(cut)

    @property
    def ready(self):
        return self._future is None or self._future.done()

    def cancel(self):
        if self._future is not None:
            self._stop.set()
            self._future.cancel()
            self._future = None

    def close(self):
        self.cancel()
        self._case = self._cut = None
        self._data.clear()
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None
