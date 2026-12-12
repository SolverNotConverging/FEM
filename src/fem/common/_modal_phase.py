"""Live, fixed-scale views of a modal field through one temporal cycle."""

import numpy as np

from ._vector_plot import cell_vector_samples, phase_glyphs


def sample_points(fields):
    coords = fields.coordinates
    if isinstance(coords, tuple):
        if fields.layout == "structured":
            coords = np.meshgrid(*coords)
        return np.column_stack([np.ravel(axis) for axis in coords])
    return np.asarray(coords)


def _samples(mode, component, axes, *, bloch=True):
    fields = mode.fields
    points = sample_points(fields)
    names = [component[0] + axis for axis in axes] if axes else [component]
    values = np.column_stack([
        fields.component(name).ravel() if name in fields.components else np.zeros(len(points))
        for name in names
    ])
    if bloch and fields.metadata.get("field_representation") == "periodic-envelope":
        z0 = fields.mesh_points[:, -1].min()
        values = values * np.exp(-1j * mode.beta * (fields.z - z0))[:, None]
    return points, values


def _scalar_frames(phasors, quantity):
    peak = float(np.linalg.norm(phasors, axis=1).max()) or 1.
    scalar = phasors.shape[1] == 1

    def frame(angle):
        values = phasors * np.exp(1j * np.deg2rad(angle))
        shown = values.real if quantity == "real" else values.imag
        return shown[:, 0] if scalar else np.linalg.norm(shown, axis=1)

    return frame, (-peak if scalar else 0., peak)


def spatial_phase(plotter, mode, component, quantity, phase_deg, axes):
    import pyvista as pv
    from ._view_scene import _spatial_points

    vector = component in ("E", "H", "Et", "Ht")
    field_axes = "xyz" if component in ("E", "H") else "xy" if vector else ""
    points, phasors = _samples(mode, component, field_axes)
    points = _spatial_points(points, axes)
    if vector:
        if len(axes) < 3:
            points, averaged = cell_vector_samples(mode.fields, points, phasors.T)
            phasors = np.asarray(averaged).T
        if phasors.shape[1] == 2:
            phasors = np.column_stack((phasors, np.zeros(len(points))))
        unit = "V/m" if component[0] == "E" else "A/m"
        return phase_glyphs(plotter, points, phasors, quantity, phase_deg,
                            label=f"|{component}| ({unit})", name="modal_vectors")
    frame, limits = _scalar_frames(phasors, quantity)
    cloud = pv.PolyData(points)
    cloud[component] = frame(phase_deg)
    plotter.add_mesh(cloud, scalars=component, clim=limits, cmap="RdBu_r",
                     render_points_as_spheres=True, point_size=6, name="modal_component")

    def update(angle):
        cloud[component][:] = frame(angle)
        cloud.Modified()

    return update
