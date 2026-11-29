"""Live, fixed-scale views of a modal field through one temporal cycle."""

import numpy as np

from ._vector_plot import cell_vector_samples, draw_vectors, phase_glyphs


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


def line_phase(mode, component, quantity, phase_deg):
    from matplotlib.figure import Figure

    fields = mode.fields
    figure = Figure()
    ax = figure.subplots()
    transverse = component in ("Et", "Ht")
    field_axes = "xy" if transverse else "xyz" if component in ("E", "H") else ""
    points, values = _samples(mode, component, field_axes)
    domain = fields.mesh_points if fields.mesh_points is not None else points
    ax.set_title(f"Mode {mode.index}  ·  {quantity}({component})")
    if transverse:
        points, values = cell_vector_samples(fields, points, values.T)
        unit = "V/m" if component == "Et" else "A/m"
        update = draw_vectors(ax, points, values, domain, quantity=quantity, vertical_axis="y",
                              label=f"|{component}| ({unit})", phase_deg=phase_deg)
        return figure, update

    frame, (lo, hi) = _scalar_frames(values, quantity)
    data = frame(phase_deg)
    ax.set_xlabel("x (m)")
    line, = ax.plot(points[:, 0], data)
    ax.set(ylabel=component, ylim=(lo - .05*hi, 1.05*hi))
    ax.axhline(0., color="0.5", linewidth=.6)
    return figure, lambda angle: line.set_ydata(frame(angle))


def spatial_phase(plotter, mode, component, quantity, phase_deg, axes):
    import pyvista as pv
    from .viewer import _spatial_points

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
