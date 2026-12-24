"""Network plots and VTK radiation patterns for the shared result viewer."""

import numpy as np
from matplotlib.figure import Figure

from fem.common.errors import ConfigurationError

PATTERNS = {"Directivity": "directivity", "Gain": "gain", "Realized gain": "realized_gain"}
VECTOR_FIELDS = ("Total E", "Total H", "Surface current")
COMPONENTS = ("S-parameters", *VECTOR_FIELDS, *PATTERNS)


def _db(values):
    # Keep an exact zero visible at the plotting floor; raw results retain zero.
    return 20 * np.log10(np.maximum(abs(values), 1e-15))


def _network_scale(quantity):
    if quantity in (None, "dB"):
        return _db, "Magnitude (dB)"
    if quantity == "phase":
        return lambda z: np.angle(z, deg=True), "Phase (degrees)"
    raise ConfigurationError("Select dB or phase for network parameters.")


def plot_sweep(sweep, quantity):
    transform, label = _network_scale(quantity)
    fig = Figure(figsize=(8, 5), layout="constrained")
    channels = sweep.channels
    panels = 2 if len(channels) > 1 else 1
    network = fig.add_subplot(panels, 1, 1)
    f = sweep.frequencies / 1e9
    for (dst, mode), samples in sweep.modal_s_parameters.items():
        for j, (src, launch_mode) in enumerate(channels):
            network.plot(f, transform(samples[:, j]), ".-", label=f"{dst} {mode} ← {src} {launch_mode}")
    network.set(title="S-parameters", ylabel=label, xlabel="Frequency (GHz)")
    network.legend()
    if panels == 2:
        ax = fig.add_subplot(2, 1, 2)
        for i, (name, _) in enumerate(channels):
            ax.plot(f, transform(sweep.active_s_parameters[:, i]), ".-", label=name)
        ax.set(title="Active reflection", ylabel=label, xlabel="Frequency (GHz)")
        ax.legend()
    return fig


def plot_network(case, quantity):
    transform, label = _network_scale(quantity)
    fig = Figure(figsize=(8, 5), layout="constrained")
    ax = fig.subplots()
    names = [f"{p} {m}" for p, m in case.channels]
    keys, rows = zip(*case.modal_s_parameters.items(), strict=True)
    values = transform(np.stack(rows))
    image = ax.imshow(values, cmap="viridis", aspect="auto")
    ax.set(
        xticks=range(len(names)),
        xticklabels=names,
        xlabel="Excited port mode",
        yticks=range(len(keys)),
        yticklabels=[f"{p} {m}" for p, m in keys],
        ylabel="Outgoing mode",
        title=f"S-parameters at {case.frequency / 1e9:.5g} GHz",
    )
    for (i, j), db in np.ndenumerate(values):
        ax.text(
            j,
            i,
            f"{db:.1f}",
            ha="center",
            va="center",
            color="white" if image.norm(db) < 0.5 else "black",
        )
    fig.colorbar(image, ax=ax, label=label)
    if len(names) > 1:
        labels = []
        for (name, _), val in zip(case.channels, case.active_s_parameters, strict=True):
            value = (
                f"{_db(val):.2f} dB ∠ {np.angle(val, deg=True):.1f}°"
                if np.isfinite(val)
                else "undriven"
            )
            labels.append(f"{name}  {value}")
        fig.supxlabel("Active reflection\n" + "     ".join(labels))
    return fig


def _phase_vectors(plotter, case, component, quantity, phase_deg):
    """Connect one live glyph pipeline and return its phase control."""
    from fem.common._vector_plot import phase_glyphs

    if component == "Total E":
        cells, phasors, label = case.mesh_data.elements, case.electric_field, "|E| (V/m)"
    elif component == "Total H":
        if case.magnetic_field is None:
            raise ConfigurationError("Run the antenna solve to obtain the magnetic field.")
        cells, phasors, label = case.mesh_data.elements, case.magnetic_field, "|H| (A/m)"
    else:
        cells, phasors, label = case.current_facets, case.surface_current, "|Js| (A/m)"
    vertices = case.mesh_data.coordinates[cells]
    points = vertices.mean(axis=1) if component == "Surface current" else case.mesh_data.cell_centers
    if component == "Surface current" and case.surface_current_vertices is not None:
        # Sample inside each face so adjacent sides of a sharp edge retain
        # distinct arrows even at coincident mesh vertices.
        from fem.common.tet_hcurl import surface_vector_samples
        points, phasors = surface_vector_samples(case.mesh_data, cells, case.surface_current_vertices)
    return phase_glyphs(plotter, points, phasors, quantity, phase_deg, label=label, name="antenna_vectors")


def draw_3d(
    plotter, case, component, quantity, *, phase_deg=0.0, mesh_overlay=False, material=False,
    pattern=None,
):
    import pyvista as pv
    from fem.common._view_scene import add_3d_overlays

    if component in VECTOR_FIELDS:
        if component == "Surface current":
            cells = case.current_facets
            from fem.common._mesh_display import triangle_surface
            skin, _ = triangle_surface(case.mesh_data.coordinates, cells, case.mesh_data.metadata.get("geometry"))
            plotter.add_mesh(skin, color="silver", opacity=0.22)
        update_phase = _phase_vectors(plotter, case, component, quantity, phase_deg)
        message = add_3d_overlays(
            plotter, case.mesh_data, mesh_overlay=mesh_overlay, material=material
        )
        return message, update_phase
    if component not in PATTERNS:
        raise ConfigurationError(f"Unknown antenna view {component!r}.")
    sphere = pv.Sphere(radius=1.0, theta_resolution=48, phi_resolution=25)
    directions = np.asarray(sphere.points, dtype=float)
    values = (getattr(case.far_field(directions), PATTERNS[component]) if pattern is None
              else pattern[PATTERNS[component]])
    message = ""
    if not np.isfinite(values).all() or not np.any(values):
        plotter.add_text(f"{component}: no measurable power")
    else:
        sphere.points = directions * values[:, None]
        del sphere.point_data["Normals"]
        label = f"{component} (dBi)"
        sphere[label] = 10 * np.log10(np.maximum(values, 1e-15))
        from fem.common._pattern_geometry import add_pattern_geometry, add_pattern_surface

        overlay = False
        if material:
            overlay = add_pattern_geometry(plotter, case, np.max(values))
            if overlay:
                message = "Antenna centred and scaled for display."
            else:
                message = "No antenna material geometry in this result."
        add_pattern_surface(plotter, sphere, directions, scalars=label, overlay=overlay,
                            title=component.replace(" ", "\n") + "\n(dBi)", fmt="%.1f")
    plotter.add_axes()
    return message, None


def plot_result(case, component, quantity, phase_deg):
    if component == "S-parameters":
        return plot_network(case, quantity)
    import pyvista as pv

    plotter = pv.Plotter()
    draw_3d(plotter, case, component, quantity or "real", phase_deg=phase_deg)
    return plotter
