"""Matplotlib scalar fields, VTK vector glyphs and bistatic RCS patterns."""
import numpy as np

from fem.common.errors import ConfigurationError
from fem.common._vector_plot import aligned_components, draw_vectors, phase_glyphs

COMPONENTS = ("incident", "total", "scattered", "RCS")
INCIDENT_COLOR = "#bb3557"


def incident_label(direction):
    """Keep propagation unambiguous even when looking along the arrow."""
    for axis, value in zip("XYZ", direction, strict=False):
        if abs(value) == 1:
            return f"Incident wave ({'+' if value > 0 else '−'}{axis})"
    return "Incident wave (" + ", ".join(f"{v:.3g}" for v in direction) + ")"


def orient_rcs(plotter, direction):
    """Open side-on to the wave, including for vertical or oblique incidence."""
    reference = (0., 0., 1.) if abs(direction[2]) < 0.9 else (0., 1., 0.)
    side = np.cross(direction, reference)
    side /= np.linalg.norm(side)
    up = np.cross(side, direction)
    # Tilt around the propagation axis to reveal depth without foreshortening the arrow.
    plotter.view_vector(side + 0.45 * up, viewup=up, render=False)


def _incident_arrow(plotter, direction, surface, radius):
    import pyvista as pv

    # End upstream of both the target and the lobe so the arrow is also
    # visible when the RCS surface is opaque. Propagation points inwards.
    upstream = max(0.425 * radius, -(surface.points @ direction).min())
    length = 0.55 * radius
    tail = -(upstream + 0.08 * radius + length) * direction
    arrow = pv.Arrow(start=tail, direction=direction,
                     scale=length, tip_length=0.31, tip_radius=0.075,
                     shaft_radius=0.022)
    plotter.add_mesh(arrow, name="rcs_incident", color=INCIDENT_COLOR,
                     ambient=0.6, diffuse=0.4, pickable=False)


def field_views(result):
    if result.dimension == 3:
        views = []
        for field in COMPONENTS[:-1]:
            views.append(f"{field.capitalize()} E")
            if field == "incident" or result.scattered_h is not None:
                views.append(f"{field.capitalize()} H")
        views.append("RCS")
        if result.current_facets is not None:
            views.append("Surface current")
        return views
    longitudinal = "H" if result.polarization == "TE" else "E"
    return [f"{name.capitalize()} {symbol}" for name in COMPONENTS[:-1] for symbol in ("E", "H")
            if symbol == longitudinal or (result.incident_transverse if name == "incident" else result.scattered_transverse) is not None] + ["RCS"]


def rcs_surface(result, *, sigma=None):
    """Radial distance and point colour both represent linear RCS in square metres."""
    import pyvista as pv

    surface = pv.Sphere(radius=1., theta_resolution=48, phi_resolution=25)
    directions = surface.points.astype(float)
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    if sigma is None:
        sigma = result.radar_cross_section(directions)
    surface.points = directions * sigma[:, None]
    del surface.point_data["Normals"]
    surface.point_data["direction"] = directions
    surface.point_data["RCS_m2"] = sigma
    surface.set_active_scalars("RCS_m2")
    return surface


def draw_3d(plotter, result, component, quantity, *, mesh_overlay=False, material=False,
            sigma=None, incident_wave=False):
    if component == "RCS":
        from fem.common._pattern_geometry import add_pattern_geometry, add_pattern_surface

        surface = rcs_surface(result, sigma=sigma)
        message = ""
        peak = surface["RCS_m2"].max()
        if not np.isfinite(peak):
            raise ConfigurationError("Cannot display non-finite RCS values.")
        if incident_wave:
            _incident_arrow(plotter, result.direction, surface, peak or 1.)
        if peak > 0:
            overlay = material and add_pattern_geometry(plotter, result, peak)
            if material and not overlay:
                message = "No scatterer geometry in this result."
            add_pattern_surface(plotter, surface, surface["direction"], scalars="RCS_m2",
                                overlay=overlay, title="RCS (m²)", fmt="%.2g")
        else:
            plotter.add_points(np.zeros((1, 3)), point_size=8)
            plotter.add_text("Zero RCS in all directions", position="lower_left")
            if material:
                message = "Zero RCS leaves no radial scale for the structure."
        plotter.add_text("Bistatic RCS", position="upper_right", font_size=12)
        plotter.add_axes()
        return message
    message, _ = draw_field_3d(plotter, result, component, quantity,
                               mesh_overlay=mesh_overlay, material=material)
    return message


def draw_field_3d(plotter, result, component, quantity, *, mesh_overlay=False, material=False,
                  phase_deg=None, reuse_layers=False):
    from fem.common._view_scene import add_arrows, add_3d_overlays

    mesh = result.mesh_data
    if component == "Surface current":
        from fem.common.tet_hcurl import surface_vector_samples
        centers, vectors = surface_vector_samples(mesh, result.current_facets, result.surface_current_vertices)
        values, label, title = vectors.T, "|Js| (A/m)", component
    elif result.dimension == 2:
        field, symbol = component.removesuffix(" vector").split()
        transverse = symbol == ("E" if result.polarization == "TE" else "H")
        if transverse:
            xy = mesh.cell_centers
            vectors = getattr(result, f"{field.lower()}_transverse")
            values = [*vectors.T, np.zeros(len(xy))]
        else:
            xy = mesh.coordinates
            values = [np.zeros(len(xy)), np.zeros(len(xy)), getattr(result, field.lower())]
        centers = np.column_stack((xy, np.zeros(len(xy))))
        label = "|E| (V/m)" if symbol == "E" else "|H| (A/m)"
        title = component
    else:
        centers = mesh.cell_centers
        field, symbol = component.split()
        name = field.lower() if symbol == "E" else f"{field.lower()}_h"
        values = getattr(result, name).T
        label = "|E| (V/m)" if symbol == "E" else "|H| (A/m)"
        title = component
    update = None
    if phase_deg is None:
        if quantity == "magnitude":
            values = aligned_components(values)
        add_arrows(plotter, centers, values, quantity, label=label, actor_name="scattering_vectors")
    else:
        update = phase_glyphs(plotter, centers, np.asarray(values).T, quantity, phase_deg,
                              label=label, name="scattering_vectors")
    plotter.add_text(title, font_size=12, name="scattering_title")
    if reuse_layers:
        return "", update
    message = add_3d_overlays(plotter, mesh, mesh_overlay=mesh_overlay, material=material)
    if material and result.dimension == 2:
        for kind, edges in mesh.metadata.get("boundary_facets", {}).items():
            if np.asarray(edges).size:
                from fem.common._mesh_display import edge_lines
                lines = edge_lines(mesh.coordinates, edges, mesh.metadata.get("geometry"))
                plotter.add_mesh(lines, line_width=2, name=f"boundary_{kind}",
                                 color="#b87333" if kind == "sibc" else "black")
    return message, update


def draw_planar_field(ax, result, component, quantity, *, phase_deg=None):
    field, symbol = component.split()
    unit = "V/m" if symbol.startswith("E") else "A/m"
    ax.set_title(f"{component} ({unit}) · {quantity}")
    mesh = result.mesh_data
    if symbol.endswith("t"):
        centers = mesh.cell_centers
        vectors = getattr(result, f"{field.lower()}_transverse")
        return draw_vectors(ax, centers, vectors.T, mesh.coordinates, vertical_axis="y",
                            quantity=quantity, label=f"|{symbol}| ({unit})", phase_deg=phase_deg)
    phasors = getattr(result, field.lower())
    from fem.common._mesh_display import triangulate
    points, cells, _, phasors = triangulate(mesh.coordinates, mesh.elements, mesh.metadata.get("geometry"),
                                            values=phasors)
    transform = {"real": np.real, "imag": np.imag, "magnitude": np.abs}[quantity]
    values = transform(phasors)
    limit = np.max(abs(phasors) if phase_deg is not None else abs(values)) or 1.
    artist = ax.tripcolor(*points.T, cells, values, shading="gouraud",
                          vmin=0 if quantity == "magnitude" else -limit, vmax=limit,
                          cmap="viridis" if quantity == "magnitude" else "coolwarm")
    ax.set(xlabel="x (m)", ylabel="y (m)", aspect="equal")
    ax.figure.colorbar(artist, ax=ax)
    if phase_deg is not None:
        def update(angle):
            artist.set_array(transform(phasors * np.exp(1j * np.deg2rad(angle))))

        update(phase_deg)
        return update


def plot_result(result, *, component, quantity, sigma=None):
    if isinstance(component, str) and component.lower() == "rcs":
        component = "RCS"
    views = field_views(result)
    longitudinal = "Hz" if result.polarization == "TE" else "Ez"
    if result.dimension == 2:
        # Scripted plots also expose the planar component names and full-vector aliases.
        vector_views = [view for view in views if view != "RCS"]
        views += [view + " vector" for view in vector_views]
        views += [view + ("z" if view[-1] == longitudinal[0] else "t") for view in vector_views]
    if component in COMPONENTS[:-1]:
        component = f"{component.capitalize()} {longitudinal if result.dimension == 2 else 'E'}"
    if component is not None and component not in views:
        raise ConfigurationError(f"Available views: {', '.join(views)}.")
    if component != "RCS" and quantity not in ("real", "imag", "magnitude"):
        raise ConfigurationError("Select real, imag, or magnitude.")
    if result.dimension == 3 or (component and component.endswith((" vector", " E", " H"))):
        import pyvista as pv
        plotter = pv.Plotter()
        draw_3d(plotter, result, component or "Total E", quantity)
        return plotter

    from matplotlib.figure import Figure
    choices = ([f"{name.capitalize()} {longitudinal}" for name in COMPONENTS[:-1]] + ["RCS"]
               if component is None else (component,))
    layout = (2, 2) if component is None else (1, 1)
    fig = Figure(figsize=(10, 8) if component is None else (7, 5), layout="constrained")
    for index, name in enumerate(choices, start=1):
        if name == "RCS":
            angles = np.linspace(0, 2*np.pi, 361)
            ax = fig.add_subplot(*layout, index, projection="polar")
            directions = np.column_stack((np.cos(angles), np.sin(angles)))
            ax.plot(angles, result.radar_cross_section(directions) if sigma is None else sigma)
            ax.set_ylim(bottom=0)
            ax.set_title("Bistatic scattering width (m)")
        else:
            ax = fig.add_subplot(*layout, index)
            draw_planar_field(ax, result, name, quantity)
    return fig
