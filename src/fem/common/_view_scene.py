"""Qt-independent mesh overlays, VTK geometry and modal rendering."""

from __future__ import annotations

from typing import Any

import numpy as np

from ._view_model import cell_materials, _TRANSVERSE_COMPONENTS
from ._vector_plot import _MAX_ARROWS, aligned_components, cell_vector_samples

def _planar_overlays(ax, mesh, mesh_overlay, material, *, outline_regions=False):
    """Draw tagged materials and mesh over a planar field on its original axes."""
    if not (mesh_overlay or material):
        return ''
    if mesh is None:
        return 'This result records no mesh.'
    points = np.asarray(mesh.coordinates)
    cells = np.asarray(mesh.elements)
    regions = cell_materials(mesh) if material else None
    message = 'This result records no material regions.' if material and regions is None else ''
    colours = _region_colours(regions[1]) if regions is not None else None
    if points.shape[0] and cells.shape[1] == 2:
        for i, cell in enumerate(cells):
            if regions is not None:
                ax.axvspan(points[cell, 0].min(), points[cell, 0].max(),
                           color=colours[regions[0][i]], alpha=.25, zorder=0)
        if mesh_overlay:
            ax.vlines(points[:, 0], 0, 1, transform=ax.get_xaxis_transform(), color='black', linewidth=.3, alpha=.3)
    else:
        from ._mesh_display import sample_edges, triangulate
        from matplotlib.collections import LineCollection

        geometry = mesh.metadata.get("geometry")
        if regions is not None and outline_regions:
            # Leave the scalar colour map visible inside each material boundary.
            for region, colour in enumerate(colours):
                triangles = cells[regions[0] == region, :3]
                edges = triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
                edges, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
                boundary = edges[counts == 1]
                segments = sample_edges(points, boundary, geometry) if geometry is not None else points[boundary]
                ax.add_collection(LineCollection(segments, colors=[colour], linewidths=1.6, zorder=3))
        elif regions is not None:
            from matplotlib.colors import ListedColormap
            vertices, faces, values = points, cells[:, :3], regions[0]
            if geometry is not None:
                vertices, faces, owners = triangulate(points, faces, geometry)
                values = values[owners]
            ax.tripcolor(vertices[:, 0], vertices[:, 1], faces,
                         facecolors=values.astype(float), cmap=ListedColormap(colours),
                         vmin=-.5, vmax=len(colours)-.5, alpha=.25, zorder=0)
        if mesh_overlay:
            if geometry is None:
                ax.triplot(points[:, 0], points[:, 1], cells[:, :3], color='black', linewidth=.3, alpha=.4)
            else:
                edges = sample_edges(points, cells[:, :3], geometry)
                ax.add_collection(LineCollection(edges, colors='black', linewidths=.3, alpha=.4))
    if regions is not None:
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(color=colour, label=label, alpha=.5)
                           for colour, label in zip(colours, regions[1], strict=True)], fontsize='small')
    return message


def plot_mode_vector(result, mode, component, quantity):
    """Create a rotatable full-vector or Cartesian component view."""
    import pyvista as pv
    if quantity not in ("real", "imag", "magnitude") and not (len(component) == 2 and quantity == "phase"):
        raise ValueError("Select real, imag or magnitude, or phase for a Cartesian component.")
    plotter = pv.Plotter()
    try:
        populate_3d(plotter, result.mode(mode), result.mesh_data, component.removesuffix(" vector"), quantity)
    except Exception:
        plotter.close()
        raise
    return plotter


def populate_3d(plotter: Any, mode: Any, mesh: Any, component: str, quantity: str, *,
                mesh_overlay: bool = False, material: bool = False,
                boundary_facets: Any = None, actor_name=None) -> str:
    """Draw a mode in its sampling plane or volume in a PyVista plotter.

    ``E``/``H`` and transverse ``Et``/``Ht`` are arrows; Cartesian components are coloured points.
    The mesh is a wireframe; Material shows translucent regions and boundary surfaces.
    Boundary facets contain triangle node indices, grouped by boundary kind.
    """
    import pyvista as pv

    fields = mode.fields
    from ._modal_phase import sample_points

    local_waveguide = isinstance(fields.coordinates, tuple)
    points = sample_points(fields)
    sample_axes = None
    if points.shape[1] < 3:
        # Waveguide port modes store their components in the local port basis.
        sample_axes = ("x", "y")[:points.shape[1]] if local_waveguide else ("x", "z")
        points = _spatial_points(points, sample_axes)
    if component in ('E', 'H', *_TRANSVERSE_COMPONENTS):
        axes = 'xy' if component in _TRANSVERSE_COMPONENTS else 'xyz'
        components = [np.asarray(fields.component(f"{component[0]}{axis}")).ravel()
                      if f'{component[0]}{axis}' in fields.components else np.zeros(len(points))
                      for axis in axes]
        if component in _TRANSVERSE_COMPONENTS:
            components.append(np.zeros_like(components[0]))
        if sample_axes is not None:
            points, components = cell_vector_samples(fields, points, components)
        if quantity == 'magnitude':
            components = aligned_components(components)
        label = {"E": "|E| (V/m)", "H": "|H| (A/m)"}.get(component, f"|{component}|")
        add_arrows(plotter, points, components, quantity, label=label, actor_name=actor_name)
    else:
        cloud = pv.PolyData(points)
        unit = "rad" if quantity == "phase" else "V/m" if component.startswith("E") else "A/m"
        label = f"{quantity}({component}) ({unit})"
        cloud[label] = np.asarray(fields.quantity(component, quantity))
        palette = {"phase": "twilight", "magnitude": "viridis"}.get(quantity, "RdBu_r")
        peak = np.max(np.abs(cloud[label])) or 1.
        limits = {"phase": (-np.pi, np.pi), "magnitude": (0., peak)}.get(quantity, (-peak, peak))
        plotter.add_mesh(cloud, scalars=label, cmap=palette, clim=limits, name="modal_component",
                         render_points_as_spheres=True, point_size=6)
    return add_3d_overlays(plotter, mesh, mesh_overlay=mesh_overlay, material=material,
                           boundary_facets=boundary_facets, sample_axes=sample_axes)


def add_3d_overlays(plotter, mesh, *, mesh_overlay, material, boundary_facets=None, sample_axes=None):
    from ._mesh_display import edge_lines, exterior_faces, triangle_surface

    message = ""
    if mesh is not None and tuple(sample_axes or ()) == ("x",) and len(mesh.axes) == 1:
        return _line_field_background(plotter, mesh.coordinates[:, 0], mesh, mesh_overlay, material)
    if mesh is not None and (mesh_overlay or material):
        if len(mesh.axes) < 3:
            return _planar_vector_overlays(plotter, mesh, mesh_overlay, material, axes=sample_axes)
        geometry = mesh.metadata.get("geometry")
        grid = _tetra_grid(mesh) if geometry is None else None
        if material:
            legend = []
            regions = cell_materials(mesh)
            if regions is None:
                message = "This result records no material regions."
            else:
                index, labels = regions
                colours = _region_colours(labels)
                labels = [label.replace("εr", "eps_r") for label in labels]  # VTK fonts lack Greek
                for region, (label, colour) in enumerate(zip(labels, colours, strict=True)):
                    if label.split(" (")[0] in ("background", "exterior"):
                        legend.append([label, "#8c8c8c"])
                        continue  # leave the background open so the field stays visible
                    legend.append([label, _hex(colour)])
                    if geometry is None:
                        cells = grid.extract_cells(np.flatnonzero(index == region))
                    else:
                        faces = exterior_faces(mesh.elements[index == region])
                        cells, _ = triangle_surface(mesh.coordinates, faces, geometry)
                    plotter.add_mesh(cells, color=_hex(colour), opacity=0.35, show_edges=False)
                if geometry is None:
                    plotter.add_mesh(grid.extract_surface(), style="wireframe", color="grey", opacity=0.3)
                elif not mesh_overlay:
                    skin = edge_lines(mesh.coordinates, exterior_faces(mesh.elements), geometry)
                    plotter.add_mesh(skin, color="grey", opacity=.3)
            boundaries = (mesh.metadata.get("boundary_facets", {})
                          if boundary_facets is None else boundary_facets)
            for kind, colour in (("pec", "#666666"), ("pmc", "#9467bd"), ("sibc", "#b87333")):
                groups = [np.asarray(boundaries[name], dtype=np.int64).reshape(-1, 3)
                          for name in (kind, f"outer_{kind}")
                          if name in boundaries and np.asarray(boundaries[name]).size]
                if not groups:
                    continue
                triangles = np.concatenate(groups)
                surface, _ = triangle_surface(mesh.coordinates, triangles, geometry)
                plotter.add_mesh(surface, name=f"boundary_{kind}", color=colour,
                                 opacity=0.45, show_edges=False)
                legend.append([kind.upper(), colour])
            for name, triangles in boundaries.items():
                if name.startswith("port:"):
                    surface, _ = triangle_surface(mesh.coordinates, triangles, geometry)
                    plotter.add_mesh(surface, name=name, color="teal", opacity=.7)
                    legend.append([name.removeprefix("port:"), "teal"])
            if legend:
                plotter.add_legend(legend, bcolor="white", face="rectangle", loc="upper left",
                                   size=(0.45, 0.05 * len(legend) + 0.02))
        if mesh_overlay:
            if geometry is None:
                plotter.add_mesh(grid, style="wireframe", color="black", opacity=0.15)
            else:
                lines = edge_lines(mesh.coordinates, mesh.elements, geometry)
                plotter.add_mesh(lines, name="mesh_edges", color="black", opacity=.15)
    elif mesh is None and (mesh_overlay or material):
        message = "This result records no mesh."
    plotter.add_axes()
    return message


def _hex(colour: Any) -> str:
    from matplotlib.colors import to_hex

    return to_hex(colour)


def _region_colours(labels: list[str]) -> list[Any]:
    """Light grey for the background, distinct qualitative colours for other regions."""
    from matplotlib import colormaps

    palette = colormaps["tab10"].colors
    colours, others = [], 0
    for label in labels:
        if label.split(" (")[0] in ("background", "exterior"):
            colours.append((0.88, 0.88, 0.88))
        else:
            colours.append(palette[others % len(palette)])
            others += 1
    return colours


def _spatial_points(points, axes):
    xyz = np.zeros((len(points), 3))
    for column, axis in enumerate(axes):
        xyz[:, "xyz".index(axis)] = points[:, column]
    return xyz


def _line_scalar_profile(plotter, fields, mesh, component, quantity, angle, **overlays):
    import pyvista as pv

    x = fields.x.ravel()
    domain = mesh.coordinates[:, 0] if mesh is not None else x
    height = .2 * (np.ptp(domain) or 1.)
    data = fields.quantity(component, quantity).ravel()
    peak = (np.pi if quantity == "phase" else float(np.max(abs(data)))) or 1.
    if angle is not None:
        phasors = fields.component(component).ravel() if component in fields.components else np.zeros_like(x)
        peak = float(np.max(abs(phasors))) or 1.
    unit = "rad" if quantity == "phase" else "V/m" if component.startswith("E") else "A/m"
    message = _line_field_background(plotter, domain, mesh, **overlays, peak=peak,
                                      ylabel=f"{quantity}({component}) ({unit})")
    points = np.column_stack((x, data / peak * height, np.zeros_like(x)))
    curve = pv.PolyData(points)
    if len(x) > 1:
        curve.lines = np.r_[len(x), np.arange(len(x))]
    curve.point_data[component] = data.copy()
    plotter.add_mesh(curve, color="royalblue", line_width=2, name="line_profile", lighting=False)
    if angle is None:
        return None, message

    def update(degrees):
        rotated = phasors * np.exp(1j * np.deg2rad(degrees))
        values = rotated.real if quantity == "real" else rotated.imag
        curve.point_data[component][:] = values
        curve.points[:, 1] = values / peak * height

    update(angle)
    return update, message


def _line_field_background(plotter, x, mesh, mesh_overlay, material, *, peak=None, ylabel=""):
    """Draw the common 1D frame, labelled axes, mesh nodes and material bands."""
    import pyvista as pv

    xmin, xmax = x.min(), x.max()
    span = xmax - xmin or 1.
    height = .2 * span
    # Place both overlays behind even a longitudinal arrow pointing away from the camera.
    depth = -.1 * span
    bottom = np.column_stack((x, np.full_like(x, -height), np.full_like(x, depth)))
    top = bottom.copy()
    top[:, 1] = height
    points = np.vstack((bottom, top))
    plotter.show_bounds(bounds=(xmin, xmax, -height, height, depth, depth), xtitle="x (m)", ytitle=ylabel,
                        axes_ranges=None if peak is None else (xmin, xmax, -peak, peak, 0., 0.),
                        show_yaxis=peak is not None, show_zaxis=False, show_ylabels=peak is not None, show_zlabels=False,
                        location="outer", fmt="%.3g", use_2d=True)
    plotter.add_lines(np.array([[xmin, 0., depth], [xmax, 0., depth]]),
                      color="grey", width=1, name="line_baseline")
    if mesh_overlay and mesh is not None:
        lines = np.column_stack((np.full(x.size, 2), np.arange(x.size), np.arange(x.size) + x.size))
        grid = pv.PolyData(points, lines=lines.ravel())
        plotter.add_mesh(grid, color="black", opacity=.25, name="line_mesh", lighting=False)
    if material and mesh is not None:
        regions = cell_materials(mesh)
        if regions is None:
            return "This result records no material regions."
        indices, labels = regions
        left, right = mesh.elements.T
        faces = np.column_stack((np.full(len(left), 4), left, right, right + x.size, left + x.size))
        bands = pv.PolyData(points, faces=faces.ravel())
        colours = _region_colours(labels)
        bands.cell_data["Regions"] = np.round(255 * np.asarray(colours)[indices]).astype(np.uint8)
        actor = plotter.add_mesh(bands, scalars="Regions", rgb=True, opacity=.25, lighting=False,
                                 show_scalar_bar=False, name="line_material")
        actor.position = (0., 0., -span * 1e-5)
        plotter.add_legend([[label.replace("εr", "eps_r"), _hex(colour)] for label, colour in zip(labels, colours, strict=True)],
                           face="rectangle", loc="upper left")
    return "This result records no mesh." if mesh is None and (mesh_overlay or material) else ""


def _curved_plane_surface(mesh, axes):
    import pyvista as pv
    from ._mesh_display import triangulate

    # Keep the original vertex numbering for nodal field interpolation.
    points, faces, owners = triangulate(mesh.coordinates, mesh.elements, mesh.metadata["geometry"])
    return pv.PolyData.from_regular_faces(_spatial_points(points, axes), faces), owners


def _curved_plane_lines(mesh, axes):
    from ._mesh_display import edge_lines

    lines = edge_lines(mesh.coordinates, mesh.elements, mesh.metadata["geometry"])
    if tuple(axes) != ("x", "y"):
        lines.points = _spatial_points(lines.points, axes)
    return lines


def _planar_vector_overlays(plotter, mesh, mesh_overlay, material, *, axes=None):
    import pyvista as pv
    axes = axes or mesh.axes
    curved = mesh.metadata.get("geometry") is not None
    if not curved:
        points = _spatial_points(mesh.coordinates, axes)
        cells = mesh.elements
        n = cells.shape[1]
        cell_type = pv.CellType.LINE if n == 2 else pv.CellType.TRIANGLE
        grid = pv.UnstructuredGrid(np.column_stack((np.full(len(cells), n), cells)).ravel(),
                                   np.full(len(cells), cell_type), points)
    message = ""
    if material:
        regions = cell_materials(mesh)
        if regions is None:
            message = "This result records no material regions."
        else:
            indices, labels = regions
            if curved:
                grid, owners = _curved_plane_surface(mesh, axes)
                indices = indices[owners]
            for i, (label, colour) in enumerate(zip(labels, _region_colours(labels), strict=True)):
                plotter.add_mesh(grid.extract_cells(np.flatnonzero(indices == i)), color=_hex(colour),
                                 opacity=.25, label=label)
            plotter.add_legend()
    if mesh_overlay:
        wire = _curved_plane_lines(mesh, axes) if curved else grid
        plotter.add_mesh(wire, style="wireframe", color="black", opacity=.25)
    plotter.add_axes()
    return message


def _tetra_grid(mesh: Any):
    from ._mesh_display import tetra_grid

    return tetra_grid(mesh.coordinates, mesh.elements, mesh.metadata.get("geometry"))


def add_arrows(plotter: Any, points: np.ndarray, components: list[np.ndarray], quantity: str,
               *, label: str, max_arrows: int = _MAX_ARROWS, actor_name=None) -> Any:
    """Draw a complex 3D vector field as arrows coloured by its magnitude; return the arrows.

    ``real``/``imag`` draw that part of the phasor; ``magnitude``/``phase`` draw
    the real part (the field at ``omega*t = 0``) coloured by the magnitude.
    """
    import pyvista as pv

    vectors = np.stack([np.asarray(c) for c in components], axis=1)
    shown = np.imag(vectors) if quantity == "imag" else np.real(vectors)
    magnitude = np.linalg.norm(np.abs(vectors), axis=1)
    step = max(1, int(np.ceil(len(points) / max_arrows)))
    cloud = pv.PolyData(np.asarray(points, dtype=float)[::step])
    cloud["vectors"] = shown[::step]
    cloud[label] = magnitude[::step]
    span = float(np.max(np.ptp(points, axis=0))) or 1.0
    largest = float(magnitude.max() if actor_name else np.max(np.linalg.norm(shown, axis=1))) or 1.0
    arrows = cloud.glyph(orient="vectors", scale="vectors", factor=0.08 * span / largest)
    arrows.set_active_scalars(label)
    if actor_name and actor_name in plotter.actors:
        # Update the glyphs on phase changes without reframing the camera.
        mapper = plotter.actors[actor_name].mapper
        mapper.dataset.copy_from(arrows, deep=False)
        mapper.update()
    else:
        actor = plotter.add_mesh(arrows, scalars=label, cmap="viridis", name=actor_name or "field_vectors")
        actor.mapper.update()
    return arrows
