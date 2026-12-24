"""Physical geometry scaled for radiation and scattering pattern displays."""

import numpy as np


def _volume_regions(mesh):
    """Omit the exterior, PML and explicitly modelled vacuum (e.g. a guide bore)."""
    tags = np.asarray(mesh.metadata.get("element_tags"))
    if tags.shape != (len(mesh.elements),):
        return
    names = mesh.metadata.get("physical_names", {})
    regions = mesh.metadata.get("context", {}).get("regions", ())
    for tag in np.unique(tags):
        if tag <= 0:
            continue
        name = names.get(tag, f"Region {tag}")
        if name.casefold() in {
            "background",
            "exterior",
            "pml",
            "vacuum",
            "air (vacuum approximation)",
        }:
            continue
        if tag <= len(regions):
            material = regions[tag - 1].get("material", {})
            if np.array_equal(material.get("epsilon"), 1) and np.array_equal(material.get("mu"), 1):
                continue
        yield tag, name, mesh.elements[tags == tag]


def _parts(case):
    import pyvista as pv

    mesh = case.mesh_data
    if mesh is None:
        return

    from ._mesh_display import exterior_faces, triangle_surface
    geometry = mesh.metadata.get("geometry")

    def compact(cells):
        # Only referenced vertices may contribute to the bounds. The whole
        # coordinate table includes the outer wall of the absorbing layer.
        indices, inverse = np.unique(cells.ravel(), return_inverse=True)
        return mesh.coordinates[indices], inverse.reshape(cells.shape)

    # Metal interiors were removed before solving. Use the actual conductor
    # faces, never the port facets which would cover a waveguide aperture.
    facets = mesh.metadata.get("boundary_facets", {})
    if not any(np.asarray(facets.get(kind, ())).size for kind in ("pec", "sibc")):
        facets = {"conductor": getattr(case, "current_facets", None)}
    materials = [
        region.get("material", {}) for region in mesh.metadata.get("context", {}).get("regions", ())
    ]
    copper = {
        m.get("name") for m in materials if m.get("type") in ("GoodConductor", "SurfaceImpedance")
    } == {"copper"}
    impedance_color = "#b87333" if copper else "#a5afc3"
    for kind, color in (("pec", "#ef9c37"), ("sibc", impedance_color), ("conductor", "#ef9c37")):
        cells = facets.get(kind)
        if cells is not None and len(cells):
            surface, _ = triangle_surface(mesh.coordinates, cells, geometry)
            label = "Copper" if kind == "sibc" and copper else kind.upper()
            yield f"boundary_{kind}", label, surface, color

    palette = ("#346483", "#407d74", "#785789")
    colors = {}
    for tag, name, cells in _volume_regions(mesh):
        if geometry is None:
            points, connectivity = compact(cells)
            grid = pv.UnstructuredGrid({pv.CellType.TETRA: connectivity}, points)
        else:
            grid, _ = triangle_surface(mesh.coordinates, exterior_faces(cells), geometry)
        color = colors.setdefault(name, palette[len(colors) % len(palette)])
        yield f"dielectric:{tag}", name, grid, color


def add_pattern_geometry(plotter, case, peak_radius):
    """Centre all parts together, preserving their aspect ratios and orientation."""
    parts = list(_parts(case))
    if not parts:
        return False
    bounds = np.asarray([part.bounds for _, _, part, _ in parts]).reshape(-1, 3, 2)
    lo, hi = bounds[:, :, 0].min(axis=0), bounds[:, :, 1].max(axis=0)
    center = (lo + hi) / 2
    # Using the diagonal leaves room for the pattern around bulky horns
    # and open guides while keeping a slender dipole tall enough to see.
    diameter = np.linalg.norm(hi - lo)
    if not diameter or peak_radius <= 0:
        return False
    scale = 0.85 * peak_radius / diameter
    legend = {}
    for actor, label, part, color in parts:
        part.points = (part.points - center) * scale
        legend[label] = color
        plotter.add_mesh(
            part,
            name=actor,
            color=color,
            opacity=0.8 if actor.startswith("dielectric:") else 1.0,
            ambient=0.3,
            diffuse=0.7,
            specular=0.15,
            pickable=False,
        )
    if len(legend) <= 5:
        plotter.add_legend(
            list(legend.items()),
            bcolor="white",
            face="rectangle",
            loc="upper left",
            size=(0.23, 0.045 * len(legend) + 0.005),
        )
    return True


def add_pattern_surface(plotter, sphere, directions, *, scalars, title, fmt, overlay):
    """Keep the angular pattern readable with or without the target inside."""
    if overlay:
        _add_angular_grid(plotter, sphere, directions)
    bar = dict(
        vertical=True,
        position_x=0.83,
        position_y=0.2,
        width=0.15,
        height=0.6,
        title=title,
        fmt=fmt,
    )
    plotter.add_mesh(
        sphere,
        scalars=scalars,
        lighting=False,
        cmap="viridis",
        name="pattern",
        opacity=0.46 if overlay else 1.0,
        scalar_bar_args=bar,
    )
    # Fit the scale and multiline title even in a narrow embedded plotter.
    if title in plotter.scalar_bars:
        scale = plotter.scalar_bars[title]
        scale.SetUnconstrainedFontSize(False)
        scale.SetMaximumWidthInPixels(96)
        scale.SetVerticalTitleSeparation(6)


def _add_angular_grid(plotter, sphere, directions):
    """Subtle 30° lines reveal the shape of a translucent lobe near its peak."""
    angles = np.deg2rad(np.arange(0, 180, 30))
    # Constant polar angle is a contour of the *unit* direction's z component.
    # Work on a copy so VTK does not replace the active scalars on the pattern.
    rings = sphere.copy().contour(np.cos(angles[1:]), scalars=directions[:, 2])
    lines = [sphere.slice(normal=(np.cos(a), np.sin(a), 0), origin=(0, 0, 0)) for a in angles]
    grid = rings.append_polydata(*lines)
    grid.clear_data()
    if grid.n_cells:
        plotter.add_mesh(
            grid,
            name="pattern_grid",
            color="#294761",
            opacity=0.22,
            line_width=1,
            lighting=False,
            pickable=False,
        )
