"""Data-only electrostatic archives and Matplotlib inspection."""
from dataclasses import fields
from pathlib import Path
import numpy as np

from fem.common import MeshSnapshot
from fem.common.errors import PersistenceError, ConfigurationError
from fem.common.persistence import atomic_h5, write_envelope, read_archive, write_value, read_value
from .results import ElectrostaticResult


def save_result(result, path):
    mesh = result.mesh_data
    payload = {item.name: getattr(result, item.name) for item in fields(result) if item.name != "mesh"}
    with atomic_h5(path) as handle:
        write_envelope(handle, family="electrostatics", kind="potential", dimension=len(mesh.axes))
        write_value(handle, "mesh", mesh)
        write_value(handle, "result", payload)
    return Path(path).expanduser().resolve()


def load_result(path):
    with read_archive(path, family="electrostatics") as handle:
        registry = {"MeshSnapshot": MeshSnapshot}
        mesh = read_value(handle["mesh"], registry)
        if not isinstance(mesh, MeshSnapshot) or len(mesh.axes) != handle.attrs["dimension"]:
            raise PersistenceError("Invalid electrostatic mesh dimension.")
        return ElectrostaticResult(mesh=mesh, **read_value(handle["result"], registry))


def viewer_components(result):
    fields = (("E", result.element_electric_field), ("D", result.element_displacement_field))
    return [name for name, values in fields if values is not None] + ["potential"]


def _voltage_labels(mesh):
    context = mesh.metadata.get("context", {})
    labels = {}
    if context.get("outer_potential") is not None:
        labels["outer"] = f"Outer boundary (default) = {context['outer_potential']:g} V"
    for region in context.get("potentials", ()):
        name, shape = region["name"], region["shape"]
        location = f"{name} ({shape})" if isinstance(shape, str) and shape != name else name
        key = shape if isinstance(shape, str) else region["id"]
        labels[key] = f"{location} = {region['value']:g} V"
    return "\n".join(labels.values())


def draw_field_vectors(ax, result, component, quantity="real", *, colorbar_axes=None):
    from fem.common._vector_plot import draw_vectors

    field, unit = ((result.element_electric_field, "V/m") if component.startswith("E") else
                   (result.element_displacement_field, "C/m²"))
    if field is None:
        raise ConfigurationError(f"The result has no cell {component} field.")
    if quantity not in ("real", "magnitude", "abs"):
        raise ConfigurationError("Static vector fields support real or magnitude.")
    points = result.coordinates
    vectors = field.T if field.shape[1] == 2 else np.vstack((field[:, 0], np.zeros(len(field))))
    draw_vectors(ax, result.mesh_data.cell_centers, vectors, points, vertical_axis="y",
                 quantity=quantity, label=f"|{component}| ({unit})", colorbar_axes=colorbar_axes)
    if points.shape[1] == 2:
        ax.set_xlim(points[:, 0].min(), points[:, 0].max())
        ax.set_ylim(points[:, 1].min(), points[:, 1].max())
    ax.set_title(component)


def draw_planar_view(ax, result, component, *, mesh_overlay=False, material=False, colorbar_axes=None):
    from fem.common.viewer import _planar_overlays

    if component == "potential":
        _draw(ax, result, component, "real", colorbar_axes=colorbar_axes)
    else:
        draw_field_vectors(ax, result, component, colorbar_axes=colorbar_axes)
    mesh = result.mesh_data
    message = _planar_overlays(ax, mesh, mesh_overlay, material, outline_regions=component == "potential")
    if material and mesh is not None:
        edges = mesh.metadata.get("boundary_facets", {}).get("pec")
        if edges is not None and len(edges):
            from matplotlib.collections import LineCollection
            from fem.common._mesh_display import sample_edges
            segments = sample_edges(mesh.coordinates, edges, mesh.metadata.get("geometry"))
            ax.add_collection(LineCollection(segments, colors="#333333", linewidths=1.8, zorder=4))
        elif edges is None and len(mesh.axes) == 2:
            # Earlier archives kept the electrode geometry without its mesh edges.
            from matplotlib.patches import Circle, Polygon, Rectangle
            for region in mesh.metadata.get("context", {}).get("potentials", ()):
                shape = region["shape"]
                if not isinstance(shape, dict):
                    continue
                if shape["type"] == "Circle":
                    patch = Circle(shape["center"], shape["radius"])
                elif shape["type"] == "Rectangle" and "x" in shape and "y" in shape:
                    x, y = shape["x"], shape["y"]
                    patch = Rectangle((x[0], y[0]), x[1]-x[0], y[1]-y[0])
                elif shape["type"] == "Polygon":
                    patch = Polygon(shape["points"])
                else:
                    continue
                patch.set(fill=False, edgecolor="#333333", linewidth=1.8, zorder=4)
                ax.add_patch(patch)
        voltages = _voltage_labels(mesh)
        if voltages:
            if ax.get_legend() is not None:
                ax.get_legend().set_title(voltages, prop={"size": "small"})
            else:
                ax.text(.02, .98, voltages, va="top", transform=ax.transAxes)
    return message


def _draw(ax, result, component, quantity, *, colorbar_axes=None):
    import matplotlib.tri as mtri
    from fem.common._mesh_display import sample_edges, triangulate
    points, cells = result.coordinates, result.elements
    geometry = result.mesh_data.metadata.get("geometry")
    ax.set_xlim(points[:, 0].min(), points[:, 0].max())
    ax.set_xlabel("x (m)")
    if points.shape[1] == 2:
        ax.set_ylim(points[:, 1].min(), points[:, 1].max())
        ax.set_aspect("equal", adjustable="box")
        ax.set_ylabel("y (m)")
    if component == "potential":
        value, unit, location = result.potential, "V", "node"
        coefficients = result.potential_coefficients
        if geometry is not None:
            edge_values = None
            if coefficients is not None:
                from skfem import MeshTri
                tri = MeshTri(points.T, cells.T, sort_t=False)
                edge_values = coefficients[len(points) + tri.t2f.T]
            points, cells, _, value = triangulate(points, cells, geometry, values=value, quadratic=edge_values)
        elif coefficients is not None:
            from skfem import Basis, ElementLineP2, ElementTriP2, MeshLine, MeshTri
            line = points.shape[1] == 1
            native = (MeshLine if line else MeshTri)(points.T, cells.T)
            basis = Basis(native, ElementLineP2() if line else ElementTriP2())
            sampled, value = basis.refinterp(coefficients, nrefs=1)
            points, cells = sampled.p.T, sampled.t.T
    elif component == "mesh":
        if points.shape[1] == 1:
            ax.plot(points[:, 0], np.zeros(len(points)), "|-", color="black")
        elif geometry is None:
            ax.triplot(points[:, 0], points[:, 1], cells, color="black", linewidth=.5)
        else:
            from matplotlib.collections import LineCollection
            ax.add_collection(LineCollection(sample_edges(points, cells, geometry), colors="black", linewidths=.5))
        ax.set_title("FEM mesh")
        return
    elif component in ("Et", "Dt"):
        draw_field_vectors(ax, result, component, quantity, colorbar_axes=colorbar_axes)
        return
    elif component in ("Ex", "Ey", "E", "Dx", "Dy", "D"):
        field = result.element_electric_field if component.startswith("E") else result.element_displacement_field
        if field is None:
            raise ConfigurationError("The result has no cell fields.")
        index = {"x": 0, "y": 1}.get(component[-1])
        if index is not None and index >= points.shape[1]:
            raise ConfigurationError(f"{component} is not defined in one dimension.")
        unit, location = ("V/m" if component.startswith("E") else "C/m²"), "cell"
        value = np.linalg.norm(field, axis=1) if index is None else field[:, index]
        if geometry is not None:
            points, cells, parent = triangulate(points, cells, geometry)
            value = value[parent]
    else:
        raise ConfigurationError("component must be potential, mesh, E, Ex, Ey, Et, D, Dx, Dy, or Dt.")
    if quantity in ("magnitude", "abs"): value = np.abs(value)
    elif quantity != "real": raise ConfigurationError("Static fields support quantity='real' or 'magnitude'.")
    if points.shape[1] == 1:
        x = points[:, 0] if location == "node" else points[cells, 0].mean(axis=1)
        order = np.argsort(x, kind="stable")
        ax.plot(x[order], value[order])
        ax.set_ylabel(unit)
    else:
        triangle = mtri.Triangulation(points[:, 0], points[:, 1], cells)
        artist = ax.tripcolor(triangle, value, shading="gouraud") if location == "node" else ax.tripcolor(triangle, facecolors=value, shading="flat")
        ax.figure.colorbar(artist, ax=ax, cax=colorbar_axes, label=unit)
        ax.set_aspect("equal")
        ax.set_ylabel("y (m)")
    ax.set_xlabel("x (m)")
    ax.set_title(component)


def _scalar_sections(mesh, label, quantity, *, values=None, edge_values=None, cell_values=None):
    """Keep field interpolation separate from the degree of the coordinate map."""
    from fem.common._mesh_display import tetra_grid

    geometry = mesh.metadata.get("geometry")
    if geometry is None:
        grid = tetra_grid(mesh.coordinates, mesh.elements, values=values, edge_values=edge_values)
        if values is not None:
            grid, samples = grid
            grid.point_data[label] = samples
        else:
            grid.cell_data[label] = cell_values
        slices = grid.slice_orthogonal()
    else:
        import pyvista as pv
        from fem.common._mesh_section import _curved_section
        center = (mesh.nodes.min(axis=0) + mesh.nodes.max(axis=0)) / 2
        slices = pv.MultiBlock()
        for axis in "xyz":
            surface, _ = _curved_section(mesh.nodes, mesh.elements, geometry, center, axis,
                                         values=values, edge_values=edge_values, compute_wires=False)
            if not surface.n_cells:
                continue
            if values is not None:
                surface.point_data[label] = surface.point_data.pop("potential")
            else:
                surface.cell_data[label] = cell_values[surface.cell_data["parent"]]
            slices.append(surface)
    dataset = slices.combine()
    if quantity != "real":
        dataset[label] = np.abs(dataset[label])
    return dataset


def draw_3d(plotter, result, component, quantity, *, mesh_overlay=False, material=False):
    """Display field arrows at tetrahedron centres or scalars on three midplanes."""
    import pyvista as pv
    from fem.common.viewer import add_3d_overlays, add_arrows

    if quantity not in ("real", "magnitude", "abs"):
        raise ConfigurationError("Static fields support real or magnitude.")
    mesh = result.mesh_data
    if component == "mesh":
        return add_3d_overlays(plotter, mesh, mesh_overlay=True, material=material)
    if component == "potential":
        label = "Potential (V)"
        coefficients = result.potential_coefficients
        edge_values = None if coefficients is None else coefficients[len(mesh.coordinates):]
        sections = _scalar_sections(mesh, label, quantity, values=result.potential, edge_values=edge_values)
    elif component in ("E", "D", "Ex", "Ey", "Ez", "Dx", "Dy", "Dz", "|E|", "|D|"):
        symbol = component.strip("|")[0]
        field, unit = ((result.element_electric_field, "V/m") if symbol == "E"
                       else (result.element_displacement_field, "C/m^2"))
        if field is None:
            raise ConfigurationError(f"This result has no cell {symbol} field.")
        label = f"{component} ({unit})"
        if component == symbol:
            centers = mesh.cell_centers
            add_arrows(plotter, centers, field.T, quantity, label=f"|{symbol}| ({unit})")
        else:
            values = (np.linalg.norm(field, axis=1) if component.startswith("|")
                      else field[:, "xyz".index(component[-1])])
            sections = _scalar_sections(mesh, label, quantity, cell_values=values)
    else:
        raise ConfigurationError(f"Unknown 3D electrostatic field {component!r}.")
    if component not in ("E", "D"):
        plotter.add_mesh(sections, scalars=label, cmap="viridis")
    plotter.add_mesh(pv.PolyData(mesh.nodes).outline(), color="grey")
    if material and (voltages := _voltage_labels(mesh)):
        plotter.add_text(voltages, position="lower_left", font_size=10, name="electrode_voltages")
    return add_3d_overlays(plotter, mesh, mesh_overlay=mesh_overlay, material=material)


def plot_result(result, *, component=None, quantity="real"):
    if result.coordinates.shape[1] == 3:
        import pyvista as pv
        plotter = pv.Plotter()
        try:
            draw_3d(plotter, result, component or "potential", quantity)
        except Exception:
            plotter.close()
            raise
        return plotter
    from matplotlib.figure import Figure
    figure = Figure()
    ax = figure.subplots()
    _draw(ax, result, component or "potential", quantity)
    figure.tight_layout()
    return figure
