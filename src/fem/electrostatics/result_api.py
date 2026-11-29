"""Data-only electrostatic archives and Matplotlib inspection."""
from dataclasses import fields
from pathlib import Path
import h5py
import numpy as np

from fem.common import MeshSnapshot
from fem.common.errors import PersistenceError, ConfigurationError
from fem.common.persistence import atomic_h5, write_envelope, validate_envelope, write_value, read_value
from .results import ElectrostaticResult


def save_result(result, path):
    mesh = result.mesh_data
    payload = {item.name: getattr(result, item.name) for item in fields(result) if item.name != "mesh"}
    with atomic_h5(path) as handle:
        write_envelope(handle, family="electrostatics", kind="potential", dimension=len(mesh.axes),
                       representation="nodal-potential; nodal-and-cell-fields", static=True)
        write_value(handle, "mesh", mesh)
        write_value(handle, "result", payload)
    return Path(path)


def load_result(path):
    try:
        with h5py.File(path, "r") as handle:
            validate_envelope(handle, family="electrostatics", static=True)
            registry = {"MeshSnapshot": MeshSnapshot}
            mesh = read_value(handle["mesh"], registry)
            return ElectrostaticResult(mesh=mesh, **read_value(handle["result"], registry))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise PersistenceError(f"Cannot load electrostatic result from {path}: {exc}") from exc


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
    draw_vectors(ax, points[result.elements].mean(axis=1), vectors, points, vertical_axis="y",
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
            ax.add_collection(LineCollection(mesh.coordinates[edges], colors="#333333", linewidths=1.8, zorder=4))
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
    points, cells = result.coordinates, result.elements
    ax.set_xlim(points[:, 0].min(), points[:, 0].max())
    ax.set_xlabel("x (m)")
    if points.shape[1] == 2:
        ax.set_ylim(points[:, 1].min(), points[:, 1].max())
        ax.set_aspect("equal", adjustable="box")
        ax.set_ylabel("y (m)")
    if component == "potential":
        value, unit, location = result.potential, "V", "node"
        if getattr(result, "potential_coefficients", None) is not None:
            from skfem import Basis, ElementLineP2, ElementTriP2, MeshLine, MeshTri
            line = points.shape[1] == 1
            native = (MeshLine if line else MeshTri)(points.T, cells.T)
            basis = Basis(native, ElementLineP2() if line else ElementTriP2())
            sampled, value = basis.refinterp(result.potential_coefficients, nrefs=1)
            points, cells = sampled.p.T, sampled.t.T
    elif component == "mesh":
        if points.shape[1] == 1:
            ax.plot(points[:, 0], np.zeros(len(points)), "|-", color="black")
        else:
            ax.triplot(points[:, 0], points[:, 1], cells, color="black", linewidth=.5)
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


def draw_3d(plotter, result, component, quantity, *, mesh_overlay=False, material=False):
    """Display field arrows at tetrahedron centres or scalars on three midplanes."""
    from fem.common.viewer import _tetra_grid, add_3d_overlays, add_arrows

    if quantity not in ("real", "magnitude", "abs"):
        raise ConfigurationError("Static fields support real or magnitude.")
    mesh = result.mesh_data
    if component == "mesh":
        return add_3d_overlays(plotter, mesh, mesh_overlay=True, material=material)
    grid = _tetra_grid(mesh)
    if component == "potential":
        values, label = result.potential, "Potential (V)"
        coefficients = result.potential_coefficients
        if coefficients is not None:
            from skfem import Basis, ElementTetP2, MeshTet
            import pyvista as pv
            native = MeshTet(mesh.coordinates.T, mesh.elements.T)
            basis = Basis(native, ElementTetP2())
            # Both element conventions order the six edge DOFs as 01, 12, 20, 03, 13, 23.
            cells = np.column_stack((np.full(native.nelements, 10), basis.element_dofs.T))
            grid = pv.UnstructuredGrid(cells.ravel(), np.full(native.nelements, pv.CellType.QUADRATIC_TETRA),
                                       basis.doflocs.T)
            values = coefficients
        grid.point_data[label] = np.abs(values) if quantity != "real" else values
    elif component in ("E", "D", "Ex", "Ey", "Ez", "Dx", "Dy", "Dz", "|E|", "|D|"):
        symbol = component.strip("|")[0]
        field, unit = ((result.element_electric_field, "V/m") if symbol == "E"
                       else (result.element_displacement_field, "C/m^2"))
        if field is None:
            raise ConfigurationError(f"This result has no cell {symbol} field.")
        label = f"{component} ({unit})"
        if component == symbol:
            centers = mesh.coordinates[mesh.elements].mean(axis=1)
            add_arrows(plotter, centers, field.T, quantity, label=f"|{symbol}| ({unit})")
        else:
            values = (np.linalg.norm(field, axis=1) if component.startswith("|")
                      else field[:, "xyz".index(component[-1])])
            grid.cell_data[label] = np.abs(values) if quantity != "real" else values
    else:
        raise ConfigurationError(f"Unknown 3D electrostatic field {component!r}.")
    if component not in ("E", "D"):
        slices = grid.slice_orthogonal()
        plotter.add_mesh(slices.combine(), scalars=label, cmap="viridis")
    plotter.add_mesh(grid.outline(), color="grey")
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


def show_result(result, *, block=True):
    from fem.common.viewer import show
    return show(result, block=block)
