"""Backend-neutral visualizers for :mod:`fem.waveguide` results."""

from __future__ import annotations

from collections.abc import Sequence
from math import ceil
from typing import Any, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from .results import _COMPONENT_NAMES, Mode, ModeSet, SampledFields


@runtime_checkable
class SupportsModeVisualization(Protocol):
    """Minimal solver hook understood by :func:`visualize`.

    Solvers normally satisfy this protocol by storing the :class:`ModeSet`
    returned by ``solve()`` in a ``solution`` property.
    """

    @property
    def solution(self) -> ModeSet | None: ...


def _coerce_modes(source: Mode | ModeSet | SupportsModeVisualization | Any) -> tuple[Mode, ...]:
    if isinstance(source, Mode):
        return (source,)
    if isinstance(source, ModeSet):
        return source.modes

    for attribute in ("solution", "mode_set", "modes", "results"):
        if not hasattr(source, attribute):
            continue
        candidate = getattr(source, attribute)
        if candidate is None:
            continue
        if candidate is source:
            continue
        try:
            return _coerce_modes(candidate)
        except (TypeError, ValueError):
            pass
    if isinstance(source, Sequence) and not isinstance(source, (str, bytes)):
        modes = tuple(source)
        if all(isinstance(mode, Mode) for mode in modes):
            return modes
    raise TypeError(
        "Expected a Mode, ModeSet, sequence of Mode objects, or a solved object "
        "with a ModeSet-valued '.solution' property."
    )


def _select_mode(modes: tuple[Mode, ...], mode: int | Mode) -> tuple[Mode, int]:
    if not modes:
        raise ValueError("There are no modes to visualize.")
    if isinstance(mode, Mode):
        return mode, modes.index(mode) if mode in modes else mode.index
    if isinstance(mode, (bool, np.bool_)):
        raise TypeError("mode must be a zero-based integer or a Mode instance.")
    number = int(mode)
    if not 0 <= number < len(modes):
        raise IndexError(f"mode must be between 0 and {len(modes)-1}; got {mode!r}.")
    return modes[number], number


def _canonical_plot_quantity(quantity: str) -> str:
    aliases = {
        "real": "real",
        "re": "real",
        "imag": "imag",
        "imaginary": "imag",
        "im": "imag",
        "magnitude": "magnitude",
        "mag": "magnitude",
        "abs": "magnitude",
        "phase": "phase",
        "angle": "phase",
    }
    try:
        return aliases[str(quantity).strip().lower()]
    except KeyError as exc:
        raise ValueError("quantity must be 'real', 'imag', 'magnitude', or 'phase'.") from exc


def _canonical_plot_component(component: str) -> str:
    stripped = str(component).strip()
    lower = stripped.lower().replace("|", "")
    if lower in ("e", "h"):
        return lower.upper()
    if lower in ("ex", "ey", "ez", "hx", "hy", "hz"):
        return lower[0].upper() + lower[1]
    return stripped


def _components_from_arguments(
    fields: SampledFields,
    component: str | None,
    components: Sequence[str] | str | None,
) -> tuple[str, ...]:
    if component is not None and components is not None:
        raise ValueError("Pass component or components, not both.")

    selected: list[str] = []
    if component is not None:
        selected.append(_canonical_plot_component(component))
    elif components is not None:
        raw = (components,) if isinstance(components, str) else tuple(components)
        selected.extend(_canonical_plot_component(item) for item in raw)
    if not selected:
        selected.extend(fields.components)

    unique = tuple(dict.fromkeys(selected))
    for name in unique:
        if name in ("E", "H"):
            fields.vector_magnitude(name)
        elif name not in _COMPONENT_NAMES.values():
            fields.component(name)
    return unique


def _normalised(data: NDArray[np.float64], normalize: bool) -> tuple[NDArray[np.float64], str]:
    if not normalize:
        return data, ""
    scale = float(np.max(np.abs(data))) if data.size else 0.0
    if scale <= np.finfo(float).tiny:
        return data, ""
    return np.asarray(data / scale, dtype=np.float64), " (normalized)"


def _mode_title(mode: Mode, number: int, component: str, quantity: str) -> str:
    polarization = "" if mode.polarization is None else f" {mode.polarization}"
    rendered_quantity = "magnitude" if component in ("E", "H") else quantity
    return (
        f"Mode {number}{polarization}: {component} {rendered_quantity}\n"
        f"$n_{{eff}}$={mode.neff.real:.7g}{mode.neff.imag:+.3g}j"
    )


def _colour_limits(data: NDArray[np.float64], quantity: str) -> dict[str, float]:
    if quantity == "phase":
        return {"vmin": -np.pi, "vmax": np.pi}
    if quantity not in ("real", "imag") or data.size == 0:
        return {}
    limit = float(np.max(np.abs(data)))
    return {} if limit <= np.finfo(float).tiny else {"vmin": -limit, "vmax": limit}


def _material_levels(material: NDArray[Any]) -> NDArray[np.float64]:
    values = np.unique(np.round(np.abs(np.asarray(material, dtype=np.complex128)), 12))
    if values.size < 2:
        return np.empty(0, dtype=float)
    if values.size <= 12:
        return 0.5 * (values[:-1] + values[1:])
    return np.linspace(float(values.min()), float(values.max()), 8)[1:-1]


def _material_index(fields: SampledFields) -> NDArray[np.float64] | None:
    """Return the sampled local material-index magnitude.

    New solver results store ``sqrt(max_i |epsilon_i mu_i|)`` explicitly.
    Older/user-created results only contain epsilon, so retain a useful
    non-magnetic fallback instead of making their visualizations fail.
    """

    stored = fields.metadata.get("material_index")
    if stored is not None:
        values = np.asarray(stored, dtype=np.float64)
        if values.shape == fields.sample_shape and np.all(np.isfinite(values)):
            return values
    if fields.material is None:
        return None
    return np.asarray(np.sqrt(np.abs(fields.material)), dtype=np.float64)


def _material_limits(values: NDArray[np.float64]) -> tuple[float, float]:
    minimum = float(np.min(values))
    maximum = float(np.max(values))
    if maximum > minimum:
        return minimum, maximum
    padding = max(1.0, abs(minimum)) * 0.05
    return minimum - padding, maximum + padding


def _native_triangulation(fields: SampledFields, geometry) -> Any | None:
    """Display triangles and their original FEM cell indices, shared across panels."""

    if (
        fields.dimension != 2
        or fields.mesh_points is None
        or fields.mesh_cells is None
    ):
        return None
    from matplotlib.tri import Triangulation

    points = np.asarray(fields.mesh_points, dtype=np.float64)
    triangles = np.asarray(fields.mesh_cells[:, :3], dtype=np.int64)
    parents = slice(None)
    if geometry is not None:
        from fem.common._mesh_display import triangulate
        points, triangles, parents = triangulate(points, triangles, geometry)
    return Triangulation(points[:, 0], points[:, 1], triangles), parents


def _display_nodes(fields, geometry, values):
    if geometry is None:
        return values
    from fem.common._mesh_display import triangulate
    return triangulate(fields.mesh_points, fields.mesh_cells[:, :3], geometry, values=values)[3]


def _native_sample_data(
    fields: SampledFields,
    data: NDArray[Any],
) -> tuple[str, NDArray[np.float64]] | None:
    """Map sampled values onto native FEM nodes or cells.

    Two-dimensional solver fields live at quadrature points, not vertices.
    ``sample_element_indices`` records which native triangle owns each flattened
    sample.  Reducing those samples per element preserves holes and non-convex
    boundaries during plotting.  A conservative scatter fallback is used by
    callers when no trustworthy ownership information is available.
    """

    if fields.mesh_points is None or fields.mesh_cells is None:
        return None
    flat = np.asarray(data, dtype=np.float64).reshape(-1)
    cells = np.asarray(fields.mesh_cells)
    cell_count = cells.shape[0]
    point_count = fields.mesh_points.shape[0]

    # Native nodal samples can use smooth Gouraud shading without any
    # interpolation outside the supplied connectivity.
    if flat.size == point_count:
        x, y = (np.asarray(axis).reshape(-1) for axis in fields.coordinates)
        points = np.asarray(fields.mesh_points)
        if (
            x.size == point_count
            and y.size == point_count
            and np.allclose(x, points[:, 0])
            and np.allclose(y, points[:, 1])
        ):
            return "node", flat

    if flat.size == cell_count:
        return "cell", flat

    owners_value = fields.metadata.get("sample_element_indices")
    if owners_value is not None:
        raw_owners = np.asarray(owners_value).reshape(-1)
        if raw_owners.size != flat.size or not np.all(np.isfinite(raw_owners)):
            return None
        owners = raw_owners.astype(np.int64)
        if (
            not np.array_equal(raw_owners, owners)
            or np.any(owners < 0)
            or np.any(owners >= cell_count)
        ):
            return None
        counts = np.bincount(owners, minlength=cell_count)
        if np.any(counts == 0):
            return None
        sums = np.bincount(owners, weights=flat, minlength=cell_count)
        return "cell", np.asarray(sums / counts, dtype=np.float64)

    # Backward compatibility for early FEM results which documented the
    # element-major quadrature layout but did not yet store explicit owners.
    if (
        fields.metadata.get("sampling") == "element-quadrature"
        and cell_count > 0
        and flat.size % cell_count == 0
    ):
        return "cell", np.mean(flat.reshape(cell_count, -1), axis=1)
    return None


def _cell_to_node(
    triangles: NDArray[np.int64],
    cell_values: NDArray[np.float64],
    point_count: int,
) -> NDArray[np.float64]:
    totals = np.zeros(point_count, dtype=np.float64)
    counts = np.zeros(point_count, dtype=np.int64)
    for local_vertex in range(3):
        vertices = triangles[:, local_vertex]
        np.add.at(totals, vertices, cell_values)
        np.add.at(counts, vertices, 1)
    result = np.zeros(point_count, dtype=np.float64)
    np.divide(totals, counts, out=result, where=counts > 0)
    return result


def _draw_cell_material_interfaces(
    ax: Any,
    fields: SampledFields,
    values: NDArray[np.float64],
    geometry,
) -> None:
    """Draw exact native edges separating piecewise-constant materials."""

    from matplotlib.collections import LineCollection

    points = np.asarray(fields.mesh_points, dtype=np.float64)
    triangles = np.asarray(fields.mesh_cells[:, :3], dtype=np.int64)
    owners: dict[tuple[int, int], list[int]] = {}
    for cell_index, triangle in enumerate(triangles):
        for first, second in (
            (triangle[0], triangle[1]),
            (triangle[1], triangle[2]),
            (triangle[2], triangle[0]),
        ):
            edge = tuple(sorted((int(first), int(second))))
            owners.setdefault(edge, []).append(cell_index)

    interfaces = [
        edge
        for edge, adjacent in owners.items()
        if len(adjacent) == 2
        and not np.isclose(values[adjacent[0]], values[adjacent[1]], rtol=1e-9, atol=1e-12)
    ]
    if interfaces:
        edges = np.asarray(interfaces)
        if geometry is not None:
            from fem.common._mesh_display import sample_edges
            segments = sample_edges(points, edges, geometry)
        else:
            segments = points[edges]
        ax.add_collection(
            LineCollection(
                segments,
                colors="white",
                linewidths=0.7,
                alpha=0.65,
                zorder=8,
            )
        )


def _draw_material(ax: Any, fields: SampledFields, display, geometry, *, opaque: bool = False) -> Any | None:
    values = _material_index(fields)
    if values is None:
        return None
    colour_map = "coolwarm"
    alpha = 1.0 if opaque else 0.38
    if fields.dimension == 1:
        # Air/vacuum (index one) is intentionally transparent, matching the
        # established FDFD line-plot style and leaving only actual material
        # contrast behind the field trace.
        visible = ~np.isclose(values, 1.0, rtol=1e-9, atol=1e-12)
        if not np.any(visible):
            return None
        masked = np.ma.masked_where(~visible, values)
        x_nodes = fields.metadata.get("x_nodes")
        if x_nodes is None or np.asarray(x_nodes).size != values.size + 1:
            centres = np.asarray(fields.x, dtype=float)
            if centres.size == 1:
                edges = np.asarray((centres[0] - 0.5, centres[0] + 0.5))
            else:
                edges = np.empty(centres.size + 1, dtype=float)
                edges[1:-1] = 0.5 * (centres[:-1] + centres[1:])
                edges[0] = centres[0] - 0.5 * (centres[1] - centres[0])
                edges[-1] = centres[-1] + 0.5 * (centres[-1] - centres[-2])
        else:
            edges = np.asarray(x_nodes, dtype=float)
        vmin, vmax = _material_limits(values[visible])
        return ax.pcolormesh(
            edges,
            np.asarray((0.0, 1.0)),
            masked[np.newaxis, :],
            transform=ax.get_xaxis_transform(),
            shading="flat",
            cmap=colour_map,
            vmin=vmin,
            vmax=vmax,
            alpha=alpha,
            linewidth=0.0,
            zorder=-10,
        )

    levels = _material_levels(values)
    x, y = fields.coordinates
    artist = None
    try:
        if fields.layout == "structured":
            vmin, vmax = _material_limits(values)
            artist = ax.pcolormesh(
                x, y, values, shading="auto", cmap=colour_map,
                vmin=vmin, vmax=vmax, alpha=alpha, zorder=-10,
            )
            if levels.size:
                ax.contour(
                    x, y, values, levels=levels, colors="white",
                    linewidths=0.7, alpha=0.65, zorder=8,
                )
        elif display is not None:
            triangulation, parents = display
            native = _native_sample_data(fields, values)
            if native is None:
                # The supplied mesh tells us a hole/non-convex topology exists,
                # but not which element owns each sample.  Skipping this
                # decorative overlay is safer than inventing global triangles.
                return None
            location, native_values = native
            vmin, vmax = _material_limits(native_values)
            if location == "node":
                artist = ax.tripcolor(
                    triangulation, _display_nodes(fields, geometry, native_values), shading="gouraud",
                    cmap=colour_map, vmin=vmin, vmax=vmax,
                    alpha=alpha, zorder=-10,
                )
            else:
                artist = ax.tripcolor(
                    triangulation, facecolors=native_values[parents], shading="flat",
                    cmap=colour_map, vmin=vmin, vmax=vmax,
                    alpha=alpha, zorder=-10,
                )
            if location == "cell" and np.unique(np.round(native_values, 12)).size <= 12:
                _draw_cell_material_interfaces(ax, fields, native_values, geometry)
            elif levels.size:
                if location == "cell":
                    native_values = _cell_to_node(
                        np.asarray(fields.mesh_cells[:, :3], dtype=np.int64),
                        native_values,
                        fields.mesh_points.shape[0],
                    )
                ax.tricontour(
                    triangulation,
                    _display_nodes(fields, geometry, native_values),
                    levels=levels,
                    colors="white",
                    linewidths=0.7,
                    alpha=0.65,
                )
        else:
            vmin, vmax = _material_limits(values)
            artist = ax.tricontourf(
                np.ravel(x), np.ravel(y), np.ravel(values), levels=64,
                cmap=colour_map, vmin=vmin, vmax=vmax, alpha=alpha,
                zorder=-10,
            )
            if levels.size:
                ax.tricontour(
                    np.ravel(x), np.ravel(y), np.ravel(values),
                    levels=levels, colors="white", linewidths=0.7,
                    alpha=0.65, zorder=8,
                )
    except (RuntimeError, ValueError):
        # Material contours are decorative; degenerate point sets should not
        # prevent the modal field itself from being inspected.
        return None
    return artist


def _draw_mesh(ax: Any, fields: SampledFields, display, segments) -> None:
    if fields.mesh_points is None or fields.mesh_cells is None:
        return
    points = fields.mesh_points
    if fields.dimension == 1:
        ax.vlines(
            points[:, 0],
            0.0,
            1.0,
            transform=ax.get_xaxis_transform(),
            color="0.35",
            alpha=0.22,
            linewidth=0.45,
            zorder=10,
        )
        return

    if segments is not None:
        from matplotlib.collections import LineCollection
        ax.add_collection(LineCollection(segments, color="k", alpha=0.28, linewidth=0.42, zorder=10))
    else:
        ax.triplot(display[0], color="k", alpha=0.28, linewidth=0.42, zorder=10)


def _draw_component(
    ax: Any,
    mode: Mode,
    number: int,
    component: str,
    quantity: str,
    *,
    cmap: str,
    field: bool,
    normalize: bool,
    material: bool,
    mesh: bool,
    display,
    segments,
) -> tuple[Any | None, Any | None]:
    fields = mode.fields
    selected_quantity = "magnitude" if component in ("E", "H") else quantity
    normalization_label = ""

    artist = None
    if field:
        data = np.asarray(fields.quantity(component, selected_quantity), dtype=np.float64)
        data, normalization_label = _normalised(data, normalize)
        if fields.dimension == 1:
            ax.plot(fields.x, data, color="tab:blue", linewidth=1.7)
            ax.axhline(0.0, color="0.35", linewidth=0.65, alpha=0.5)
            ax.set_ylabel(f"{component} {selected_quantity}{normalization_label}")
            ax.grid(True, alpha=0.22)
        else:
            x, y = fields.coordinates
            if fields.layout in ("structured", "curvilinear"):
                limits = _colour_limits(data, selected_quantity)
                artist = ax.pcolormesh(x, y, data, shading="auto", cmap=cmap, **limits)
            elif display is not None:
                triangulation, parents = display
                native = _native_sample_data(fields, data)
                if native is None:
                    # Do not globally triangulate samples when native connectivity
                    # is present: that can fill PEC/PMC holes and concave cut-outs.
                    limits = _colour_limits(data, selected_quantity)
                    artist = ax.scatter(
                        np.ravel(x), np.ravel(y), c=np.ravel(data), cmap=cmap,
                        s=12, linewidths=0.0, **limits,
                    )
                else:
                    location, native_values = native
                    limits = _colour_limits(native_values, selected_quantity)
                    if location == "node":
                        artist = ax.tripcolor(
                            triangulation, _display_nodes(fields, mode._mesh_geometry, native_values), shading="gouraud",
                            cmap=cmap, **limits,
                        )
                    else:
                        artist = ax.tripcolor(
                            triangulation, facecolors=native_values[parents], shading="flat",
                            cmap=cmap, **limits,
                        )
            else:
                limits = _colour_limits(data, selected_quantity)
                try:
                    artist = ax.tricontourf(
                        np.ravel(x), np.ravel(y), np.ravel(data), levels=64,
                        cmap=cmap, **limits,
                    )
                except (RuntimeError, ValueError):
                    artist = ax.scatter(
                        np.ravel(x), np.ravel(y), c=np.ravel(data), cmap=cmap,
                        s=12, linewidths=0.0, **limits,
                    )
    if fields.dimension == 1:
        ax.set_xlabel("x (m)")
        if not field:
            ax.set_ylabel("material")
    else:
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_aspect("equal", adjustable="box")
    # Field and material are separate display modes.  In particular, field
    # mode must not retain material-interface contours from an earlier layered
    # rendering design.
    material_artist = _draw_material(ax, fields, display, mode._mesh_geometry, opaque=True) if material and not field else None
    if mesh:
        _draw_mesh(ax, fields, display, segments)
    if field:
        ax.set_title(_mode_title(mode, number, component, selected_quantity))
    else:
        ax.set_title(
            f"Mode {number}: material $|n_{{eff}}|$\n"
            f"$n_{{eff}}$={mode.neff.real:.7g}{mode.neff.imag:+.3g}j"
        )
    return artist, material_artist


def visualize(
    source: Mode | ModeSet | SupportsModeVisualization | Any,
    mode: int | Mode = 0,
    component: str | None = None,
    *,
    components: Sequence[str] | str | None = None,
    quantity: str = "real",
    mesh: bool = False,
    material: bool | None = None,
    field: bool = True,
    normalize: bool = False,
    cmap: str | None = None,
    axes: Any | None = None,
    title: str | None = None,
    show: bool = True,
) -> tuple[Any, NDArray[Any]]:
    """Plot one mode using common component and quantity controls.

    ``mode`` is zero-based. A single ``component`` or several ``components``
    may be requested.

    Returns
    -------
    (figure, axes)
        ``axes`` is always a flat NumPy object array containing only the active
        field panels. The function shows the figure by default; pass
        ``show=False`` when embedding it.
    """

    import matplotlib.pyplot as plt

    modes = _coerce_modes(source)
    selected_mode, number = _select_mode(modes, mode)
    field_enabled = bool(field)
    material_enabled = not field_enabled if material is None else bool(material)
    if field_enabled and material_enabled:
        # Explicit material selection takes the panel; the two renderers are
        # intentionally never layered.
        field_enabled = False
    selected_quantity = _canonical_plot_quantity(quantity)
    selected_components = _components_from_arguments(
        selected_mode.fields,
        component,
        components,
    )
    if not field_enabled:
        # A material-only view is independent of field component; render one
        # clear panel even when the default component selection contains all
        # six E/H components.
        selected_components = selected_components[:1]
    mesh_enabled = bool(mesh)
    colour_map = cmap or (
        "twilight" if selected_quantity == "phase" else
        "RdBu_r" if selected_quantity in ("real", "imag") else
        "viridis"
    )

    if axes is None:
        columns = min(3, len(selected_components))
        rows = int(ceil(len(selected_components) / columns))
        figure, grid = plt.subplots(
            rows,
            columns,
            figsize=(5.0 * columns, 4.0 * rows),
            squeeze=False,
            constrained_layout=True,
        )
        flat_axes = np.asarray(grid, dtype=object).ravel()
        for unused in flat_axes[len(selected_components):]:
            unused.set_visible(False)
    else:
        flat_axes = np.atleast_1d(np.asarray(axes, dtype=object)).ravel()
        if flat_axes.size < len(selected_components):
            raise ValueError(
                f"Need {len(selected_components)} axes, received {flat_axes.size}."
            )
        figure = flat_axes[0].figure

    active_axes = flat_axes[:len(selected_components)]
    fields = selected_mode.fields
    geometry = selected_mode._mesh_geometry
    display = _native_triangulation(fields, geometry)
    segments = None
    if mesh_enabled and display is not None and geometry is not None:
        from fem.common._mesh_display import sample_edges
        segments = sample_edges(fields.mesh_points, fields.mesh_cells[:, :3], geometry)
    for ax, selected_component in zip(active_axes, selected_components, strict=True):
        component_cmap = (
            "viridis"
            if cmap is None and selected_component in ("E", "H")
            else colour_map
        )
        artist, material_artist = _draw_component(
            ax,
            selected_mode,
            number,
            selected_component,
            selected_quantity,
            cmap=component_cmap,
            field=field_enabled,
            normalize=normalize,
            material=material_enabled,
            mesh=mesh_enabled,
            display=display,
            segments=segments,
        )
        if artist is not None:
            figure.colorbar(artist, ax=ax, shrink=0.88)
        if material_artist is not None:
            material_bar = figure.colorbar(material_artist, ax=ax, shrink=0.88)
            material_bar.set_label(r"material $|n_{eff}|$")
    if title is not None:
        figure.suptitle(str(title))
    if show:
        plt.show()
    return figure, np.asarray(active_axes, dtype=object)


__all__ = ["SupportsModeVisualization", "visualize"]
