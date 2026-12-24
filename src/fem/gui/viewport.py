"""CAD preview and tetrahedral mesh views for the workbench."""

from functools import lru_cache
from math import dist

import gmsh
import numpy as np
from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget
import pyvista as pv
from pyvistaqt import QtInteractor
from vtkmodules.vtkRenderingCore import vtkCellPicker

from fem import shapes
from fem.common._mesh_display import edge_lines, triangle_surface
from fem.common._mesh_section import _curved_section
from fem.common._occ import add_shape
from fem.common.errors import GeometryError
from fem.mesh.gmsh_session import gmsh_session

from .project import conductor_names, gap_circle, port_box, port_circle

_MM = 1e3  # The project solver uses SI. All VTK coordinates here are in millimetres.
_PALETTE = ("#26afa9", "#6b99e1", "#b790d4", "#dfaa55", "#7eb66b")
_PRESET_COLOURS = {
    "Vacuum": "#cedbe8",
    "Air": "#98cde8",
    "PEC": "#8397ab",
    "Copper": "#d38048",
    "Gold": "#ddb143",
    "Silver": "#c1cedc",
    "Tungsten": "#697587",
}
_SECTIONS = {"x": "YZ", "y": "XZ", "z": "XY"}
_FACES = ("x-", "x+", "y-", "y+", "z-", "z+", "surface")
_OUTER, _INNER, _MONITOR = "#366798", "#8854b5", "#008274"


@lru_cache(maxsize=64)
def _surface(shape, later=()):
    """Use OCC's display triangles. Never run the physical mesher for a model edit."""
    if isinstance(shape, shapes.Sheet) and not later:
        # Reuse the profile tessellation. Insert the constant coordinate exactly,
        # including on vertical planes where an OCC rotation can leave roundoff.
        surface = _surface(shape.shape).copy()
        surface.points = np.insert(
            surface.points[:, :2], "xyz".index(shape.axis), shape.position * _MM, axis=1
        )
        return surface
    with gmsh_session(gmsh) as occ:
        origin = (0,) * shape.dimension
        solid = add_shape(gmsh, shape, origin, _MM)
        if later:
            # The radiation mesher assigns every fragment to its last owner.
            # Keep all remaining pieces, including disconnected ones.
            tools = [add_shape(gmsh, other, origin, _MM) for other in later]
            # Reusing the original tool's face tags can leave its STL normals
            # pointing out of the tool instead of into the new cavity.
            option = "Geometry.OCCBooleanPreserveNumbering"
            previous = gmsh.option.getNumber(option)
            try:
                gmsh.option.setNumber(option, 0)
                pieces, _ = occ.cut([solid], tools)
            finally:
                gmsh.option.setNumber(option, previous)
            # Sheets live in 3D but their OCC entities are two-dimensional.
            if not any(dim == solid[0] for dim, _ in pieces):
                return None
        occ.synchronize()
        gmsh.model.mesh.importStl()
        ids, coordinates, _ = gmsh.model.mesh.getNodes()
        _, triangles = gmsh.model.mesh.getElementsByType(2)
    if not len(triangles):
        raise GeometryError("The solid has no displayable faces.")
    order = np.argsort(ids)
    faces = order[np.searchsorted(ids[order], triangles)].reshape(-1, 3)
    # Merge coincident vertices within this solid only. The poles of a sphere
    # can have degenerate triangles that should not turn into edges.
    points = coordinates.reshape(-1, 3)
    if isinstance(shape, shapes.Sheet):
        points[:, "xyz".index(shape.axis)] = shape.position * _MM
    surface = pv.PolyData.from_regular_faces(points, faces)
    return surface.clean(polys_to_lines=False)


def _model_surfaces(model):
    """Apply geometry in order. A two-sided sheet never removes volume."""
    objects = [model.shapes[name] for name in model.roots]
    bounds = np.asarray([shape.bounds for shape in objects]).reshape(-1, 3, 2)
    volume = np.array([not isinstance(shape, shapes.Sheet) for shape in objects])
    solids = {}
    for i, name in enumerate(model.roots):
        later = ()
        if i + 1 < len(objects):
            # Adjacent layers commonly share an entire face. Avoid Boolean
            # operations for these, allowing for roundoff in expression values.
            lo = np.maximum(bounds[i, :, 0], bounds[i + 1 :, :, 0])
            hi = np.minimum(bounds[i, :, 1], bounds[i + 1 :, :, 1])
            tolerance = 8 * np.finfo(float).eps * np.maximum(np.abs(hi), np.abs(lo))
            overlap = hi - lo > tolerance
            if not volume[i]:
                # In the normal direction, a sheet is replaced only by a
                # coplanar sheet or by the interior of a later volume. Keep
                # sheets on a substrate face even if the substrate came last.
                k = "xyz".index(objects[i].axis)
                level = objects[i].position
                low, high = bounds[i + 1 :, k, :].T
                eps = np.maximum(tolerance[:, k], 1e-14)
                embedded = (low < level - eps) & (high > level + eps)
                coplanar = ~volume[i + 1 :] & (np.abs(low - level) <= eps)
                overlap[:, k] = embedded | coplanar
            overlaps = np.all(overlap, axis=1)
            later = tuple(objects[i + 1 + j] for j in np.flatnonzero(overlaps))
        try:
            surface = _surface(objects[i], later) if later else _surface(objects[i])
        except Exception as exc:
            raise GeometryError(f"Cannot preview {name}. {exc}") from exc
        if surface is not None:
            solids[name] = surface
    return solids


def _face_ids(mesh, shape):
    """Only a complete triangle on a bounding plane belongs to a named side."""
    if isinstance(shape, shapes.Sheet):
        return np.full(mesh.n_cells, _FACES.index(shape.axis + "+"), dtype=np.uint8)
    xyz = mesh.points[mesh.regular_faces]
    ids = np.full(mesh.n_cells, _FACES.index("surface"), dtype=np.uint8)
    for axis, (lo, hi) in enumerate(np.asarray(shape.bounds).reshape(3, 2) * _MM):
        tolerance = (hi - lo) * 1e-8
        for side, value in enumerate((lo, hi)):
            mask = np.all(np.abs(xyz[:, :, axis] - value) <= tolerance, axis=1)
            ids[mask] = 2 * axis + side
    return ids


def _sheet_hosts(solids, sheets):
    """Reveal conductors on or inside a substrate without moving a coincident face."""
    if not sheets:
        return set()
    bounds = np.asarray([part.bounds for part in solids.values()]).reshape(-1, 3, 2)
    hosts = np.zeros(len(solids), dtype=bool)
    for name, axis in sheets.items():
        sheet = np.asarray(solids[name].bounds).reshape(3, 2)
        lo = np.maximum(sheet[:, 0], bounds[:, :, 0])
        hi = np.minimum(sheet[:, 1], bounds[:, :, 1])
        normal = "xyz".index(axis)
        hosts |= (hi[:, normal] >= lo[:, normal] - 1e-9) & np.all(
            np.delete(hi - lo, normal, axis=1) > 0, axis=1
        )
    return {name for name, hit in zip(solids, hosts, strict=True) if hit} - sheets.keys()


def _mesh_surface(points, faces, regions, geometry):
    """Colour the mapped faces, drawing only edges of the original triangles."""
    surface, parents = triangle_surface(points, faces, geometry)
    if regions is not None:
        surface.cell_data["region"] = regions[parents]
    lines = None
    if geometry is not None:
        # Keep the surrounding vacuum points out of the camera bounds.
        lines = edge_lines(points, faces, geometry).clean(point_merging=False)
    return surface, lines


def _skin(grid):
    """Extract oriented faces with their original corner and material IDs."""
    options = {"algorithm": "dataset_surface"} if pv.version_info >= (0, 47) else {}
    skin = grid.extract_surface(**options)
    return skin.point_data["vtkOriginalPointIds"][skin.regular_faces], skin.cell_data.get("region")


def _object_mesh(grid, elements, tags, background, metal, region_count, geometry):
    """Show the physical object surfaces without the surrounding air box."""
    triangles, values = [], []
    if metal is not None and len(metal):
        triangles.append(metal)
        values.append(np.full(len(metal), region_count))
    if tags is not None and background is not None:
        inside = np.asarray(tags) != background
        if inside.any():
            # Keeping the original point numbering lets us recognise shared
            # dielectric and conductor faces even for a very thin coating.
            parts = pv.UnstructuredGrid({pv.CellType.TETRA: elements[inside]}, grid.points)
            parts.cell_data["region"] = grid.cell_data["region"][inside]
            faces, regions = _skin(parts)
            triangles.append(faces)
            values.append(regions)
    if not triangles:
        return None
    faces = np.concatenate(triangles)
    regions = np.concatenate(values)
    if len(triangles) > 1:
        # Coincident faces represent one interface. Give the wall precedence.
        _, keep = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
        faces, regions = faces[keep], regions[keep]
    return _mesh_surface(grid.points, faces, regions, geometry)


def _port_outline(axis, position, aperture, circle=None):
    if circle is not None:
        u, v, radius = circle
        angle = np.linspace(0, 2 * np.pi, 128, endpoint=False)
        points = np.column_stack((u + radius * np.cos(angle), v + radius * np.sin(angle)))
    else:
        u0, u1, v0, v1 = aperture
        points = np.array([(u0, v0), (u1, v0), (u1, v1), (u0, v1)], dtype=float)
    xyz = np.insert(points, "xyz".index(axis), position, axis=1)
    return pv.lines_from_points(xyz * _MM, close=True)


def _gap_geometry(axis, bounds, circle):
    """Return the gap volume and its visible edges, in millimetres."""
    if circle is None:
        box = pv.Box(bounds=np.asarray(bounds) * _MM)
        return box, box.outline()
    index = "xyz".index(axis)
    lo, hi = bounds[2 * index : 2 * index + 2]
    cylinder = pv.Cylinder(
        center=np.insert(circle[:2], index, (lo + hi) / 2) * _MM,
        direction=np.eye(3)[index],
        radius=circle[2] * _MM,
        height=(hi - lo) * _MM,
        resolution=128,
    )
    # Weld the caps to the wall. Only the two contact rims are sharp edges.
    gap = cylinder.clean().triangulate()
    return gap, gap.extract_feature_edges(feature_angle=30)


def _port_grid(outline):
    """Mark a numerical port with an open, planar grid inside its outline."""
    origin, u, _, v = outline.points
    a, b = u - origin, v - origin
    segments = []
    for edge, span in ((a, b), (b, a)):
        count = 4 if np.linalg.norm(edge) > np.linalg.norm(span) else 2
        for t in range(1, count):
            start = origin + edge * (t / count)
            segments.extend((start, start + span))
    return pv.line_segments_from_points(np.asarray(segments))


def _nested_cylinders(model, conductors, solids):
    """Reveal later dielectric fills without cutting away the actual metal end caps."""
    shells, nested = [], set()
    for name in solids:
        shape = model.shapes[name]
        circle = port_circle(shape)
        if circle is None:
            continue
        axis, centre, radius = circle
        index = 2 * "xyz".index(axis)
        lo, hi = shape.bounds[index : index + 2]
        if name in conductors:
            shells.append((name, axis, centre, radius, lo, hi))
            continue
        for outer, normal, origin, bore_limit, start, stop in shells:
            if (
                normal == axis
                and start <= lo
                and hi <= stop
                and dist(origin, centre) + radius < bore_limit
            ):
                nested.update((outer, name))
    return nested


class Viewport(QWidget):
    """A pickable solid model, an exterior mesh and axis-aligned mesh sections."""

    picked = Signal(str)
    face_picked = Signal(str, str)
    base_picked = Signal(object)
    pick_cancelled = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.plotter = QtInteractor(self, auto_update=False)
        # PyVista's default file drops would insert actors outside the project history.
        self.plotter.interactor.setAcceptDrops(False)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.domain_key = QLabel()
        self.domain_key.setWordWrap(True)
        self.domain_key.setTextFormat(Qt.TextFormat.RichText)
        self.domain_key.setStyleSheet("background: #edf3f9; padding: 5px 10px;")
        self.domain_key.hide()
        layout.addWidget(self.domain_key)
        self.port_key = QLabel()
        self.port_key.setWordWrap(True)
        self.port_key.setTextFormat(Qt.TextFormat.PlainText)
        self.port_key.setStyleSheet("background: #fff2dc; padding: 5px 10px; color: #91400d;")
        self.port_key.hide()
        layout.addWidget(self.port_key)
        layout.addWidget(self.plotter.interactor)
        self.plotter.set_background("#fafcff", top="#e4eef9")
        self.plotter.enable_parallel_projection()
        self.plotter.add_axes(interactive=False, color="#254260", viewport=(0, 0, 0.17, 0.21))
        self._mode = None
        self._depth = 0.0
        self._views = {}
        self._grid = None
        self._geometry = None
        self._domain_mesh = None
        self._object_mesh = None
        self._domain = None
        self._auto_domain = False
        self._showing_domain = False
        self._outlines = {}
        self._parts = {}
        self._face_ids = {}
        self._boundaries = {}
        self._face_mode = False
        self._port_pick = False
        self._lumped_pick = False
        self._port_axes = {}
        self._port_highlight = None
        self._framed_port = False
        self._highlight = None
        self._showing_profile = False
        self._shapes = {}
        self._roots = set()
        self._hidden = set()
        self._selected = None
        self._preview = None
        self._press = None
        self._drawing = None
        self._anchor = None
        self.plotter.interactor.setMouseTracking(True)
        self.plotter.interactor.installEventFilter(self)

    def _add(self, name, mesh, *, pickable=False, **kwargs):
        return self.plotter.add_mesh(
            mesh,
            name=name,
            pickable=pickable,
            render=False,
            reset_camera=False,
            show_scalar_bar=False,
            **kwargs,
        )

    def set_model(self, project, resolved):
        """Replace the model only after the new CAD operations have succeeded."""
        self.abort_pick()
        materials = {f.name: f.material for f in project.features}
        metals = set(conductor_names(project))
        colours = dict.fromkeys(metals, "#a3b1bf")
        colours.update(_PRESET_COLOURS)
        for i, m in enumerate(project.materials):
            colours[m.name] = "#b38959" if m.kind == "Conductor" else _PALETTE[i % len(_PALETTE)]
        self._impedances = {m.name for m in project.materials if m.kind == "Impedance"}
        solids = _model_surfaces(resolved)
        self.clear_domain()
        auto = project.settings.auto_domain
        old_bounds = self._solid_bounds() if auto and self._auto_domain else None
        self._shapes = resolved.shapes
        self._roots = set(resolved.roots)
        self._hidden.intersection_update(self._roots)
        self._selected = self._preview = None
        self._highlight = None
        self._showing_profile = False
        self._port_highlight = None
        self.port_key.hide()
        self._port_axes = {port.name: port.axis for port in project.ports}
        self._microstrip = {port.name for port in project.ports if port.microstrip}
        self._circles = resolved.circles
        self._grid = None
        self._geometry = None
        self._domain_mesh = None
        self._object_mesh = None
        # A port preview or Apply can rebuild the model before clear_port().
        # Keep the modelling camera saved before the temporary close-up.
        if not self._framed_port:
            self._save_view()
        self._framed_port = False
        domain = tuple(np.asarray(resolved.domain) * _MM)
        if domain != self._domain:
            # Changing the wavelength or PML should not rotate the model or
            # zoom away from the geometry. Mesh views do need new extents.
            self._views = {"model": self._views["model"]} if old_bounds is not None else {}
        self._domain = domain
        self._auto_domain = auto
        self._mode = "model"
        self.plotter.clear()
        self.plotter.enable_lightkit()
        # Bring out the side walls of holes and recesses as the model rotates.
        self.plotter.add_light(
            pv.Light(position=(-0.7, -0.2, 0.7), light_type="camera light", intensity=0.45)
        )
        self._draw_domain(resolved)
        self._parts.clear()
        # Reveal a circular guide even before placing its first port.
        self._conductors = {k for k in solids if materials[k] in metals}
        self._terminals = {
            k for k in self._conductors if port_box(self._shapes[k]) or gap_circle(self._shapes[k])
        }
        self._sheets = {
            k: self._shapes[k].axis for k in solids if isinstance(self._shapes[k], shapes.Sheet)
        }
        self._sheet_hosts = _sheet_hosts(solids, self._sheets)
        self._nested = _nested_cylinders(resolved, self._conductors, solids)
        self._transparent = self._nested | self._sheet_hosts
        if resolved.ports.keys() - self._microstrip:
            self._transparent |= self._conductors - self._sheets.keys()
        self._face_ids.clear()
        self._boundaries.clear()
        for assignment in getattr(project, "boundaries", ()):
            self._boundaries.setdefault(assignment.solid, {})[assignment.face] = assignment.material
        for name, surface in solids.items():
            colour = colours.get(materials[name], _PALETTE[0])
            body = self._add(
                f"solid:{name}",
                surface,
                color=colour,
                ambient=0.2,
                diffuse=0.78,
                specular=0.1,
                pickable=True,
                smooth_shading=True,
                split_sharp_edges=True,
            )
            edges = surface.extract_feature_edges(feature_angle=30)
            line = None
            if edges.n_cells:
                line = self._add(f"edges:{name}", edges, color="#254860", line_width=1.3)
            self._parts[name] = body, line, colour
        for port in project.ports:
            if port.name not in resolved.ports:
                continue
            position, aperture, amplitude = resolved.ports[port.name]
            outline = _port_outline(port.axis, position, aperture, self._circles.get(port.name))
            colour = "#e4553c" if amplitude else "#2b61bb"
            if port.microstrip:
                self._add(
                    f"port_grid:{port.name}",
                    _port_grid(outline),
                    color=colour,
                    opacity=0.65,
                    lighting=False,
                    line_width=1.3,
                )
            self._add(
                f"port:{port.name}",
                outline,
                color=colour,
                lighting=False,
                line_width=2.6 if port.microstrip else 4,
            )
        for name, bounds in getattr(resolved, "gaps", {}).items():
            gap, rim = _gap_geometry(self._port_axes[name], bounds, self._circles.get(name))
            self._add(f"gap:{name}", gap, color="#ef6b37", opacity=0.32, lighting=False)
            self._add(f"port:{name}", rim, color="#c84a19", lighting=False, line_width=3)
        self._update_parts()
        self._restore_view()
        if old_bounds is not None and self._solid_bounds() != old_bounds:
            self.fit_solids()

    def _draw_domain(self, radiation):
        x1, x2, y1, y2, z1, _ = self._domain
        a, b = x2 - x1, y2 - y1
        step = max(a, b) / 18
        nx, ny = (max(2, 2 * round(span / (2 * step))) for span in (a, b))
        self._pitch = np.array([a / nx, b / ny])
        grid = pv.Plane(
            center=((x1 + x2) / 2, (y1 + y2) / 2, z1),
            i_size=a,
            j_size=b,
            i_resolution=nx,
            j_resolution=ny,
        )
        self._add("grid", grid, style="wireframe", color="#c6d5e3", lighting=False)
        self._outlines.clear()
        labels = []

        def outline(name, bounds, color, text):
            self._outlines[name] = self._add(
                name, pv.Box(bounds=bounds).outline(), color=color, lighting=False, line_width=1.3
            )
            labels.append(f'<span style="color:{color}">■&nbsp; {text}</span>')

        outer = "PML exterior"
        if radiation.pml_thickness is not None:
            outer += f" · {radiation.pml_thickness * _MM:.4g} mm thick"
        interface = "PML interface"
        if radiation.pml_distance is not None:
            interface += f" · {radiation.pml_distance * _MM:.4g} mm gap"
        outline("domain", self._domain, _OUTER, outer)
        outline("pml_interface", np.asarray(radiation.physical_domain) * _MM, _INNER, interface)
        if radiation.monitor is not None:
            outline("nf2ff", np.asarray(radiation.monitor) * _MM, _MONITOR, "NF2FF monitor")
        self.domain_key.setText(" &nbsp;&nbsp; ".join(labels))
        self._style_domain(False)

    def _style_domain(self, inspecting):
        for actor in self._outlines.values():
            actor.prop.opacity = 0.95 if inspecting else 0.36
            actor.prop.line_width = 1.9 if inspecting else 1.1
        self.plotter.actors["grid"].prop.opacity = 0.22 if inspecting else 0.55
        self.domain_key.setVisible(inspecting)
        if inspecting:
            self._add(
                "pml_shell", pv.Box(bounds=self._domain), color=_OUTER, opacity=0.04, lighting=False
            )
        else:
            self.plotter.remove_actor("pml_shell", reset_camera=False, render=False)

    def show_domain(self):
        """Inspect the full outer box without losing the current modelling camera."""
        self.abort_pick()
        self.clear_port()
        self.show_model()
        if not self._showing_domain:
            self._save_view()
            self._showing_domain = True
            self._style_domain(True)
        self.fit()

    def clear_domain(self):
        if self._showing_domain:
            self._showing_domain = False
            self._style_domain(False)
            self._restore_view()

    def _frame_small_gap(self, bounds):
        """Show both wire ends when the feed occupies less than 10% of the view."""
        p = self.plotter
        span = np.ptp(bounds, axis=1).max() * max(1.0, self.height() / max(self.width(), 1))
        if span * 5 >= p.camera.parallel_scale:
            return
        self._save_view()
        self._framed_port = True
        # Translate the eye with the focus to retain the viewing angle and roll.
        eye, focus, up = p.camera_position
        centre = bounds.mean(axis=1)
        p.camera_position = (centre + (np.asarray(eye) - focus), centre, up)
        p.camera.parallel_scale = span * 1.75

    def show_port(self, name):
        """Reveal a guide aperture or both terminals of a lumped port."""
        if name not in self._port_axes:
            raise ValueError(f"Unknown port {name!r}.")
        self.abort_pick()
        self.clear_port()
        self.clear_domain()
        self.clear_profile()
        self.show_model()
        axis = self._port_axes[name]
        index = "xyz".index(axis)
        actors = self.plotter.actors
        outline = actors[f"port:{name}"]
        bounds = np.asarray(outline.bounds).reshape(3, 2)
        lo, hi = bounds[index]
        if f"gap:{name}" in actors:
            gap = actors[f"gap:{name}"].mapper.dataset
            faces = gap.regular_faces
            terminals = np.ptp(gap.points[faces, index], axis=1) == 0
            surface = pv.PolyData.from_regular_faces(gap.points, faces[terminals])
            title, extent = "Lumped port", f"{lo:.6g} to {hi:.6g} mm"
            if name in self._circles:
                self._frame_small_gap(bounds)
                title = "Cylindrical lumped port"
                extent += f"   ·   Radius {self._circles[name][2] * _MM:.6g} mm"
        else:
            points = outline.mapper.dataset.points
            surface = pv.PolyData.from_regular_faces(points, np.arange(len(points))[None, :])
            title, extent = "Waveguide port", f"{lo:.6g} mm"
            if name in self._circles:
                title = "Circular waveguide port"
                extent += f"   ·   Radius {self._circles[name][2] * _MM:.6g} mm"
            elif name in self._microstrip:
                title = "Microstrip port   ·   Numerical cross-section"
                width, height = np.delete(np.ptp(bounds, axis=1), index)
                extent += f"   ·   {width:.6g} × {height:.6g} mm"
        self._add(
            "port_face",
            surface,
            color="#ff8922",
            opacity=0.26 if name in self._microstrip else 0.88,
            lighting=False,
        )
        # A centred line marks the geometric axis without implying propagation direction.
        centre = bounds.mean(axis=1)
        arm = np.zeros(3)
        arm[index] = (hi - lo) / 2 + max(
            np.ptp(bounds, axis=1).max() * 0.30, self.plotter.camera.parallel_scale * 0.09
        )
        self._add(
            "port_axis",
            pv.Line(centre - arm, centre + arm),
            color="#993608",
            line_width=3,
            lighting=False,
        )
        self._port_highlight = outline, outline.prop.color, outline.prop.line_width, name
        outline.prop.color = "#d04f06"
        outline.prop.line_width = 4.5
        self.port_key.setText(
            f"■  {title}   ·   {name}   ·   {axis.upper()} axis   ·   {axis} = {extent}"
        )
        self.port_key.show()
        self._update_parts()
        self.plotter.reset_camera_clipping_range()
        self.plotter.render()

    def clear_port(self):
        if self._port_highlight is None:
            return
        outline, colour, width, _ = self._port_highlight
        self._port_highlight = None
        outline.prop.color = colour
        outline.prop.line_width = width
        self.port_key.hide()
        for key in ("port_face", "port_axis"):
            self.plotter.remove_actor(key, reset_camera=False, render=False)
        self._update_parts()
        if self._framed_port:
            self._framed_port = False
            self._restore_view()
        else:
            self.plotter.render()

    def preview_feature(self, name, position=None):
        """Highlight a placement until the next set_model. Its reference point is in metres."""
        if name not in self._shapes:
            raise ValueError(f"Unknown feature {name!r}.")
        self._preview = name
        self.plotter.remove_actor("origin", reset_camera=False, render=False)
        if position is not None:
            xyz = np.asarray(position) * _MM
            arms = np.eye(3) * max(self._pitch) * 0.52
            points = np.stack((xyz - arms, xyz + arms), axis=1).reshape(6, 3)
            self._add(
                "origin",
                pv.line_segments_from_points(points),
                color="#9b1e47",
                line_width=3,
                lighting=False,
            )
        self.select(name)

    def show_profile(self, profile, axis, offset):
        """Show a 2D CAD profile in the sorted local axes of a work plane, in metres."""
        if axis not in _SECTIONS or self._domain is None:
            raise ValueError("Choose an x, y or z work plane in a model first.")
        index = "xyz".index(axis)
        aperture = np.delete(np.array(self._domain).reshape(3, 2), index, axis=0).ravel()
        frame = _port_outline(axis, offset, aperture / _MM)
        plane = pv.PolyData.from_regular_faces(frame.points, np.array([[0, 1, 2, 3]]))
        if profile is not None:
            if profile.dimension != 2:
                raise ValueError("A work plane requires a two-dimensional profile.")
            sketch = _surface(shapes.Sheet(shape=profile, axis=axis, position=offset))
        self.clear_domain()
        self.clear_port()
        self.show_model()
        self._showing_profile = True
        self._update_parts()
        for key in ("profile", "profile_edges"):
            self.plotter.remove_actor(key, reset_camera=False, render=False)
        self._add("workplane", plane, color="#469ad0", lighting=False, opacity=0.16)
        self._add("plane_frame", frame, color="#1876aa", lighting=False, line_width=2)
        if profile is not None:
            self._add("profile", sketch, color="#ffb755", opacity=0.8, lighting=False)
            self._add(
                "profile_edges",
                sketch.extract_feature_edges(),
                color="#a8510b",
                lighting=False,
                line_width=2.6,
            )
        self.plotter.reset_camera_clipping_range()
        self.plotter.render()

    def clear_profile(self):
        if not self._showing_profile:
            return
        self._showing_profile = False
        for name in ("workplane", "plane_frame", "profile", "profile_edges"):
            self.plotter.remove_actor(name, reset_camera=False, render=False)
        self._update_parts()
        self.plotter.render()

    def set_face_mode(self, enabled):
        self._set_picker(enabled, through_metal=False)

    def set_port_pick(self, enabled):
        """Pick the inner guide face through even a fully enclosed conductor."""
        self._set_picker(enabled, through_metal=enabled)

    def set_lumped_pick(self, enabled):
        """Pick rectangular or round terminals through a dielectric substrate."""
        self._set_picker(enabled, through_metal=False, terminals=enabled)

    def _set_picker(self, enabled, *, through_metal, terminals=False):
        if enabled:
            self.clear_port()
        self._face_mode = enabled
        self._port_pick = through_metal
        self._lumped_pick = terminals
        self.highlight_face(None, None)

    def highlight_face(self, name, face):
        """Tint just the indicated solid side. Pass None to clear the tint."""
        self._highlight = (name, face) if name in self._parts and face in _FACES else None
        if self._highlight:
            self._selected = None
            self.plotter.remove_actor("operand", reset_camera=False, render=False)
        self._update_parts()
        self.plotter.render()

    def _ids_for(self, name):
        if name not in self._face_ids:
            mapper = self._parts[name][0].mapper
            # Freeze the output of VTK's normal filter so a redraw cannot drop
            # the colours. Keep per-actor arrays off the shared OCC surface.
            mapper.SetInputData(mapper.dataset.copy(deep=False))
            self._face_ids[name] = _face_ids(mapper.dataset, self._shapes[name])
        return self._face_ids[name]

    def _paint_faces(self, name, body):
        # Per-triangle colours keep highlights on the exact CAD surface without
        # fighting the depth buffer or obscuring cut-outs with an overlay.
        assignments = self._boundaries.get(name, {})
        selected = self._highlight and self._highlight[0] == name
        mapper = body.mapper
        if not assignments and not selected:
            mapper.ScalarVisibilityOff()
            return
        colours = np.tile(body.prop.color.int_rgb, (len(_FACES), 1)).astype(np.uint8)
        for face, material in assignments.items():
            if face in _FACES:
                index = slice(None) if face == "surface" else _FACES.index(face)
                tint = "#865cc1" if material in self._impedances else "#ec7627"
                colours[index] = pv.Color(tint).int_rgb
        if selected:
            face = self._highlight[1]
            if face == "surface" or self._sheets.get(name) == face[0]:
                index = slice(None)
            else:
                index = _FACES.index(face)
            colours[index] = pv.Color("#ffac36").int_rgb
        mapper.dataset.cell_data["face_colour"] = colours[self._ids_for(name)]
        mapper.SetScalarModeToUseCellFieldData()
        mapper.SelectColorArray("face_colour")
        mapper.SetColorModeToDirectScalars()
        mapper.ScalarVisibilityOn()

    def select(self, name):
        name = self._preview or name
        self._selected = name
        self._highlight = None
        if self._mode != "model":
            return
        self.plotter.remove_actor("operand", reset_camera=False, render=False)
        self.plotter.remove_actor("operand_edges", reset_camera=False, render=False)
        if name in self._shapes and name not in self._roots:
            surface = _surface(self._shapes[name])
            self._add("operand", surface, color="#ff9c31", opacity=0.68 if self._preview else 0.48)
            if self._preview:
                edges = surface.extract_feature_edges(feature_angle=30)
                if edges.n_cells:
                    self._add("operand_edges", edges, color="#a8510b", line_width=2.4)
        self._update_parts()
        self.plotter.render()

    def set_visible(self, name, visible):
        if visible:
            self._hidden.discard(name)
        else:
            self._hidden.add(name)
        self._update_parts()
        self.plotter.render()

    def reset_visibility(self):
        self._hidden.clear()
        self._update_parts()
        self.plotter.render()

    def _update_parts(self):
        for name, (body, edges, colour) in self._parts.items():
            selected = self._selected == name
            body.visibility = self._mode == "model" and (
                name == self._preview or name not in self._hidden
            )
            body.prop.color = "#ffb755" if selected else colour
            self._paint_faces(name, body)
            through = self._port_pick and name in self._conductors
            if self._lumped_pick:
                # After a sheet has been picked, let the next ray reach a
                # second, parallel sheet even when their footprints coincide.
                first = name in self._sheets and self._highlight and self._highlight[0] == name
                through = name not in self._terminals or first
            body.pickable = not through
            if self._port_highlight and self._port_highlight[-1] in self._microstrip:
                # Keep the printed strip and its ground visible at the section.
                body.prop.opacity = 1.0 if name in self._sheets else 0.35
            elif self._port_highlight:
                body.prop.opacity = 0.08 if name in self._conductors else 0.12
            elif through:
                body.prop.opacity = 0.12
            elif self._preview or self._showing_profile:
                # A placement inside an existing solid should remain visible.
                body.prop.opacity = 0.68 if selected else 0.28
            elif not self._drawing:
                body.prop.opacity = 0.4 if name in self._transparent else 1.0
            if edges is not None:
                edges.visibility = body.visibility
                bore = name in self._nested and name not in self._conductors
                rim = "#0a7783" if bore else "#254860"
                edges.prop.color = "#a8510b" if selected else rim
                edges.prop.line_width = 2.4 if selected or bore else 1.3
                edges.prop.opacity = 0.4 if bore and self._circles else 1.0

    def begin_pick(self, kind):
        """Pick a base in the XY workplane, keeping the original camera for editing."""
        if kind not in ("Brick", "Cylinder") or self._domain is None:
            raise ValueError("Choose Brick or Cylinder in a model first.")
        self.abort_pick()
        self.clear_domain()
        self.clear_port()
        self.show_model()
        self._save_view()
        self._drawing = kind
        self._press = None
        self.plotter.interactor.setFocus()
        self.plotter.interactor.setCursor(Qt.CrossCursor)
        self._opacity = {k: body.prop.opacity for k, (body, _, _) in self._parts.items()}
        for body, _, _ in self._parts.values():
            body.prop.opacity = 0.18
        self.orient("z")

    def abort_pick(self):
        if not self._drawing:
            return
        self._drawing = self._anchor = self._press = None
        self.plotter.interactor.unsetCursor()
        for name in ("anchor", "outline"):
            self.plotter.remove_actor(name, reset_camera=False, render=False)
        for k, opacity in self._opacity.items():
            self._parts[k][0].prop.opacity = opacity
        self._restore_view()

    def _workplane(self, x, y, snap):
        """Intersect the parallel projection ray with the bottom of the domain."""
        renderer = self.plotter.renderer
        direction = np.array(renderer.camera.direction)
        if not all(renderer.GetSize()) or abs(direction[2]) < 1e-9:
            return None
        renderer.SetDisplayPoint(x, y, 0)
        renderer.DisplayToWorld()
        point = np.array(renderer.GetWorldPoint())
        if not point[3]:
            return None
        p = point[:3] / point[3]
        xy = p[:2] + direction[:2] * ((self._domain[4] - p[2]) / direction[2])
        if snap:
            origin = np.array(self._domain[:4:2])
            xy = origin + self._pitch * np.round((xy - origin) / self._pitch)
        return xy if np.isfinite(xy).all() else None

    def _draw_base(self, x, y, *, snap, click):
        point = self._workplane(x, y, snap)
        if point is None:
            return
        z = self._domain[4]
        if self._anchor is None:
            self._anchor = point
            self._add("anchor", pv.PolyData(np.r_[point, z]), color="#df521c", point_size=10)
            self.plotter.render()
            return

        a, b = self._anchor
        if self._drawing == "Brick":
            x1, x2 = sorted((a, point[0]))
            y1, y2 = sorted((b, point[1]))
            values = (x1, x2, y1, y2)
            extent = min(x2 - x1, y2 - y1)
            vertices = [(x1, y1, z), (x2, y1, z), (x2, y2, z), (x1, y2, z)]
        else:
            extent = np.linalg.norm(point - self._anchor)
            values = (a, b, extent)
            t = np.linspace(0, 2 * np.pi, 80, endpoint=False)
            vertices = np.column_stack(
                (a + extent * np.cos(t), b + extent * np.sin(t), np.full_like(t, z))
            )
        if extent < max(self._pitch) * 1e-9:
            self.plotter.remove_actor("outline", reset_camera=False)
        elif click:
            self.abort_pick()
            self.base_picked.emit(tuple(f"{value:.12g}" for value in values))
        else:
            actor = self.plotter.actors.get("outline")
            if actor is None:
                line = pv.lines_from_points(np.asarray(vertices), close=True)
                self._add("outline", line, color="#df521c", lighting=False, line_width=3)
            else:
                actor.mapper.dataset.points[:] = vertices
            self.plotter.render()

    def eventFilter(self, obj, event):
        """A short left click selects. Pass the full drag through to VTK."""
        if self._mode == "model" and self._preview is None:
            if (
                self._drawing
                and event.type() == QEvent.Type.KeyPress
                and event.key() == Qt.Key_Escape
            ):
                self.pick_cancelled.emit()
                return True
            if event.type() == QEvent.Type.MouseButtonPress and event.button() == Qt.LeftButton:
                self._press = event.position()
                return bool(self._drawing)
            click = (
                event.type() == QEvent.Type.MouseButtonRelease and event.button() == Qt.LeftButton
            )
            if click:
                start, self._press = self._press, None
                if start is None or (event.position() - start).manhattanLength() >= 4:
                    return bool(self._drawing)
            elif self._anchor is None or event.type() != QEvent.Type.MouseMove:
                return False
            ratio = obj.devicePixelRatioF()
            x = round(event.position().x() * ratio)
            y = round((obj.height() - 1 - event.position().y()) * ratio)
            if self._drawing:
                self._draw_base(x, y, snap=event.modifiers() & Qt.ShiftModifier, click=click)
                return click
            picker = vtkCellPicker()
            picker.SetTolerance(0.001)
            picker.Pick(x, y, 0, self.plotter.renderer)
            actor = picker.GetActor()
            name = next((k for k, (body, _, _) in self._parts.items() if body is actor), "")
            if name in self._sheet_hosts:
                # An exact depth tie with a substrate should select the sheet.
                # Keep a genuinely nearer volume pick when the sheet is buried.
                surface_pick = vtkCellPicker()
                surface_pick.SetTolerance(0.001)
                surface_pick.PickFromListOn()
                for sheet in self._sheets:
                    surface_pick.AddPickList(self._parts[sheet][0])
                if (
                    surface_pick.Pick(x, y, 0, self.plotter.renderer)
                    and dist(picker.GetPickPosition(), surface_pick.GetPickPosition()) < 1e-7
                ):
                    picker = surface_pick
                    name = next(k for k in self._sheets if self._parts[k][0] is picker.GetActor())
            if self._face_mode:
                if name and picker.GetCellId() >= 0:
                    face = _FACES[self._ids_for(name)[picker.GetCellId()]]
                    if name in self._sheets:
                        axis = self._sheets[name]
                        direction = self.plotter.camera.direction["xyz".index(axis)]
                        face = axis + ("-" if direction > 0 else "+")
                    self.highlight_face(name, face)
                    self.face_picked.emit(name, face)
                return False
            self.select(name)
            self.picked.emit(name)
        return False

    def set_mesh(self, points, elements, tags=None, *, background=None, metal=None, geometry=None):
        """Keep the tetrahedral topology for skin extraction and the map for display."""
        grid = pv.UnstructuredGrid({pv.CellType.TETRA: elements}, np.asarray(points) * _MM)
        if geometry is not None:
            geometry = dict(geometry, offsets=geometry["offsets"] * _MM)
        self._region_count = 1
        if tags is not None:
            regions, indices = np.unique(tags, return_inverse=True)
            grid.cell_data["region"] = indices.ravel()
            self._region_count = len(regions)
        self._object_mesh = _object_mesh(
            grid, elements, tags, background, metal, self._region_count, geometry
        )
        self._geometry = geometry
        self._domain_mesh = None
        self._grid = grid
        self._remove_mesh()

    @property
    def has_object_mesh(self):
        return self._object_mesh is not None

    def _remove_mesh(self):
        self.plotter.remove_actor("mesh", reset_camera=False, render=False)
        self.plotter.remove_actor("mesh_edges", reset_camera=False, render=False)

    def show_model(self):
        if self._mode != "model":
            self._save_view()
            self._remove_mesh()
            self._mode = "model"
            self._model_visible(True)
            self.select(self._selected)
            self._restore_view()

    def _model_visible(self, visible):
        helpers = {
            "grid",
            "domain",
            "operand",
            "operand_edges",
            "origin",
            "workplane",
            "plane_frame",
            "profile",
            "profile_edges",
        }
        for name, actor in self.plotter.actors.items():
            if (
                name in helpers
                or name in self._outlines
                or name.startswith(("port:", "port_grid:", "gap:"))
            ):
                actor.visibility = visible
        self._update_parts()

    def show_mesh(self, section=False, normal="y", fraction=0.5, *, full_domain=False):
        """Show the object mesh, full domain exterior or an axis-aligned section."""
        self.abort_pick()
        if self._grid is None:
            raise ValueError("Generate a mesh before displaying it.")
        self.clear_domain()
        self.clear_port()
        dataset = self._grid
        lines = None
        depth = 0.0
        mode = "mesh"
        if section:
            mode = normal
            if normal not in _SECTIONS or not 0 <= fraction <= 1:
                raise ValueError("Choose an x, y or z normal and a fraction from 0 to 1.")
            axis = "xyz".index(normal)
            lo, hi = dataset.bounds[2 * axis : 2 * axis + 2]
            origin = list(dataset.center)
            depth = (1 - fraction) * lo + fraction * hi
            origin[axis] = depth
            # At the minimum face, VTK needs the outward normal to keep coplanar faces.
            direction = "-" + normal if fraction == 0 else normal
            if self._geometry is None:
                dataset = dataset.slice(normal=direction, origin=origin)
            else:
                dataset, lines = _curved_section(
                    dataset.points,
                    dataset.cell_connectivity.reshape(-1, 4),
                    self._geometry,
                    origin,
                    direction,
                )
                if dataset.n_cells and "region" in self._grid.cell_data:
                    owners = dataset.cell_data["parent"]
                    dataset.cell_data["region"] = self._grid.cell_data["region"][owners]
            if not dataset.n_cells:
                raise ValueError(f"The {_SECTIONS[normal]} plane does not cross the mesh.")
        elif not full_domain and self.has_object_mesh:
            dataset, lines = self._object_mesh
            mode = "objects"
        elif self._geometry is not None:
            if self._domain_mesh is None:
                self._domain_mesh = _mesh_surface(dataset.points, *_skin(dataset), self._geometry)
            dataset, lines = self._domain_mesh
        options = {"color": "#dfecf6"}
        if "region" in dataset.cell_data:
            count = self._region_count
            palette = ["#dfecf6"] + [_PALETTE[i % len(_PALETTE)] for i in range(count - 1)]
            if mode == "objects":
                palette.append("#a3b9cf")
                count += 1
            options = dict(scalars="region", cmap=palette, clim=(-0.5, count - 0.5))
        self._save_view()
        self._mode = mode  # Preserve each view's camera, including the two 3D extents.
        self._depth = depth
        self._model_visible(False)
        self._remove_mesh()
        self._add(
            "mesh",
            dataset,
            show_edges=lines is None,
            edge_color="#3d5a74",
            lighting=not section,
            **options,
        )
        if lines is not None:
            wire = self._add("mesh_edges", lines, color="#3d5a74", lighting=False)
            wire.mapper.SetResolveCoincidentTopologyToPolygonOffset()
            wire.mapper.SetRelativeCoincidentTopologyLineOffsetParameters(0, -1)
        self._restore_view()

    def _save_view(self):
        if self._mode is not None:
            self._views[self._mode] = (
                self.plotter.camera_position,
                self.plotter.camera.parallel_scale,
                self._depth,
            )

    def _restore_view(self):
        if self._mode in self._views:
            p = self.plotter
            camera, scale, depth = self._views[self._mode]
            if self._mode in _SECTIONS and depth != self._depth:
                # Track the plane even if a long mesh moves past the previous camera.
                delta = np.zeros(3)
                delta["xyz".index(self._mode)] = self._depth - depth
                eye, focus, up = camera
                camera = (eye + delta, focus + delta, up)
            p.camera_position, p.camera.parallel_scale = camera, scale
            p.reset_camera_clipping_range()
            p.render()
        else:
            self.orient(self._mode if self._mode in _SECTIONS else "iso")

    def _solid_bounds(self):
        bounds = [body.bounds for body, _, _ in self._parts.values() if body.visibility]
        if not bounds:
            return None
        limits = np.asarray(bounds).reshape(-1, 3, 2)
        extent = np.column_stack((limits[:, :, 0].min(axis=0), limits[:, :, 1].max(axis=0)))
        return tuple(extent.ravel())

    def fit_solids(self):
        """Frame the visible parts without including the surrounding vacuum."""
        bounds = self._solid_bounds()
        if bounds is None:
            return self.fit()
        self.plotter.reset_camera(bounds=bounds, render=False)
        if self._auto_domain:
            self.plotter.camera.parallel_scale *= 1.12
        self.plotter.reset_camera_clipping_range()
        self.plotter.render()

    def fit(self):
        p = self.plotter
        p.reset_camera(render=False)
        if self._mode in _SECTIONS:
            axis = "xyz".index(self._mode)
            if abs(p.camera.direction[axis]) > 0.999:
                spans = np.subtract(p.bounds[1::2], p.bounds[::2])
                width, height = np.delete(spans, axis)
                aspect = self.width() / max(self.height(), 1)
                p.camera.parallel_scale = 0.57 * max(height, width / max(aspect, 0.1))
        p.render()

    def orient(self, axis):
        p = self.plotter
        views = {"x": p.view_yz, "y": p.view_xz, "z": p.view_xy}
        if axis.lower() == "iso":
            p.view_vector((1, -1.65, 1.8), viewup=(0, 0, 1), render=False)
        else:
            views[axis.lower()](render=False)
        if (
            self._mode == "model"
            and self._auto_domain
            and not (self._drawing or self._showing_domain)
        ):
            self.fit_solids()
        else:
            self.fit()

    def closeEvent(self, event):
        self.plotter.close()
        super().closeEvent(event)
