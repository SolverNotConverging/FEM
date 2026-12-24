"""Persistent VTK surfaces and in-plane glyphs for two-dimensional modal results."""

import numpy as np
import pyvista as pv

from ._modal_phase import _samples, _scalar_frames, sample_points
from ._vector_plot import aligned_components, cell_vector_samples
from ._view_scene import (
    _curved_plane_lines, _curved_plane_surface, _hex, _region_colours, _spatial_points, cell_materials,
)


def _surface(points, cells, axes):
    return pv.PolyData.from_regular_faces(_spatial_points(points, axes), cells)


def _owners(fields):
    owners = getattr(fields, "sample_element_indices", None)
    return fields.metadata.get("sample_element_indices") if owners is None else owners


def _field_surface(fields, points, axes):
    """Return native connectivity, data association and quadrature-to-cell reduction."""
    layout = getattr(fields, "layout", None)
    if layout in ("structured", "curvilinear") and len(fields.sample_shape) == 2:
        rows, cols = fields.sample_shape
        if rows > 1 and cols > 1:
            indices = np.arange(rows * cols).reshape(rows, cols)
            quads = np.stack((indices[:-1, :-1], indices[:-1, 1:], indices[1:, 1:], indices[1:, :-1]), axis=-1)
            return _surface(points, quads.reshape(-1, 4), axes), "point", np.ravel
    if fields.mesh_points is not None:
        cells = fields.mesh_cells[:, :3]
        grid = _surface(fields.mesh_points, cells, axes)
        owners = _owners(fields)
        if owners is not None:
            raw = np.asarray(owners).ravel()
            if (raw.shape == (len(points),) and raw.dtype.kind in "iuf" and np.isfinite(raw).all()
                    and raw.min() >= 0 and raw.max() < len(cells) and np.array_equal(raw, raw.astype(np.intp))):
                owners = raw.astype(np.intp, copy=False)
                counts = np.bincount(owners, minlength=len(cells))
                if np.all(counts == 1) and np.array_equal(owners, np.arange(len(cells))):
                    return grid, "cell", np.ravel
                if np.all(counts):
                    return grid, "cell", lambda values: np.bincount(owners, weights=values.ravel()) / counts
        elif points.shape == fields.mesh_points.shape and np.array_equal(points, fields.mesh_points):
            return grid, "point", np.ravel
        elif len(points) == len(cells):
            return grid, "cell", np.ravel
        elif fields.metadata.get("sampling") == "element-quadrature" and len(points) % len(cells) == 0:
            return grid, "cell", lambda values: values.reshape(len(cells), -1).mean(axis=1)
    # A point cloud without cell ownership must not bridge holes in the domain.
    return pv.PolyData(_spatial_points(points, axes)), "point", np.ravel


def _curved_projection(mesh, owners, association, project):
    """Preserve a native cell's samples on all of its display triangles."""
    if association == "cell":
        return lambda values: project(values)[owners]

    from ._mesh_display import triangulate

    def interpolate(values):
        _, _, _, data = triangulate(mesh.coordinates, mesh.elements, mesh.metadata["geometry"],
                                    values=project(values))
        return data

    return interpolate


class PlanarModeView:
    def __init__(self, plotter, mode, mesh, axes, *, port_axes=None):
        self.plotter, self.mode, self.mesh, self.axes = plotter, mode, mesh, axes
        fields = mode.fields
        self.points = sample_points(fields)
        self.grid, association, self.project = _field_surface(fields, self.points, axes)
        self.geometry = self.grid
        self.regions = cell_materials(mesh)
        self.curved = mesh is not None and mesh.metadata.get("geometry") is not None
        if mesh is not None:
            native = (self.grid.GetNumberOfPolys() == len(mesh.elements)
                      and np.array_equal(mesh.elements[:, :3], fields.mesh_cells)
                      and np.array_equal(mesh.coordinates, fields.mesh_points)
                      and getattr(fields, "layout", None) not in ("structured", "curvilinear"))
            if self.curved:
                self.geometry, owners = _curved_plane_surface(mesh, axes)
                if self.regions is not None:
                    indices, labels = self.regions
                    self.regions = indices[owners], labels
                if native:
                    self.grid = self.geometry
                    self.project = _curved_projection(mesh, owners, association, self.project)
            elif not native:
                self.geometry = _surface(mesh.coordinates, mesh.elements[:, :3], axes)
        elif not self.grid.GetNumberOfPolys() and fields.mesh_cells is not None:
            self.geometry = _surface(fields.mesh_points, fields.mesh_cells[:, :3], axes)
        self.data = self.grid.cell_data if association == "cell" else self.grid.point_data
        self.data["Field"] = np.zeros(self.grid.n_cells if association == "cell" else self.grid.n_points)
        self.scalars = self.data["Field"]
        self.scalar = plotter.add_mesh(self.grid, scalars="Field", preference=association, name="modal_plane",
                                       lighting=False, show_scalar_bar=False, reset_camera=False, render=False)
        self.bar = plotter.add_scalar_bar(title="Field", mapper=self.scalar.mapper, vertical=True,
                                          position_x=.80 if port_axes else .85, position_y=.23, width=.10, height=.56,
                                          title_font_size=13, label_font_size=11, fmt="%.3g", render=False)
        self.tables = {}
        self.vectors = self.cloud = self.wire = self.material = self.legend = None
        self.field_key = self.update_phase = None
        bounds = self.geometry.bounds
        self.span = max(bounds[1]-bounds[0], bounds[3]-bounds[2], bounds[5]-bounds[4]) or 1.
        titles = dict(xtitle="x (m)", ytitle="y (m)", ztitle="z (m)")
        if port_axes:
            # A small rectangular port has little room for vertical tick labels.
            # The field and probe coordinates remain in SI units.
            ranges = np.asarray(bounds) * 1000
            ranges[abs(ranges) < self.span * 1e-8] = 0.
            titles.update(xtitle=f"{port_axes[0]} (mm)", ytitle=f"{port_axes[1]} (mm)",
                          ztitle=f"{port_axes[1]} (mm)", axes_ranges=ranges,
                          n_xlabels=4 if bounds[1]-bounds[0] >= self.span * .8 else 2,
                          n_ylabels=2, n_zlabels=2)
        plotter.show_bounds(bounds=bounds, **titles,
                            show_yaxis=axes == "xy", show_ylabels=axes == "xy",
                            show_zaxis=axes == "xz", show_zlabels=axes == "xz",
                            font_size=10, bold=False, ticks="outside", fmt="%.3g")

    def select_mode(self, mode, mesh):
        """Reuse the scene only when both the mesh and the field sampling agree."""
        if self.mode is mode and self.mesh is mesh:
            return True
        old, new = self.mode.fields, mode.fields
        if (self.mesh is not mesh or getattr(old, "layout", None) != getattr(new, "layout", None)
                or old.metadata.get("sampling") != new.metadata.get("sampling")
                or not np.array_equal(old.mesh_points, new.mesh_points)
                or not np.array_equal(old.mesh_cells, new.mesh_cells)
                or not np.array_equal(_owners(old), _owners(new))
                or not np.array_equal(self.points, sample_points(new))):
            return False
        self.mode, self.field_key = mode, None
        return True

    def _colours(self, mapper, title, palette, limits):
        if palette not in self.tables:
            self.tables[palette] = pv.LookupTable(cmap=palette)
        table = self.tables[palette]
        table.scalar_range = limits
        mapper.SetLookupTable(table)
        mapper.SetScalarRange(*limits)
        self.bar.SetLookupTable(table)
        self.bar.SetTitle(title)

    def _scalar_field(self, component, quantity, angle):
        signed = component not in ("E", "H") and quantity in ("real", "imag")
        unit = "V/m" if component.startswith("E") else "A/m"
        title = f"{quantity}({component}) ({unit})"
        if angle is None:
            data = self.project(self.mode.fields.quantity(component, quantity))
            self.scalars[:] = data
            peak = float(np.max(abs(data))) or 1.
            limits = (-peak if signed else 0., peak)
            if quantity == "phase" and component not in ("E", "H"):
                limits = (-np.pi, np.pi)
                title = f"phase({component}) (rad)"
            elif component in ("E", "H"):
                title = f"|{component}| ({unit})"
            update = None
        else:
            axes = "" if signed else "xyz"
            _, phasors = _samples(self.mode, component, axes)
            project = self.project
            if signed:
                # The linear cell average commutes with a global time shift.
                phasors = (project(phasors.real) + 1j * project(phasors.imag))[:, None]
                project = np.ravel
            frame, limits = _scalar_frames(phasors, quantity)

            def update(degrees):
                self.scalars[:] = project(frame(degrees))

            update(angle)
        palette = "RdBu_r" if signed else "viridis"
        if quantity == "phase" and component not in ("E", "H"):
            palette = "twilight"
        self._colours(self.scalar.mapper, title, palette, limits)
        return update

    def _vector_field(self, component, quantity, angle):
        points, values = _samples(self.mode, component, self.axes, bloch=angle is not None)
        centers, values = cell_vector_samples(self.mode.fields, points, values.T)
        step = max(1, int(np.ceil(len(centers) / 600)))
        values = values.T[::step]
        if self.cloud is None:
            from vtkmodules.vtkRenderingCore import vtkGlyph3DMapper

            self.cloud = pv.PolyData(_spatial_points(centers[::step], self.axes))
            self.cloud["vectors"] = np.zeros((len(values), 3))
            self.cloud["amplitude"] = np.zeros(len(values))
            mapper = vtkGlyph3DMapper()
            mapper.SetInputData(self.cloud)
            mapper.SetSourceData(pv.Arrow(start=(-.5, 0., 0.), tip_resolution=8, shaft_resolution=8))
            mapper.SetOrientationArray("vectors")
            mapper.SetScaleArray("vectors")
            mapper.SetScaleModeToScaleByMagnitude()
            mapper.SetScalarModeToUsePointFieldData()
            mapper.SelectColorArray("amplitude")
            self.vectors, _ = self.plotter.add_actor(mapper, name="modal_plane_vectors", pickable=False,
                                                     reset_camera=False, render=False)
        mapper = self.vectors.GetMapper()
        amplitude = np.linalg.norm(values, axis=1)
        peak = float(amplitude.max()) or 1.
        unit = "V/m" if component == "Et" else "A/m"
        self._colours(mapper, f"|{component}| ({unit})", "viridis", (0., peak))
        vectors, colours = self.cloud["vectors"], self.cloud["amplitude"]
        vertical = "xyz".index(self.axes[1])

        def update(degrees):
            field = values * np.exp(1j * np.deg2rad(degrees))
            shown = field.imag if quantity == "imag" else field.real
            vectors[:, 0], vectors[:, vertical] = shown.T
            colours[:] = np.linalg.norm(shown, axis=1)

        if angle is not None:
            mapper.SetScaleFactor(.06 * self.span / peak)
            update(angle)
            return update
        if quantity == "magnitude":
            values = aligned_components(values)
        shown = values.imag if quantity == "imag" else values.real
        vectors[:, 0], vectors[:, vertical] = shown.T
        colours[:] = amplitude
        mapper.SetScaleFactor(.06 * self.span / (float(np.linalg.norm(shown, axis=1).max()) or 1.))

    def show(self, component, quantity, angle, mesh_overlay, material):
        vector = component in ("Et", "Ht")
        field_key = (component, quantity, angle is not None)
        if field_key != self.field_key:
            draw = self._vector_field if vector else self._scalar_field
            self.update_phase = draw(component, quantity, angle)
            self.field_key = field_key
        if mesh_overlay and self.wire is None and self.geometry.GetNumberOfPolys():
            wire = _curved_plane_lines(self.mesh, self.axes) if self.curved else self.geometry
            self.wire = self.plotter.add_mesh(wire, style="wireframe", color="black", opacity=.35,
                                              name="modal_plane_mesh", lighting=False, render=False, reset_camera=False)
            # Move the wireframe just in front of the coplanar fill.
            self.wire.position = (0., 0., self.span*1e-5) if self.axes == "xy" else (0., -self.span*1e-5, 0.)
        if material and self.material is None and self.regions is not None:
            indices, labels = self.regions
            colours = _region_colours(labels)
            grid = self.geometry.copy(deep=False)
            grid.cell_data["Regions"] = np.round(255 * np.asarray(colours)[indices]).astype(np.uint8)
            self.material = self.plotter.add_mesh(grid, scalars="Regions", rgb=True, preference="cell",
                                                  lighting=False, opacity=.2, name="modal_plane_material", show_scalar_bar=False,
                                                  reset_camera=False, render=False)
            self.material.position = (0., 0., self.span*5e-6) if self.axes == "xy" else (0., -self.span*5e-6, 0.)
            self.legend = self.plotter.add_legend([[label.replace("εr", "eps_r"), _hex(colour)]
                                                   for label, colour in zip(labels, colours, strict=True)],
                                                  face="rectangle", loc="upper left")
        material_visible = material and self.material is not None
        if self.material is not None:
            self.material.visibility = material_visible
            self.legend.SetVisibility(material_visible)
        if self.wire is not None:
            self.wire.visibility = mesh_overlay
        self.scalar.visibility = not vector
        self.bar.SetVisibility(True)
        if self.vectors is not None:
            self.vectors.SetVisibility(vector)
        message = ""
        if material and self.regions is None:
            message = "This result records no material regions."
        elif mesh_overlay and not self.geometry.GetNumberOfPolys():
            message = "This result records no mesh."
        return self.update_phase, message
