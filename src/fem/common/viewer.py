"""Interactive Qt/PyVista result viewer shared by every solver family.

One window shows any result: choose the case, mode, field component and
quantity, and toggle the mesh and the material regions. Two-dimensional modal
fields use a planar VTK view for vector arrows and Cartesian component maps. Three-dimensional
fields use PyVista vector glyphs, and scattering RCS uses a radial surface.
The same controls operate on results loaded from HDF5.
"""
from __future__ import annotations

import os
from typing import Any

import numpy as np

from ._vector_plot import _MAX_ARROWS, aligned_components, cell_vector_samples, draw_mode_vectors

_CARTESIAN_COMPONENTS = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")
_QUANTITIES = ("real", "imag", "magnitude", "phase")
_TRANSVERSE_COMPONENTS = ('Et', 'Ht')


def _relative_permittivity(description: Any) -> complex:
    """Return the leading relative permittivity of a recorded material description."""
    if not isinstance(description, dict):
        return complex("nan")
    for key in ("eps_r", "epsilon"):
        if key in description:
            value = np.asarray(description[key], dtype=complex).ravel()
            return complex(value[0]) if value.size else complex("nan")
    if "permittivity" in description:
        return _relative_permittivity(description["permittivity"])
    if "tensor" in description:
        return complex(np.asarray(description["tensor"], dtype=complex).ravel()[0])
    if "material" in description:
        return _relative_permittivity(description["material"])
    return complex("nan")


def cell_materials(mesh_data: Any) -> tuple[np.ndarray, list[str]] | None:
    """Return a region index per mesh cell and one label per region.

    Uses the cell tags, region names and configured materials that every solver
    records in ``mesh_data``. Returns None when the mesh carries no tags.
    """
    if mesh_data is None:
        return None
    metadata = mesh_data.metadata
    tags = metadata.get("element_tags")
    if tags is None or len(tags) != len(mesh_data.elements):
        return None
    tags = np.asarray(tags)
    names = dict(metadata.get("physical_names") or {})
    context = metadata.get("context") or {}
    background = context.get("background_material", context.get("background"))
    materials = {"background": background, "exterior": background}
    for key in ("regions", "materials"):
        for region in context.get(key) or ():
            if isinstance(region, dict) and "name" in region:
                materials[region["name"]] = region.get("material", region.get("permittivity", region))
    unique = sorted(set(tags.tolist()))
    labels = []
    for tag in unique:
        name = names.get(tag, f"region {tag}")
        description = materials.get(name)
        if "potentials" in context and name in ("background", "exterior"):
            description = context.get("background", description)
        epsilon = _relative_permittivity(description)
        label = name if np.isnan(epsilon.real) else f"{name} (εr={epsilon.real:.4g})"
        if isinstance(description, dict) and "tensor" in description and "potentials" in context:
            tensor = np.asarray(description["tensor"], dtype=float)
            if tensor.ndim == 2 and not np.allclose(tensor, np.eye(len(tensor)) * epsilon.real):
                rows = ["[" + ", ".join(f"{value:.4g}" for value in row) + "]" for row in tensor]
                label = f"{name} (εr=[{', '.join(rows)}])"
        labels.append(label)
    index = np.searchsorted(np.asarray(unique), tags)
    return index, labels


def _is_microstrip(mesh):
    """Recognize a strip above a wider ground conductor across a dielectric layer."""
    if mesh is None or tuple(mesh.axes) != ("x", "y"):
        return False
    context = mesh.metadata.get("context", {})
    conductors = [b["shape"] for b in context.get("boundaries", ())
                  if b.get("kind") in ("impedance", "pec") and b.get("shape", {}).get("type") == "Rectangle"]
    if not conductors:
        return False
    layers = [r["shape"] for r in context.get("regions", ()) if r.get("shape", {}).get("type") == "Rectangle"]
    grounds = list(conductors)
    if context.get("outer_boundary") == "pec":
        lo, hi = mesh.coordinates.min(axis=0), mesh.coordinates.max(axis=0)
        grounds.append({"x": (lo[0], hi[0]), "y": (lo[1], lo[1])})
    for ground in grounds:
        for strip in conductors:
            if not (ground["x"][0] < strip["x"][0] < strip["x"][1] < ground["x"][1]
                    and ground["y"][1] < strip["y"][0]):
                continue
            if any(layer["x"][0] <= strip["x"][0] and layer["x"][1] >= strip["x"][1]
                   and layer["y"][0] <= ground["y"][1] and layer["y"][1] >= strip["y"][0]
                   for layer in layers):
                return True
    return False


class _Source:
    """Uniform view of a result: named cases, each optionally with modes."""

    def __init__(self, result: Any):
        self.result = result
        name = type(result).__name__
        self.cases = result if name in ("PeriodicSweepResult", "WaveguideSweepResult", "AntennaSweep", "EigenfrequencySweep") else (result,)
        self._case_index = 0
        first = self._case = self.cases[0]
        self.has_modes = hasattr(first, "mode") and hasattr(first, "__len__")
        self.family = type(first).__module__.rsplit(".", 1)[0]
        self.static = self.family == "fem.electrostatics"
        self.scattering = self.family == "fem.scattering"
        self.antenna = self.family == "fem.antenna"
        self.xz_modal = self.family in ("fem.periodic", "fem.eigenfrequency")
        self.modal = self.family == "fem.waveguide" or self.xz_modal
        self.vector_fields_only = self.xz_modal
        self.show_bands = name == "EigenfrequencySweep"
        self.show_dispersion = (self.family == "fem.waveguide" and hasattr(result, "plot_dispersion")
                                and not _is_microstrip(self.mesh_data(first)))
        self.is_3d = getattr(first, "dimension", getattr(getattr(first, "fields", None), "dimension", None)) == 3

    def case(self, index):
        # Retain the selected frequency's fields while its controls are in use.
        if index != self._case_index:
            self._case = self.cases[index]
            self._case_index = index
        return self._case

    def case_labels(self) -> list[str]:
        labels = []
        frequencies = None if self.family == "fem.eigenfrequency" else getattr(self.result, "frequencies", None)
        for index in range(len(self.cases)):
            if self.family == "fem.eigenfrequency":
                labels.append(f"k = {self.cases[index].kpoint}")
            elif frequencies is not None:
                labels.append(f"Case {index}: {float(frequencies[index]) / 1e9:.6g} GHz")
            else:
                labels.append(f"Case {index}")
        return labels if len(labels) > 1 else ["Result"]

    def components(self, case: Any) -> list[str]:
        if self.vector_fields_only:
            return ["E", "H", "Band diagram"] if self.show_bands else ["E", "H"]
        if self.antenna:
            from fem.antenna.visualization import COMPONENTS
            components = list(COMPONENTS)
            if case.magnetic_field is None:
                components.remove("Total H")
            return [*components, *(["Frequency sweep"] if hasattr(self.result, "cases") else [])]
        if self.scattering:
            from fem.scattering.visualization import field_views
            return field_views(case)
        if self.static:
            from fem.electrostatics.result_api import viewer_components
            return viewer_components(case)
        components = ["E", "H", *_CARTESIAN_COMPONENTS]
        if self.show_dispersion:
            components.append("Dispersion")
        return components

    def mesh_data(self, case: Any) -> Any:
        mesh = getattr(case, "mesh_data", None)
        return mesh[0] if isinstance(mesh, tuple) else mesh

    def selected_mode(self, case, index):
        return case.mode(index) if self.has_modes else case

    def info(self, case: Any, mode: int) -> str:
        if self.antenna:
            return (f"{case.frequency/1e9:.6g} GHz   ·   incident {case.incident_power:.4g} W   ·   "
                    f"accepted {case.accepted_power:.4g} W   ·   radiated {case.radiated_power:.4g} W")
        if self.scattering:
            return f"{case.frequency / 1e9:.6g} GHz   ·   {case.polarization}   ·   {case.solve_info['method']}"
        if self.static:
            unit = ("J/m²", "J/m", "J")[case.dimension - 1]
            return f"energy = {case.energy:.6g} {unit}"
        if self.family == "fem.eigenfrequency":
            selected = case.mode(mode)
            return f"f = {selected.frequency / 1e9:.6g} GHz   ·   Q = {selected.quality_factor:.5g}"
        if self.has_modes or hasattr(case, "neff"):
            selected = case.mode(mode) if self.has_modes else case
            neff = complex(selected.neff)
            return f"neff = {neff.real:.6g} {neff.imag:+.3g}j"
        return ""


def _application():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    return app if app is not None else QApplication([])


def _display_points(source: _Source, points: np.ndarray) -> np.ndarray:
    """Return coordinates as a (nodes, dimension) array."""
    points = np.asarray(points, dtype=float)
    if points.ndim == 1:
        points = points[:, None]
    return points


def _draw_mesh(ax: Any, source: _Source, mesh: Any) -> None:
    points = _display_points(source, mesh.coordinates)
    cells = np.asarray(mesh.elements)
    if points.shape[1] == 1:
        ax.vlines(points[:, 0], 0, 1, transform=ax.get_xaxis_transform(), color="black",
                  linewidth=0.4, alpha=0.5)
    else:
        ax.triplot(points[:, 0], points[:, 1], cells[:, :3], color="black", linewidth=0.3, alpha=0.6)


def _material_figure(source: _Source, mesh: Any, regions: tuple[np.ndarray, list[str]], case: Any = None):
    from matplotlib.colors import ListedColormap
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch

    index, labels = regions
    colours = _region_colours(labels)
    figure = Figure()
    ax = figure.subplots()
    points = _display_points(source, mesh.coordinates)
    cells = np.asarray(mesh.elements)
    if points.shape[1] == 1:
        for cell, region in zip(cells, index):
            ax.axvspan(points[cell, 0].min(), points[cell, 0].max(), color=colours[region], linewidth=0)
        ax.set_yticks([])
    else:
        ax.tripcolor(points[:, 0], points[:, 1], cells[:, :3], facecolors=index.astype(float),
                     cmap=ListedColormap(colours), vmin=-0.5, vmax=len(labels) - 0.5)
        ax.set_aspect("equal", adjustable="box")
    axes = [f"{name} (m)" for name in mesh.axes]
    ax.set_xlabel(axes[0])
    if len(axes) > 1:
        ax.set_ylabel(axes[1])
    handles = [Patch(color=colours[i], label=label) for i, label in enumerate(labels)]
    ax.legend(handles=handles, loc="upper right", fontsize="small", framealpha=0.85)
    ax.set_title("Material regions")
    return figure


class ResultViewer:
    """Window with case/mode/component/quantity selectors and mesh/material toggles."""

    def __init__(self, result: Any, *, title: str | None = None):
        from PySide6.QtCore import QTimer
        from PySide6.QtWidgets import (QPushButton, QCheckBox, QComboBox, QHBoxLayout, QLabel, QMainWindow,
                                       QSpinBox, QVBoxLayout, QWidget)

        self._app = _application()
        self._source = _Source(result)
        self._window = QMainWindow()
        self._window.setWindowTitle(title or f"FEM viewer — {type(result).__name__}")
        self._window.resize(1100, 760)
        self._canvas: Any = None
        self._plotter: Any = None
        self._plane = None
        self._view_key = None
        self._views = {}
        self._scattering_layers = None
        self._layer_message = ""
        self._update_phase = None
        self._phase_active = False

        central = QWidget()
        self._layout = QVBoxLayout(central)
        bar = QHBoxLayout()
        self._case = QComboBox()
        self._case.addItems(self._source.case_labels())
        self._mode = QSpinBox()
        self._component = QComboBox()
        self._quantity = QComboBox()
        self._mesh = QCheckBox("Mesh")
        self._material = QCheckBox("Material")
        self._mesh.setChecked(True)
        self._material.setChecked(True)
        self._info = QLabel()
        for label, widget in (("Case", self._case), ("Mode", self._mode),
                              ("Component", self._component), ("Quantity", self._quantity)):
            if self._source.static and label != "Component":
                continue
            bar.addWidget(QLabel(label))
            bar.addWidget(widget)
        bar.addWidget(self._mesh)
        bar.addWidget(self._material)
        bar.addStretch(1)
        self._layout.addLayout(bar)
        if self._source.antenna or self._source.modal or self._source.scattering:
            controls = QHBoxLayout()
            self._phase = QSpinBox()
            self._phase.setRange(0, 359)
            self._phase.setSuffix("°")
            self._phase.setWrapping(True)
            self._phase.setPrefix("Phase ")
            self._play = QPushButton("Animate phase")
            self._play.setCheckable(True)
            self._timer = QTimer(self._window)
            self._timer.setInterval(80)
            self._timer.timeout.connect(self._advance_phase)
            self._play.toggled.connect(self._toggle_animation)
            self._phase.valueChanged.connect(self._draw_phase)
            controls.addWidget(self._phase)
            controls.addWidget(self._play)
            if self._source.modal or self._source.scattering:
                tip = "Play or set the phase to display the instantaneous field. Select real or imag."
                if self._source.family == "fem.periodic":
                    tip += " Playback includes the Bloch phase across the cell."
                self._phase.setToolTip(tip)
                self._play.setToolTip(tip)
            if self._source.antenna:
                self._port = QComboBox()
                self._inspect = QPushButton("View port modes")
                self._port_windows = []
                self._inspect.clicked.connect(self._open_port)
                controls.addWidget(self._port)
                controls.addWidget(self._inspect)
            controls.addStretch()
            self._layout.addLayout(controls)
        self._body = QVBoxLayout()
        self._layout.addLayout(self._body, 1)
        footer = QHBoxLayout()
        footer.addWidget(self._info, 1)
        self._reset_view = QPushButton("Reset view")
        self._reset_view.clicked.connect(self._reset_current_view)
        footer.addWidget(self._reset_view)
        self._layout.addLayout(footer)
        self._window.setCentralWidget(central)
        self._status = self._window.statusBar()

        self._case.currentIndexChanged.connect(self._case_changed)
        self._mode.valueChanged.connect(self._render)
        self._quantity.currentIndexChanged.connect(self._render)
        self._component.currentIndexChanged.connect(self._component_changed)
        self._mesh.toggled.connect(self._render)
        self._material.toggled.connect(self._render)
        self._case_changed()

    # -- state -------------------------------------------------------------
    def _current_case(self) -> Any:
        return self._source.case(max(self._case.currentIndex(), 0))

    def _quantities(self) -> list[str]:
        if self._component.currentText() == "Band diagram":
            return ["Frequency"]
        if self._component.currentText() == "Dispersion":
            return ["neff"]
        if self._source.static:
            return ["real"]
        if self._source.antenna:
            view = self._component.currentText()
            from fem.antenna.visualization import VECTOR_FIELDS
            if view in VECTOR_FIELDS:
                return ["real", "imag"]
            return ["dB", "phase"] if view in ("S-parameters", "Frequency sweep") else ["dBi"]
        if self._source.scattering:
            if self._component.currentText() == "RCS":
                return ["m²" if self._source.is_3d else "m"]
            return ["real", "imag", "magnitude"]
        if (self._source.vector_fields_only or self._component.currentText() in (*_TRANSVERSE_COMPONENTS, "E vector", "H vector")
                or (self._source.is_3d or self._source.modal) and self._component.currentText() in ("E", "H")):
            return ['real', 'imag', 'magnitude']
        return list(_QUANTITIES)

    def _set_quantities(self) -> None:
        want = self._quantities()
        if [self._quantity.itemText(i) for i in range(self._quantity.count())] != want:
            previous = self._quantity.currentText()
            self._quantity.blockSignals(True)
            self._quantity.clear()
            self._quantity.addItems(want)
            if previous in want:
                self._quantity.setCurrentText(previous)
            self._quantity.blockSignals(False)

    def _case_changed(self) -> None:
        for widget in (self._mode, self._component):
            widget.blockSignals(True)
        try:
            previous = self._component.currentText()
            self._component.clear()
            case = self._current_case()
            self._component.addItems(self._source.components(case))
            offset = int("port_mesh" in getattr(case, "metadata", {}))
            self._mode.setRange(offset, len(case) - 1 + offset if self._source.has_modes else 0)
            if self._source.antenna:
                previous_port = self._port.currentText()
                self._port.clear()
                self._port.addItems(list(case.port_modes))
                self._port.setCurrentText(previous_port)
                self._inspect.setVisible(bool(case.port_modes))
                self._port.setVisible(bool(case.port_modes))
            default = self._component.findText("E")
            if self._source.modal:
                default = self._component.findText(previous or ("Band diagram" if self._source.show_bands else "E"))
            elif hasattr(self._source.result, "plot_dispersion"):
                default = self._component.findText(previous or "Dispersion")
            if self._source.scattering:
                default = next(i for i in range(self._component.count())
                               if self._component.itemText(i).lower().startswith("total"))
            if self._source.antenna:
                default = self._component.findText(previous or "S-parameters")
            if default >= 0:
                self._component.setCurrentIndex(default)
        finally:
            for widget in (self._mode, self._component):
                widget.blockSignals(False)
        self._component_changed()

    def _component_changed(self) -> None:
        self._set_quantities()
        component = self._component.currentText()
        self._case.setEnabled(component != "Band diagram")
        self._mode.setEnabled(self._source.has_modes and component not in ("Dispersion", "Band diagram"))
        spatial = component not in ("RCS", "Dispersion", "Band diagram")
        if self._source.antenna:
            from fem.antenna.visualization import VECTOR_FIELDS
            spatial = self._component.currentText() in VECTOR_FIELDS
            self._play.setVisible(spatial)
            self._phase.setVisible(spatial)
            if not spatial:
                self._play.setChecked(False)
        self._mesh.setEnabled(spatial)
        self._material.setEnabled(spatial)
        self._quantity.setEnabled(self._quantity.count() > 1)
        self._render()

    # -- drawing -----------------------------------------------------------
    def _toggle_animation(self, active):
        if active:
            if (self._source.modal or self._source.scattering) and not self._phase_active:
                self._draw_phase()
            self._timer.start()
        else:
            self._timer.stop()

    def _advance_phase(self):
        if not self._window.isVisible():
            self._play.setChecked(False)
            return
        self._phase.setValue((self._phase.value() + 10) % 360)

    def _draw_phase(self):
        if (self._source.modal or self._source.scattering) and not self._phase_active:
            self._phase_active = True
            if self._source.family == "fem.periodic" and self._plotter is not None:
                # Keep the existing interactor, overlays and camera when replacing the envelope.
                case = self._current_case()
                mode = self._mode.value() - self._mode.minimum()
                self._plotter.remove_actor("modal_envelope", reset_camera=False, render=False)
                self._update_phase = self._spatial_phase(case, mode, self._component.currentText(),
                                                         self._quantity.currentText())
                self._info.setText(self._source.info(case, mode) + "   ·   Physical Bloch field")
                self._plotter.render()
                return
            self._render()
        elif self._update_phase is not None:
            self._update_phase(self._phase.value())
            if self._plotter is not None:
                self._plotter.render()
                self._plotter.interactor.update()
            elif self._canvas is not None:
                self._canvas.draw_idle()

    def _open_port(self):
        self._port_windows = [w for w in self._port_windows if w._window.isVisible()]
        self._port_windows.append(self._current_case().show_port_modes(port=self._port.currentText(),
                                                                      block=False))

    def _clear_body(self) -> None:
        self._update_phase = None
        self._scattering_layers = None
        self._plane = None
        if self._plotter is not None:
            self._plotter.close()
            self._plotter = None
        if self._canvas is not None:
            from matplotlib import pyplot
            pyplot.close(self._canvas.figure)
        while self._body.count():
            item = self._body.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        self._canvas = None

    def _remember_view(self):
        if self._view_key is None:
            return
        if self._plotter is not None:
            # Plotter.camera can auto-fit before returning a camera moved by VTK's interactor.
            active = self._plotter.renderer.camera
            camera = active.NewInstance()
            camera.DeepCopy(active)
            self._views[self._view_key] = camera
        elif self._canvas is not None:
            self._views[self._view_key] = [
                (ax.get_xlim(), ax.get_ylim(), ax.get_position(original=True).frozen())
                for ax in self._canvas.figure.axes if ax.get_label() != "<colorbar>"
            ]

    def _view_from_plane(self, case):
        """Open a vector field at the location and scale of its planar plot."""
        xlim, ylim, _ = self._views[("axes", "field")][0]
        mesh = self._source.mesh_data(case)
        line = mesh is not None and len(mesh.axes) == 1
        right = np.array([np.sign(xlim[1] - xlim[0]), 0., 0.])
        up = np.array([0., 0., 1.] if self._source.xz_modal else [0., 1., 0.])
        focus = np.array([np.mean(xlim), 0., 0.])
        if not line:
            focus += np.mean(ylim) * up
            up *= np.sign(ylim[1] - ylim[0])
        rect = self._body.geometry()
        aspect = max(rect.width(), 1) / max(rect.height(), 1)
        height = max(abs(xlim[1] - xlim[0]) / aspect, 0. if line else abs(ylim[1] - ylim[0]))
        camera = self._plotter.camera
        camera.position = focus + np.cross(right, up) * max(camera.distance, height)
        camera.focal_point = focus
        camera.up = up
        camera.parallel_projection = True
        camera.parallel_scale = height / 2
        self._plotter.reset_camera_clipping_range()

    def _reset_current_view(self):
        self._views.pop(self._view_key, None)
        self._view_key = None
        self._clear_body()
        self._render()

    def _render(self) -> None:
        component = self._component.currentText()
        quantity = self._quantity.currentText()
        mode = self._mode.value() - self._mode.minimum()
        previous_key = self._view_key
        self._remember_view()
        case = self._current_case()
        selected = self._source.selected_mode(case, mode) if self._source.modal else None
        dispersion = component in ("Dispersion", "Band diagram")
        waveguide = self._source.family == "fem.waveguide"
        periodic_plane = self._source.xz_modal and selected.fields.dimension == 2
        face_on = waveguide or periodic_plane or (self._source.scattering and case.dimension == 2)
        full_vector = (self._source.vector_fields_only or component.endswith(" vector")
                       or waveguide and component in ("E", "H"))
        plane = not dispersion and selected is not None and selected.fields.dimension == 2 and not full_vector
        network = self._source.antenna and component in ("S-parameters", "Frequency sweep")
        scattering_field = self._source.scattering and component != "RCS"
        vtk = not dispersion and not network and (waveguide or plane or self._source.is_3d or full_vector or scattering_field)
        if self._source.modal or self._source.scattering:
            phase_available = quantity in ("real", "imag") and (
                waveguide or self._source.scattering or (vtk and not plane) or component in _TRANSVERSE_COMPONENTS
                or not self._material.isChecked())
            self._phase.setEnabled(phase_available)
            self._play.setEnabled(phase_available)
            if not phase_available:
                self._play.setChecked(False)
        space = "field" if vtk or self._mesh.isEnabled() else component
        if self._source.static and case.dimension == 1 and component == "potential":
            # Voltage is the vertical axis here. The E and D arrows use a spatial axis.
            space = "potential"
        key = ("vtk" if vtk else "axes", space)
        if vtk and face_on:
            key = ("vtk", "plane")
        layers = ((id(case), self._mesh.isChecked(), self._material.isChecked())
                  if scattering_field and not self._source.is_3d else None)
        reuse_layers = layers is not None and layers == self._scattering_layers and self._plotter is not None
        if vtk and self._plotter is not None:
            self._update_phase = None
            self._plotter.suppress_rendering = True
            reuse_plane = plane and self._plane is not None and self._plane.select_mode(selected, self._source.mesh_data(case))
            if reuse_layers:
                self._plotter.remove_actor("scattering_vectors", render=False)
            elif not reuse_plane:
                self._plane = None
                self._plotter.renderer.clear_actors()
                self._plotter.scalar_bars.clear()
        else:
            self._clear_body()
        self._view_key = None
        message = ""
        try:
            if dispersion:
                widget = self._matplotlib(self._source.result.plot_dispersion())
            elif network:
                result = case if component == "S-parameters" else self._source.result
                widget = self._matplotlib(result.plot(quantity=quantity))
            elif vtk:
                widget, message = self._pyvista(case, mode, component, quantity, plane=plane, reuse_layers=reuse_layers)
                self._scattering_layers = layers
            else:
                widget, message = self._field_2d(case, mode, component, quantity)
            saved = self._views.get(key)
            if self._plotter is not None:
                if face_on and previous_key != key:
                    if waveguide and selected.fields.dimension == 1:
                        self._plotter.enable_custom_trackball_style(left="pan", control_left="pan", shift_right="dolly")
                        self._plotter.clear_events_for_key("v")
                    else:
                        self._plotter.enable_trackball_style()
                if saved is None and face_on:
                    self._plotter.enable_parallel_projection()
                    orient = self._plotter.view_zx if periodic_plane else self._plotter.view_xy
                    orient(render=False, bounds=self._plane.geometry.bounds if plane else None)
                elif saved is None:
                    self._plotter.view_isometric()
                    if previous_key == ("axes", "field") and not self._source.is_3d:
                        self._view_from_plane(case)
                else:
                    camera = self._plotter.renderer.camera
                    camera.DeepCopy(saved)
                    camera.parallel_projection = bool(saved.GetParallelProjection())
                # view_isometric() leaves this false even after explicitly framing the scene.
                self._plotter.renderer.camera.is_set = True
                self._plotter.suppress_rendering = False
                self._plotter.render()
            elif saved is not None:
                axes = [ax for ax in self._canvas.figure.axes if ax.get_label() != "<colorbar>"]
                for ax, (xlim, ylim, position) in zip(axes, saved):
                    if space == "field":
                        # Adding/removing a colour bar can move the data on screen
                        # even when the numerical axis limits are unchanged.
                        ax.set_position(position)
                    ax.set(xlim=xlim, ylim=ylim)
                self._canvas.draw_idle()
            if (self._source.static and case.dimension == 1 and previous_key != key
                    and previous_key in self._views and previous_key[0] == "axes"):
                # E/D and voltage have different vertical units, but share the same x domain.
                self._canvas.figure.axes[0].set_xlim(self._views[previous_key][0][0])
                self._canvas.draw_idle()
            self._view_key = key
            info = (f"{len(self._source.cases)} frequency samples" if dispersion
                    else self._source.info(case, mode))
            if component == "Band diagram":
                info = f"{len(self._source.cases)} wavevector samples"
            if self._source.family == "fem.periodic" and self._update_phase is not None:
                info += "   ·   Physical Bloch field"
            self._info.setText(info)
            if message:
                self._status.showMessage(message)
            else:
                self._status.clearMessage()
        except Exception as exc:  # keep the window usable when a combination is invalid
            from PySide6.QtWidgets import QLabel
            self._clear_body()
            widget = QLabel(f"Cannot display this selection: {exc}")
            self._status.showMessage(str(exc))
        if self._body.indexOf(widget) < 0:
            self._body.addWidget(widget)

    def _field_figure(self, case: Any, mode: int, component: str, quantity: str):
        family = self._source.family
        if family == "fem.waveguide":
            from fem.waveguide.visualization import visualize

            figure, _ = visualize(case, mode=mode, component=component, quantity=quantity,
                                  material=False, show=False)
            return figure
        if family == "fem.periodic":
            from matplotlib.figure import Figure

            from fem.periodic.visualization import visualize

            figure = Figure()
            visualize(self._source.selected_mode(case, mode), component=component, quantity=quantity,
                      ax=figure.subplots(), show=False)
            return figure
        return case.plot(component=component, quantity=quantity)

    def _field_2d(self, case: Any, mode: int, component: str, quantity: str):
        mesh = self._source.mesh_data(case)
        if self._source.scattering:
            return self._matplotlib(case.plot(component=component, quantity=quantity)), ""
        if self._source.static or component in _TRANSVERSE_COMPONENTS:
            from matplotlib.figure import Figure
            figure = Figure()
            if self._source.static:
                from fem.electrostatics.result_api import draw_planar_view
                message = draw_planar_view(figure.subplots(), case, component,
                                           mesh_overlay=self._mesh.isChecked(), material=self._material.isChecked())
            else:
                selected = self._source.selected_mode(case, mode)
                axes = "xz" if self._source.xz_modal else "xy"
                draw_mode_vectors(figure.subplots(), selected, component, quantity, axes=axes)
                message = _planar_overlays(figure.axes[0], mesh, self._mesh.isChecked(), self._material.isChecked())
            return self._matplotlib(figure), message
        message = ""
        figure = None
        if self._material.isChecked():
            regions = cell_materials(mesh)
            if regions is None:
                message = "This result records no material regions."
            else:
                figure = _material_figure(self._source, mesh, regions, case)
        if figure is None:
            figure = self._field_figure(case, mode, component, quantity)
        if self._mesh.isChecked():
            if mesh is None:
                message = "This result records no mesh."
            else:
                _draw_mesh(figure.axes[0], self._source, mesh)
        return self._matplotlib(figure), message

    def _matplotlib(self, figure: Any):
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
        from PySide6.QtWidgets import QVBoxLayout, QWidget

        canvas = FigureCanvasQTAgg(figure)
        holder = QWidget()
        layout = QVBoxLayout(holder)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(NavigationToolbar2QT(canvas, holder))
        layout.addWidget(canvas)
        self._canvas = canvas
        return holder

    def _pyvista(self, case: Any, mode: Any, component: str, quantity: str, *, plane=False, reuse_layers=False):
        from pyvistaqt import QtInteractor

        if self._plotter is None:
            self._plotter = QtInteractor(self._window, auto_update=False) if plane else QtInteractor(self._window)
            self._plotter.suppress_rendering = True
        plotter = self._plotter
        overlays = dict(mesh_overlay=self._mesh.isChecked(), material=self._material.isChecked())
        if plane:
            from ._modal_plane import PlanarModeView
            if self._plane is None:
                axes = "xz" if self._source.xz_modal else "xy"
                self._plane = PlanarModeView(plotter, self._source.selected_mode(case, mode), self._source.mesh_data(case), axes)
            angle = self._phase.value() if self._phase_active and self._phase.isEnabled() else None
            self._update_phase, message = self._plane.show(component, quantity, angle, **overlays)
        elif (self._source.family == "fem.waveguide" and component in _CARTESIAN_COMPONENTS
              and self._source.selected_mode(case, mode).fields.dimension == 1):
            fields = self._source.selected_mode(case, mode).fields
            angle = self._phase.value() if self._phase_active and self._phase.isEnabled() else None
            self._update_phase, message = _line_scalar_profile(
                plotter, fields, self._source.mesh_data(case), component, quantity, angle, **overlays)
        elif self._source.static:
            from fem.electrostatics.result_api import draw_3d
            message = draw_3d(plotter, case, component, quantity, **overlays)
        elif self._source.antenna:
            from fem.antenna.visualization import draw_3d
            message, self._update_phase = draw_3d(plotter, case, component, quantity,
                                                  phase_deg=self._phase.value(), **overlays)
        elif self._source.scattering and component != "RCS":
            from fem.scattering.visualization import draw_field_3d
            angle = self._phase.value() if self._phase_active and self._phase.isEnabled() else None
            message, self._update_phase = draw_field_3d(plotter, case, component, quantity,
                                                        phase_deg=angle, reuse_layers=reuse_layers, **overlays)
            if reuse_layers:
                message = self._layer_message
            else:
                self._layer_message = message
        elif self._source.scattering:
            from fem.scattering.visualization import draw_3d
            message = draw_3d(plotter, case, component, quantity, **overlays)
        elif self._source.modal and self._phase_active and self._phase.isEnabled():
            mesh = self._source.mesh_data(case)
            selected = self._source.selected_mode(case, mode)
            axes = ("xz" if self._source.xz_modal and selected.fields.dimension == 2
                    else "xyz"[:selected.fields.dimension])
            self._update_phase = self._spatial_phase(case, mode, component, quantity)
            message = add_3d_overlays(plotter, mesh, boundary_facets=case.metadata.get("boundary_facets"),
                                      sample_axes=axes, **overlays)
        else:
            message = populate_3d(plotter, self._source.selected_mode(case, mode), self._source.mesh_data(case),
                                  component.removesuffix(" vector"),
                                  quantity, boundary_facets=case.metadata.get("boundary_facets"),
                                  actor_name="modal_envelope" if self._source.family == "fem.periodic" else None,
                                  **overlays)
        if self._source.family == "fem.waveguide" and self._source.mesh_data(case) is None:
            fields = self._source.selected_mode(case, mode).fields
            if fields.dimension == 1 and component in ("E", "H"):
                message = _line_field_background(plotter, fields.x, None, **overlays)
        return plotter.interactor, message

    def _spatial_phase(self, case, mode, component, quantity):
        from ._modal_phase import spatial_phase
        selected = self._source.selected_mode(case, mode)
        axes = ("xz" if self._source.xz_modal and selected.fields.dimension == 2
                else "xyz"[:selected.fields.dimension])
        return spatial_phase(self._plotter, selected, component.removesuffix(" vector"),
                             quantity, self._phase.value(), axes)

    # -- public ------------------------------------------------------------
    def show(self, *, block: bool = True) -> ResultViewer:
        self._window.show()
        if block:
            self._app.exec()
        return self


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
        if regions is not None and outline_regions:
            from matplotlib.collections import LineCollection
            # Leave the scalar colour map visible inside each material boundary.
            for region, colour in enumerate(colours):
                triangles = cells[regions[0] == region, :3]
                edges = triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
                edges, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
                ax.add_collection(LineCollection(points[edges[counts == 1]], colors=[colour], linewidths=1.6,
                                                 zorder=3))
        elif regions is not None:
            from matplotlib.colors import ListedColormap
            ax.tripcolor(points[:, 0], points[:, 1], cells[:, :3],
                         facecolors=regions[0].astype(float), cmap=ListedColormap(colours),
                         vmin=-.5, vmax=len(colours)-.5, alpha=.25, zorder=0)
        if mesh_overlay:
            ax.triplot(points[:, 0], points[:, 1], cells[:, :3], color='black', linewidth=.3, alpha=.4)
    if regions is not None:
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(color=colour, label=label, alpha=.5)
                           for colour, label in zip(colours, regions[1])], fontsize='small')
    return message


def plot_mode_vector(result, mode, component, quantity):
    """Create a rotatable full-vector view, including the longitudinal component."""
    import pyvista as pv
    if quantity not in ("real", "imag", "magnitude"):
        raise ValueError("Vector arrows support real, imag, or magnitude.")
    plotter = pv.Plotter()
    try:
        populate_3d(plotter, result.mode(mode), result.mesh_data, component[0], quantity)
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
        label = f"{quantity}({component})"
        cloud[label] = np.asarray(fields.quantity(component, quantity))
        plotter.add_mesh(cloud, scalars=label, cmap="RdBu_r" if quantity in ("real", "imag") else "viridis",
                         render_points_as_spheres=True, point_size=6)
    return add_3d_overlays(plotter, mesh, mesh_overlay=mesh_overlay, material=material,
                           boundary_facets=boundary_facets, sample_axes=sample_axes)


def add_3d_overlays(plotter, mesh, *, mesh_overlay, material, boundary_facets=None, sample_axes=None):
    import pyvista as pv

    message = ""
    if mesh is not None and tuple(sample_axes or ()) == ("x",) and len(mesh.axes) == 1:
        return _line_field_background(plotter, mesh.coordinates[:, 0], mesh, mesh_overlay, material)
    if mesh is not None and (mesh_overlay or material):
        if len(mesh.axes) < 3:
            return _planar_vector_overlays(plotter, mesh, mesh_overlay, material, axes=sample_axes)
        grid = _tetra_grid(mesh)
        if material:
            legend = []
            regions = cell_materials(mesh)
            if regions is None:
                message = "This result records no material regions."
            else:
                index, labels = regions
                colours = _region_colours(labels)
                labels = [label.replace("εr", "eps_r") for label in labels]  # VTK fonts lack Greek
                for region, (label, colour) in enumerate(zip(labels, colours)):
                    if label.split(" (")[0] in ("background", "exterior"):
                        legend.append([label, "#8c8c8c"])
                        continue  # leave the background open so the field stays visible
                    legend.append([label, _hex(colour)])
                    cells = grid.extract_cells(np.flatnonzero(index == region))
                    plotter.add_mesh(cells, color=_hex(colour), opacity=0.35, show_edges=False)
                plotter.add_mesh(grid.extract_surface(), style="wireframe", color="grey", opacity=0.3)
            boundaries = (mesh.metadata.get("boundary_facets", {})
                          if boundary_facets is None else boundary_facets)
            for kind, colour in (("pec", "#666666"), ("pmc", "#9467bd"), ("sibc", "#b87333")):
                groups = [np.asarray(boundaries[name], dtype=np.int64).reshape(-1, 3)
                          for name in (kind, f"outer_{kind}")
                          if name in boundaries and np.asarray(boundaries[name]).size]
                if not groups:
                    continue
                triangles = np.concatenate(groups)
                faces = np.column_stack((np.full(len(triangles), 3), triangles))
                surface = pv.PolyData(np.asarray(mesh.coordinates, dtype=float), faces.ravel())
                plotter.add_mesh(surface, name=f"boundary_{kind}", color=colour,
                                 opacity=0.45, show_edges=False)
                legend.append([kind.upper(), colour])
            for name, triangles in boundaries.items():
                if name.startswith("port:"):
                    faces = np.column_stack((np.full(len(triangles), 3), triangles))
                    surface = pv.PolyData(mesh.coordinates, faces.ravel())
                    plotter.add_mesh(surface, name=name, color="teal", opacity=.7)
                    legend.append([name.removeprefix("port:"), "teal"])
            if legend:
                plotter.add_legend(legend, bcolor="white", face="rectangle", loc="upper left",
                                   size=(0.45, 0.05 * len(legend) + 0.02))
        if mesh_overlay:
            plotter.add_mesh(grid, style="wireframe", color="black", opacity=0.15)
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
        plotter.add_legend([[label.replace("εr", "eps_r"), _hex(colour)] for label, colour in zip(labels, colours)],
                           face="rectangle", loc="upper left")
    return "This result records no mesh." if mesh is None and (mesh_overlay or material) else ""


def _planar_vector_overlays(plotter, mesh, mesh_overlay, material, *, axes=None):
    import pyvista as pv
    points = _spatial_points(mesh.coordinates, axes or mesh.axes)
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
            for i, (label, colour) in enumerate(zip(labels, _region_colours(labels))):
                plotter.add_mesh(grid.extract_cells(np.flatnonzero(indices == i)), color=_hex(colour),
                                 opacity=.25, label=label)
            plotter.add_legend()
    if mesh_overlay:
        plotter.add_mesh(grid, style="wireframe", color="black", opacity=.25)
    plotter.add_axes()
    return message


def _tetra_grid(mesh: Any):
    import pyvista as pv

    cells = np.asarray(mesh.elements)[:, :4]
    connectivity = np.hstack([np.full((len(cells), 1), 4), cells]).ravel()
    return pv.UnstructuredGrid(connectivity, np.full(len(cells), pv.CellType.TETRA),
                               np.asarray(mesh.coordinates, dtype=float))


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
        actor = plotter.add_mesh(arrows, scalars=label, cmap="viridis", name=actor_name)
        actor.mapper.update()
    return arrows


def show(result: Any, *, block: bool = True) -> ResultViewer:
    """Open the interactive viewer for a result object or HDF5 archive path."""
    if isinstance(result, (str, os.PathLike)):
        from .persistence import load

        result = load(result)
    if os.environ.get("QT_QPA_PLATFORM") == "offscreen":
        block = False
    return ResultViewer(result).show(block=block)


__all__ = ["ResultViewer", "add_arrows", "cell_materials", "populate_3d", "show"]
