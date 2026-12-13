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

from ._view_model import _Source, _CARTESIAN_COMPONENTS, _SWEEP_PLOTS, cell_materials
from ._view_scene import (
    _line_field_background, _line_scalar_profile, _planar_overlays as _planar_overlays,
    _tetra_grid as _tetra_grid, add_3d_overlays, add_arrows, plot_mode_vector, populate_3d,
)


def _application():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    return app if app is not None else QApplication([])


class ResultViewer:
    """Window with case/mode/component/quantity selectors and mesh/material toggles."""

    def __init__(self, result: Any, *, title: str | None = None):
        from importlib.util import find_spec
        if any(find_spec(name) is None for name in ("PySide6", "pyvistaqt", "pyvista")):
            raise ImportError(
                'The interactive viewer requires the viewer extra. '
                'Install it with pip install "electromagnetics-fem[viewer]".'
            )
        from PySide6.QtCore import QTimer
        from PySide6.QtWidgets import (QPushButton, QCheckBox, QComboBox, QDoubleSpinBox, QHBoxLayout, QLabel, QMainWindow,
                                       QSpinBox, QVBoxLayout, QWidget)

        self._app = _application()
        self._source = _Source(result)
        from ._view_patterns import AngularCache
        self._angles = AngularCache()
        self._angular_data = None
        self._polar_cut = None
        self._antenna_actions = {}

        class Window(QMainWindow):
            def closeEvent(window, event):
                self._pattern_poll.stop()
                self._angles.close()
                if hasattr(self, "_timer"):
                    self._timer.stop()
                super().closeEvent(event)

        self._window = Window()
        self._pattern_poll = QTimer(self._window)
        self._pattern_poll.setInterval(30)
        self._pattern_poll.timeout.connect(self._check_pattern)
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
        self._microstrip = bool(getattr(result, "metadata", {}).get("port_microstrip"))
        self._mesh.setChecked(not self._microstrip)
        self._material.setChecked(True)
        self._info = QLabel()
        self._info.setWordWrap(True)
        self._info.setMinimumHeight(44)
        for label, widget in (("Case", self._case), ("Mode", self._mode),
                              ("Component", self._component), ("Quantity", self._quantity)):
            if self._source.static and label != "Component":
                continue
            if (label == "Mode" and not self._source.has_modes
                    or label == "Case" and not self._source.sweep):
                continue
            bar.addWidget(QLabel(label))
            bar.addWidget(widget)
        bar.addWidget(self._mesh)
        bar.addWidget(self._material)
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
                if self._source.periodic:
                    tip += " Playback includes the Bloch phase across the cell."
                    self._physical = QCheckBox("Physical Bloch field")
                    self._physical.setToolTip("Include the propagation factor and global phase. Clear to inspect the envelope.")
                    self._physical.toggled.connect(self._select_bloch)
                    controls.addWidget(self._physical)
                self._phase.setToolTip(tip)
                self._play.setToolTip(tip)
            if self._source.antenna or self._source.scattering:
                self._structure = QCheckBox("Show structure")
                self._structure.setChecked(True)
                self._structure.setToolTip(
                    "Centre and scale the model inside the pattern without changing the data."
                )
                self._structure.toggled.connect(self._render)
            if self._source.scattering:
                from fem.scattering.visualization import INCIDENT_COLOR

                self._incident = QCheckBox()
                self._incident.setChecked(True)
                self._incident.setToolTip("Show the direction of plane-wave propagation towards the target.")
                self._incident.setStyleSheet(f"QCheckBox:checked {{ color: {INCIDENT_COLOR} }}")
                self._incident.toggled.connect(self._render)
                bar.addWidget(self._structure)
                bar.addWidget(self._incident)
            if self._source.antenna:
                from fem.antenna._polar import PLANES

                self._pattern_view = QComboBox()
                self._pattern_view.addItems(("3D far field", "1D polar cut"))
                self._pattern_view.setAccessibleName("Far-field view")
                self._cut_label = QLabel("Cut plane")
                self._cut_plane = QComboBox()
                self._cut_plane.addItems(PLANES)
                self._cut_plane.setAccessibleName("Cut plane")
                self._cut_plane.setToolTip("Choose XY, XZ, YZ or a vertical plane at a custom azimuth.")
                self._azimuth = QDoubleSpinBox()
                self._azimuth.setRange(-360, 360)
                self._azimuth.setDecimals(1)
                self._azimuth.setSingleStep(5)
                self._azimuth.setKeyboardTracking(False)
                self._azimuth.setPrefix("Azimuth ")
                self._azimuth.setSuffix("°")
                self._azimuth.setToolTip("Measure the azimuth from +X toward +Y about the Z axis.")
                for control in (self._pattern_view, self._structure, self._cut_label,
                                self._cut_plane, self._azimuth):
                    controls.addWidget(control)
                self._pattern_view.currentIndexChanged.connect(self._component_changed)
                self._cut_plane.currentIndexChanged.connect(self._component_changed)
                self._azimuth.valueChanged.connect(self._component_changed)
                self._port = QComboBox()
                self._inspect = QPushButton("View port modes")
                self._port_windows = []
                self._inspect.clicked.connect(self._open_port)
                controls.addWidget(self._port)
                controls.addWidget(self._inspect)
            controls.addStretch()
            self._layout.addLayout(controls)
        bar.addStretch(1)
        self._body = QVBoxLayout()
        self._layout.addLayout(self._body, 1)
        footer = QHBoxLayout()
        footer.addWidget(self._info, 1)
        self._colour_limits = {}
        self._colour_lock = QCheckBox("Lock colour scale")
        self._colour_lock.setToolTip("Keep the current colour limits across modes and cases, separately for each quantity.")
        self._colour_lock.toggled.connect(self._lock_colours)
        self._probe = QPushButton("Probe / line cut")
        self._probe.clicked.connect(self._open_probe)
        footer.addWidget(self._colour_lock)
        footer.addWidget(self._probe)
        self._reset_view = QPushButton("Reset view")
        self._reset_view.clicked.connect(self._reset_current_view)
        self._details = QPushButton("Solve details")
        self._details.clicked.connect(self._show_details)
        footer.addWidget(self._details)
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

    def _set_quantities(self) -> None:
        values = self._source.view(self._component.currentText()).quantities
        if self._polar_cut is not None:
            from fem.antenna._polar import QUANTITIES
            values = QUANTITIES
        previous = self._quantity.currentText() or ("magnitude" if self._microstrip else "")
        self._quantity.blockSignals(True)
        try:
            self._quantity.clear()
            self._quantity.addItems(values)
            if previous in values:
                self._quantity.setCurrentText(previous)
        finally:
            self._quantity.blockSignals(False)

    def _show_details(self):
        from PySide6.QtWidgets import QDialog, QPlainTextEdit, QVBoxLayout
        mode = self._mode.value() - self._mode.minimum()
        dialog = QDialog(self._window)
        dialog.setWindowTitle("Solve details")
        dialog.resize(650, 430)
        text = QPlainTextEdit(self._source.details(self._current_case(), mode))
        text.setReadOnly(True)
        QVBoxLayout(dialog).addWidget(text)
        dialog.exec()
        dialog.deleteLater()

    def _open_probe(self):
        from ._view_probe import field_samples, inspect_samples
        if hasattr(self, "_play"):
            self._play.setChecked(False)
        samples = field_samples(
            self._source, self._current_case(), self._mode.value() - self._mode.minimum(),
            self._component.currentText(), self._quantity.currentText(),
            self._phase.value() if self._update_phase is not None else None,
        )
        inspect_samples(self._window, samples)

    def _lock_colours(self, enabled):
        if not enabled:
            self._colour_limits.clear()
            if self._plane is not None:
                self._plane.field_key = None  # restore the current field's own range
        self._render()

    def _apply_colour_limits(self, component, quantity):
        key = (component, quantity, self._update_phase is not None)
        locked = self._colour_lock.isChecked()
        self._colour_lock.setEnabled(False)
        if self._canvas is not None:
            # Antenna S-matrix heat maps use Matplotlib rather than a VTK mapper.
            for image in self._canvas.figure.axes[0].images:
                self._colour_lock.setEnabled(True)
                if locked:
                    image.set_clim(*self._colour_limits.setdefault(key, image.get_clim()))
            return
        for name in ("modal_plane", "modal_component", "modal_vectors", "modal_envelope",
                     "field_vectors", "antenna_vectors", "scattering_vectors", "pattern"):
            actor = self._plotter.actors.get(name)
            if actor is None:
                continue
            mapper = actor.GetMapper()
            self._colour_lock.setEnabled(True)
            if locked:
                limits = self._colour_limits.setdefault(key, mapper.GetScalarRange())
                mapper.SetScalarRange(*limits)
                mapper.GetLookupTable().SetRange(*limits)
            return

    def _select_bloch(self, enabled):
        self._phase_active = enabled
        if not enabled:
            self._play.setChecked(False)
            self._phase.blockSignals(True)
            self._phase.setValue(0)
            self._phase.blockSignals(False)
        self._render()

    def _case_changed(self) -> None:
        prior = self._source._case
        rank = self._mode.value() - self._mode.minimum()
        try:
            case = self._current_case()
        except Exception as error:
            # A replaced lazy archive must never display stale fields under a new case label.
            self._case.blockSignals(True)
            self._case.setCurrentIndex(self._source._case_index)
            self._case.blockSignals(False)
            self._status.showMessage(str(error))
            return
        for widget in (self._mode, self._component):
            widget.blockSignals(True)
        try:
            previous = self._component.currentText()
            self._component.clear()
            self._component.addItems(self._source.components(case))
            offset = int("port_mesh" in getattr(case, "metadata", {}))
            self._mode.setRange(offset, len(case) - 1 + offset if self._source.has_modes else 0)
            if prior is not case:
                self._mode.setValue(offset + self._source.follow_mode(prior, case, rank))
            if self._source.antenna:
                previous_port = self._port.currentText()
                self._port.clear()
                self._port.addItems(list(case.port_modes))
                self._port.setCurrentText(previous_port)
            default = self._component.findText("E")
            if self._source.modal:
                default = self._component.findText(previous or ("Band diagram" if self._source.show_bands else "E"))
            if self._source.scattering:
                default = next(i for i in range(self._component.count())
                               if self._component.itemText(i).lower().startswith("total"))
            if self._source.antenna:
                initial = "Frequency sweep" if self._source.sweep else "S-parameters"
                default = self._component.findText(previous or initial)
            if default >= 0:
                self._component.setCurrentIndex(default)
        finally:
            for widget in (self._mode, self._component):
                widget.blockSignals(False)
        self._component_changed()

    def _add_antenna_toolbar(self):
        """Expose the workbench's result shortcuts in standalone antenna windows."""
        from PySide6.QtCore import QSize, Qt
        from fem.gui.appearance import STYLE, icon

        self._window.setStyleSheet(STYLE)
        self._window.setWindowIcon(icon("farfield"))
        toolbar = self._window.addToolBar("Antenna results")
        toolbar.setMovable(False)
        toolbar.setIconSize(QSize(22, 22))
        toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)

        def button(key, symbol, title, callback):
            action = toolbar.addAction(icon(symbol), title)
            action.setObjectName(key)
            action.setCheckable(True)
            action.triggered.connect(callback)
            # Clicking the active network plot leaves the component unchanged.
            action.triggered.connect(self._sync_antenna_actions)
            self._antenna_actions[key] = action

        if self._source.sweep:
            button("sweep", "sweep", "Frequency sweep",
                   lambda: self._component.setCurrentText("Frequency sweep"))
        button("network", "result", "S-parameters",
               lambda: self._component.setCurrentText("S-parameters"))
        toolbar.addSeparator()
        button("farfield", "farfield", "3D far field", lambda: self._show_pattern(polar=False))
        button("polar", "polar", "1D polar cut", lambda: self._show_pattern(polar=True))
        # The toolbar replaces the compact selector used in an embedded tab.
        self._pattern_view.hide()
        self._sync_antenna_actions()

    def _sync_antenna_actions(self):
        component = self._component.currentText()
        active = {"Frequency sweep": "sweep", "S-parameters": "network"}.get(component)
        if self._source.view(component).pattern:
            active = "polar" if self._polar_cut is not None else "farfield"
        for key, action in self._antenna_actions.items():
            action.setEnabled(key not in ("polar", "farfield") or self._component.findText("Directivity") >= 0)
            action.setChecked(active == key)

    def _show_pattern(self, *, polar):
        """Select a radiation view without starting an intermediate job."""
        from PySide6.QtCore import QSignalBlocker
        with QSignalBlocker(self._component), QSignalBlocker(self._pattern_view):
            if not self._source.view(self._component.currentText()).pattern:
                self._component.setCurrentText("Directivity")
            self._pattern_view.setCurrentIndex(int(polar))
        self._component_changed()

    def _component_changed(self) -> None:
        component = self._component.currentText()
        self._case.setEnabled(component not in _SWEEP_PLOTS)
        self._mode.setEnabled(self._source.has_modes and component not in _SWEEP_PLOTS)
        self._details.setEnabled(component not in _SWEEP_PLOTS)
        view = self._source.view(component)
        spatial = view.spatial
        if self._source.antenna:
            show_ports = not view.pattern and self._port.count() > 0
            self._port.setVisible(show_ports)
            self._inspect.setVisible(show_ports)
            self._pattern_view.setVisible(view.pattern and not self._antenna_actions)
            polar = view.pattern and self._pattern_view.currentIndex() == 1
            plane = self._cut_plane.currentText()
            self._cut_label.setVisible(polar)
            self._cut_plane.setVisible(polar)
            self._azimuth.setVisible(polar and plane == "Custom")
            angle = self._azimuth.value() % 360 if plane == "Custom" else 0.0
            self._polar_cut = (plane, angle) if polar else None
            self._sync_antenna_actions()
        if self._source.antenna or self._source.scattering:
            self._play.setVisible(spatial)
            self._phase.setVisible(spatial)
            self._mesh.setVisible(spatial)
            self._material.setVisible(spatial)
            self._structure.setVisible(view.angular and self._polar_cut is None)
        if self._source.scattering:
            from fem.scattering.visualization import incident_label

            self._incident.setVisible(view.angular)
            self._incident.setText(incident_label(self._current_case().direction))
        self._set_quantities()
        if hasattr(self, "_play") and not spatial:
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
            if self._source.periodic:
                self._physical.blockSignals(True)
                self._physical.setChecked(True)
                self._physical.blockSignals(False)
            if self._source.periodic and self._plotter is not None and self._component.currentText() in ("E", "H"):
                # Keep the existing interactor, overlays and camera when replacing the envelope.
                case = self._current_case()
                mode = self._mode.value() - self._mode.minimum()
                self._plotter.remove_actor("modal_envelope", reset_camera=False, render=False)
                self._update_phase = self._spatial_phase(case, mode, self._component.currentText(),
                                                         self._quantity.currentText())
                self._info.setText(self._source.info(case, mode)
                                   + "   ·   Physical Bloch field   ·   Colour = instantaneous norm")
                self._apply_colour_limits(self._component.currentText(), self._quantity.currentText())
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
                # A pending plot can outlive this layout pass in a nested Qt
                # event loop. Keep it from covering the new plot's controls.
                item.widget().hide()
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

    def _reset_current_view(self):
        self._views.pop(self._view_key, None)
        self._view_key = None
        self._clear_body()
        self._render()

    def _check_pattern(self):
        if self._angles.ready:
            self._pattern_poll.stop()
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
        waveguide = self._source.family == "waveguide"
        view = self._source.view(component)
        # A polar cut needs its own radial scale for each plane and case.
        key = view.key(quantity) if self._polar_cut is None else None
        space = view.space
        face_on = space == "plane"
        periodic_plane = self._source.xz_modal and face_on
        # Show the decay across a wide microstrip window with a scalar map.
        # Real and imaginary components retain their vector arrows.
        plane = view.plane or (self._microstrip and component in ("E", "H") and quantity == "magnitude")
        network = space in ("network", "frequency")
        scattering_field = self._source.scattering and view.spatial
        vtk = not view.chart and self._polar_cut is None
        if hasattr(self, "_phase"):
            phase_available = view.spatial and quantity in ("real", "imag")
            self._phase.setEnabled(phase_available)
            self._play.setEnabled(phase_available)
            if self._source.periodic:
                self._physical.setEnabled(phase_available)
            if not phase_available:
                self._play.setChecked(False)
        layers = ((id(case), self._mesh.isChecked(), self._material.isChecked())
                  if scattering_field and not self._source.is_3d else None)
        reuse_layers = layers is not None and layers == self._scattering_layers and self._plotter is not None
        angular = view.angular
        self._angular_data = None
        if not angular:
            self._pattern_poll.stop()
            self._angles.cancel()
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
        self._probe.setEnabled(False)
        self._colour_lock.setEnabled(False)
        try:
            if angular:
                self._angular_data = self._angles.request(case, self._polar_cut)
                if self._angular_data is None:
                    from PySide6.QtWidgets import QLabel
                    self._clear_body()
                    self._info.setText(self._source.info(case, mode))
                    self._status.clearMessage()
                    self._body.addWidget(QLabel(f"Computing {component}…"))
                    self._pattern_poll.start()
                    return
                self._pattern_poll.stop()
            if self._polar_cut is not None:
                from fem.antenna._polar import plot_pattern
                widget = self._matplotlib(plot_pattern(
                    self._angular_data, component, quantity, *self._polar_cut, case.frequency
                ))
            elif dispersion:
                widget = self._matplotlib(self._source.result.plot_dispersion())
            elif network:
                result = case if component == "S-parameters" else self._source.result
                widget = self._matplotlib(result.plot(quantity=quantity))
            elif vtk:
                widget, message = self._pyvista(case, mode, component, quantity, plane=plane, reuse_layers=reuse_layers)
                self._scattering_layers = layers
            else:
                widget, message = self._field_2d(case, component, quantity)
            self._apply_colour_limits(component, quantity)
            self._probe.setEnabled(view.spatial)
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
                    if self._microstrip and plane:
                        left, right, bottom, top = self._plane.geometry.bounds[:4]
                        if right - left >= 2 * (top - bottom):
                            self._plotter.camera.zoom(1.16)
                elif saved is None and space == "rcs":
                    from fem.scattering.visualization import orient_rcs

                    orient_rcs(self._plotter, case.direction)
                elif saved is None:
                    self._plotter.view_isometric()
                else:
                    camera = self._plotter.renderer.camera
                    camera.DeepCopy(saved)
                    camera.parallel_projection = bool(saved.GetParallelProjection())
                    if angular:
                        self._plotter.reset_camera_clipping_range()
                # view_isometric() leaves this false even after explicitly framing the scene.
                self._plotter.renderer.camera.is_set = True
                self._plotter.suppress_rendering = False
                self._plotter.render()
            elif saved is not None:
                axes = [ax for ax in self._canvas.figure.axes if ax.get_label() != "<colorbar>"]
                for ax, (xlim, ylim, position) in zip(axes, saved, strict=False):
                    if space == "field":
                        # Adding/removing a colour bar can move the data on screen
                        # even when the numerical axis limits are unchanged.
                        ax.set_position(position)
                    ax.set(xlim=xlim, ylim=ylim)
                self._canvas.draw_idle()
            if (space == "frequency" and previous_key in self._views
                    and previous_key[1] == "frequency" and previous_key != key):
                for ax, (xlim, _, _) in zip(self._canvas.figure.axes, self._views[previous_key], strict=False):
                    ax.set_xlim(xlim)
                self._canvas.draw_idle()
            if (self._source.static and case.dimension == 1 and previous_key != key
                    and previous_key in self._views and previous_key[0] == "axes"):
                # E/D and voltage have different vertical units, but share the same x domain.
                self._canvas.figure.axes[0].set_xlim(self._views[previous_key][0][0])
                self._canvas.draw_idle()
            self._view_key = key
            info = (f"{len(self._source.cases)} frequency samples" if component in _SWEEP_PLOTS
                    else self._source.info(case, mode))
            if component == "Band diagram":
                info = f"{len(self._source.cases)} wavevector samples"
            if space == "rcs" and self._structure.isChecked() and not message:
                info += "   ·   Structure scaled for display"
            if self._source.periodic and view.spatial:
                info += "   ·   Physical Bloch field" if self._update_phase is not None else "   ·   Bloch envelope"
            if view.spatial and not self._source.static and component not in _CARTESIAN_COMPONENTS:
                info += "   ·   Colour = " + ("instantaneous norm" if self._update_phase else "phasor norm")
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

    def _field_2d(self, case, component, quantity):
        if self._source.scattering:
            from fem.scattering.visualization import plot_result
            figure = plot_result(case, component=component, quantity=quantity, sigma=self._angular_data)
            message = ""
            if component == "RCS":
                from fem.scattering._polar_geometry import add_geometry, add_incident_wave

                if self._structure.isChecked() and not add_geometry(figure.axes[0], case):
                    message = "No scatterer geometry in this result."
                if self._incident.isChecked():
                    add_incident_wave(figure.axes[0], case)
            return self._matplotlib(figure), message
        from matplotlib.figure import Figure
        from fem.electrostatics.result_api import draw_planar_view
        figure = Figure()
        message = draw_planar_view(figure.subplots(), case, component,
                                   mesh_overlay=self._mesh.isChecked(), material=self._material.isChecked())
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
        structure = self._source.view(component).angular
        overlays = dict(mesh_overlay=self._mesh.isChecked(),
                        material=(self._structure if structure else self._material).isChecked())
        if plane:
            from ._modal_plane import PlanarModeView
            if self._plane is None:
                axes = "xz" if self._source.xz_modal else "xy"
                mesh = self._source.mesh_data(case)
                port_axes = mesh.axes if mesh is not None and "port_mesh" in getattr(case, "metadata", {}) else None
                self._plane = PlanarModeView(plotter, self._source.selected_mode(case, mode), mesh, axes,
                                             port_axes=port_axes)
            angle = self._phase.value() if self._phase_active and self._phase.isEnabled() else None
            self._update_phase, message = self._plane.show(component, quantity, angle, **overlays)
        elif (self._source.family == "waveguide" and component in _CARTESIAN_COMPONENTS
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
                                                  phase_deg=self._phase.value(), pattern=self._angular_data, **overlays)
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
            message = draw_3d(plotter, case, component, quantity, sigma=self._angular_data,
                              incident_wave=self._incident.isChecked(), **overlays)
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
                                  actor_name="modal_envelope" if self._source.periodic else None,
                                  **overlays)
        if self._source.family == "waveguide" and self._source.mesh_data(case) is None:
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
    def _embed(self, scroll_area):
        """Host the same controls in a workbench tab, including the status bar."""
        from PySide6.QtCore import Qt

        self._window.setParent(scroll_area, Qt.WindowType.Widget)
        scroll_area.setWidget(self._window)

    def _dispose(self):
        """Release the native view when replacing an embedded result."""
        for port in getattr(self, "_port_windows", ()):
            port._dispose()
        self._window.close()
        self._clear_body()
        self._window.deleteLater()

    def _pause(self):
        if hasattr(self, "_play"):
            self._play.setChecked(False)

    def show(self, *, block: bool = True) -> ResultViewer:
        if self._source.antenna and not self._antenna_actions:
            self._add_antenna_toolbar()
        elif self._source.scattering:
            from fem.gui.appearance import STYLE, icon

            self._window.setStyleSheet(STYLE)
            self._window.setWindowIcon(icon("farfield"))
        self._window.show()
        if block:
            self._app.exec()
        return self


def show(result: Any, *, block: bool = True) -> ResultViewer:
    """Open the interactive viewer for a result object or HDF5 archive path."""
    if isinstance(result, (str, os.PathLike)):
        from .persistence import load

        result = load(result)
    if os.environ.get("QT_QPA_PLATFORM") == "offscreen":
        block = False
    return ResultViewer(result).show(block=block)


__all__ = ["ResultViewer", "add_arrows", "cell_materials", "plot_mode_vector", "populate_3d", "show"]
