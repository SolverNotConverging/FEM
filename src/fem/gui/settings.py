"""The Settings column shared by the material, geometry, mesh and study steps."""

from PySide6 import QtWidgets as W
from PySide6.QtCore import Qt, QSignalBlocker, Signal, QSize

from ._backend_picker import configure_backend
from .mesh_panel import MeshPanel, mesh_size_label
from .panels import column, material_summary
from .project import conductor_names, material_names, resolve_expression
from ._expressions import parameter_values


def _label(text, role="hint"):
    label = W.QLabel(text)
    label.setObjectName(role)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    return label


def _command(action, *, primary=False, title=None):
    button = W.QPushButton(action.icon(), action.text())
    if primary:
        button.setObjectName("primary")
    button.clicked.connect(action.trigger)

    def update():
        button.setText(title or action.text())
        button.setIcon(action.icon())
        button.setEnabled(action.isEnabled())

    update()
    action.changed.connect(update)
    return button


def _page():
    frame = W.QFrame()
    frame.setObjectName("panel")
    layout = column(frame, 9)
    layout.setContentsMargins(12, 12, 12, 12)
    return frame, layout


class SettingsPane(W.QFrame):
    material_changed = Signal(str)
    study_mesh_changed = Signal(str, int, int)
    backend_changed = Signal(str)
    port_selected = Signal(int)

    def __init__(self, actions):
        super().__init__()
        self.setObjectName("panel")
        self.setMinimumWidth(239)
        layout = column(self)
        layout.addWidget(_label("Settings", "panelTitle"))
        self.scroll = W.QScrollArea()
        self.scroll.setObjectName("properties")
        self.scroll.setWidgetResizable(True)
        layout.addWidget(self.scroll)
        self.mesh = MeshPanel()
        self.material_page, form = _page()
        form.addWidget(_label("Materials", "editorTitle"))
        form.addWidget(_label("Active material", "sectionTitle"))
        self.active_choice = W.QComboBox()
        self.active_choice.setPlaceholderText("Choose material…")
        self.active_choice.setSizeAdjustPolicy(W.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.active_choice.activated.connect(
            lambda: self.material_changed.emit(self.active_choice.currentText())
        )
        form.addWidget(self.active_choice)
        self.properties = _label("")
        form.addWidget(self.properties)
        self.material_in_use = False
        self.usage = _label("")
        form.addWidget(self.usage)
        form.addWidget(_command(actions["material"]))
        form.addWidget(_command(actions["edit_material"]))
        form.addWidget(_command(actions["delete_material"]))
        form.addStretch()
        self.results_page, form = _page()
        form.addWidget(_label("Results", "editorTitle"))
        self.archive = _label("")
        form.addWidget(self.archive)
        form.addWidget(_command(actions["result"]))
        self.case_summary = _label("")
        form.addWidget(self.case_summary)
        self.pattern_help = W.QWidget()
        help_layout = column(self.pattern_help, 8)
        help_layout.addWidget(_label("Far field", "sectionTitle"))
        help_layout.addWidget(
            _label(
                "Choose Directivity, Gain or Realized gain. In 3D, use Show structure to display "
                "the antenna centred and scaled inside the pattern."
            )
        )
        help_layout.addWidget(
            _label(
                "For a polar cut, choose XY, XZ or YZ. Custom rotates a vertical plane around Z. Azimuth starts at +X and increases toward +Y."
            )
        )
        form.addWidget(self.pattern_help)
        form.addStretch()
        self.overview, form = _page()
        form.addWidget(_label("Place an object", "editorTitle"))
        form.addWidget(_label("Material", "sectionTitle"))
        self.material = W.QComboBox()
        self.material.setPlaceholderText("Choose material…")
        self.material.setSizeAdjustPolicy(W.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.material.activated.connect(
            lambda: self.material_changed.emit(self.material.currentText())
        )
        form.addWidget(self.material)
        self.details = _label("")
        form.addWidget(self.details)
        form.addWidget(_command(actions["material"]))
        form.addWidget(_label("Geometry", "sectionTitle"))
        row = W.QHBoxLayout()
        for key in ("block", "cylinder", "sphere"):
            button = W.QToolButton()
            button.setDefaultAction(actions[key])
            button.setIconSize(QSize(28, 28))
            button.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
            button.setSizePolicy(W.QSizePolicy.Expanding, W.QSizePolicy.Preferred)
            row.addWidget(button)
        form.addLayout(row)
        self.sheet = _command(actions["sheet"], title="Sheet from profile")
        form.addWidget(self.sheet)
        self.conductor_help = _label(
            "A solid excludes its interior from the mesh. Set one Block size to zero "
            "or use a profile to apply the material to both sides of a sheet."
        )
        form.addWidget(self.conductor_help)
        self.priority = _label(
            "Later solids replace earlier materials where they overlap. "
            "For a bore, place a Vacuum cylinder after the metal. "
            "Right-click a solid in Geometry to change its order."
        )
        form.addWidget(self.priority)
        form.addWidget(
            _label(
                "Set size and position in mm. Use named parameters for dimensions that change together."
            )
        )
        form.addWidget(_command(actions["parameter"]))
        form.addWidget(_label("Simulation", "sectionTitle"))
        form.addWidget(_command(actions["solver"]))
        self.boundary = _command(actions["domain"])
        form.addWidget(self.boundary)
        form.addWidget(_command(actions["settings"]))
        form.addWidget(_command(actions["study"]))
        form.addStretch()
        self.examples = W.QWidget()
        examples = column(self.examples, 6)
        examples.addWidget(_label("Examples", "sectionTitle"))
        examples.addWidget(_command(actions["patch"]))
        examples.addWidget(_command(actions["lumped_patch"]))
        examples.addWidget(_command(actions["guide"]))
        examples.addWidget(_command(actions["circular"]))
        examples.addWidget(_command(actions["radiator"]))
        form.addWidget(self.examples)
        self.ports, form = _page()
        form.addWidget(_label("Ports", "editorTitle"))
        form.addWidget(_command(actions["lumped"], title="Add lumped port"))
        form.addWidget(
            _label(
                "Drive a gap between two conductors. Pick the facing surfaces or enter the gap coordinates."
            )
        )
        form.addWidget(_command(actions["port"], title="Add waveguide port"))
        form.addWidget(
            _label(
                "Select a guide opening or choose Microstrip for an unshielded board edge. "
                "Preview the modes before computing the study."
            )
        )
        form.addWidget(_label("Defined ports", "sectionTitle"))
        self.port_choice = W.QComboBox()
        self.port_choice.setSizeAdjustPolicy(W.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.port_choice.activated.connect(self.port_selected.emit)
        form.addWidget(self.port_choice)
        form.addStretch()
        self.study, form = _page()
        form.addWidget(_label("Study 1", "editorTitle"))
        self.study_type = _label("")
        form.addWidget(self.study_type)
        form.addWidget(_label("Solver backend", "sectionTitle"))
        self.backend = W.QComboBox()
        self.backend.setSizeAdjustPolicy(W.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.backend.activated.connect(self._choose_backend)
        form.addWidget(self.backend)
        self.backend_hint = _label("")
        form.addWidget(self.backend_hint)
        form.addWidget(_command(actions["solver"]))
        self.sweep = _command(actions["sweep"])
        form.addWidget(self.sweep)
        form.addWidget(_label("Mesh selection", "sectionTitle"))
        self.mesh_choice = W.QComboBox()
        self.mesh_choice.setSizeAdjustPolicy(W.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.mesh_choice.activated.connect(self._choose_mesh)
        form.addWidget(self.mesh_choice)
        self.mesh_summary = _label("")
        form.addWidget(self.mesh_summary)
        form.addWidget(_command(actions["settings"]))
        form.addWidget(_label("Computation", "sectionTitle"))
        self.method = _label("")
        form.addWidget(self.method)
        form.addWidget(_command(actions["solve"], primary=True))
        form.addWidget(_command(actions["python"]))
        form.addStretch()
        self.show_page(self.overview)

    def show_page(self, widget):
        if self.scroll.widget() is widget:
            return
        previous = self.scroll.takeWidget()
        if previous is not None:
            previous.hide()
            previous.setParent(self)
        self.scroll.setWidget(widget)
        widget.show()
        self.scroll.verticalScrollBar().setValue(0)

    def set_material(self, project, name):
        conductor = name in conductor_names(project)
        self.conductor_help.setVisible(conductor)
        self.sheet.setVisible(conductor and bool(project.profiles))
        for combo in (self.material, self.active_choice):
            with QSignalBlocker(combo):
                combo.clear()
                combo.addItems(material_names(project))
                combo.setCurrentIndex(combo.findText(name))
        custom = next((m for m in project.materials if m.name == name), None)
        summary = material_summary(name, custom)
        self.details.setText(summary)
        used = [
            item.name
            for item in (*project.features, *project.profiles, *project.boundaries)
            if item.material == name
        ]
        self.material_in_use = bool(used)
        self.properties.setText(
            summary if custom or not name else f"{summary}\nBuilt-in · Read only"
        )
        if used:
            self.usage.setText("Used by " + ", ".join(used) + ".")
        else:
            self.usage.setText("Available for new objects." if name else "")
        self.examples.setVisible(not project.features)

    def set_result(self, path, case, has_pattern):
        self.archive.setText(path.name if path else "Open a saved result or compute a study.")
        self.archive.setToolTip(str(path) if path else "")
        self.pattern_help.setVisible(has_pattern)
        lines = []
        if case is not None:
            if getattr(case, "frequency", None) is not None:
                lines.append(f"Frequency   ·   {case.frequency / 1e9:.6g} GHz")
            if hasattr(case, "incident_power"):
                lines.extend(
                    (
                        f"Incident   ·   {case.incident_power:.5g} W",
                        f"Accepted   ·   {case.accepted_power:.5g} W",
                        f"Radiated   ·   {case.radiated_power:.5g} W",
                    )
                )
                info = case.metadata
                if "port_rear_power_w" in info:
                    lines.append(f"Port rear flux   ·   {info['port_rear_power_w']:.5g} W")
                if info.get("bulk_loss_w"):
                    lines.append(f"Bulk material loss   ·   {info['bulk_loss_w']:.5g} W")
                if info.get("region_surface_losses_w") or info.get("face_impedance_losses_w"):
                    lines.append(f"Conductor loss   ·   {info['surface_loss_w']:.5g} W")
                    for owner, sides in info.get("face_impedance_losses_w", {}).items():
                        values = "    ".join(
                            f"{side}  {watts:.4g} W" for side, watts in sides.items()
                        )
                        lines.append(f"Region {owner}   ·   {values}")
        self.case_summary.setText("\n".join(lines))

    def show_ports(self, project):
        self.port_choice.clear()
        self.port_choice.addItems(
            [f"{p.name}   ·   {'Microstrip' if p.microstrip else p.kind}" for p in project.ports]
        )
        self.port_choice.setPlaceholderText("Edit a port…" if project.ports else "No ports yet")
        self.port_choice.setCurrentIndex(-1)
        self.port_choice.setEnabled(bool(project.ports))
        self.show_page(self.ports)

    def show_study(self, project):
        self.show_page(self.study)
        s = project.settings
        self.refinements = s.refinements
        parameters = parameter_values(project.parameters)
        start = resolve_expression(s.frequency, parameters)
        title = f"Frequency domain   ·   {start:g} GHz"
        if s.sweep_stop:
            stop = resolve_expression(s.sweep_stop, parameters)
            title = f"Linear sweep   ·   {s.sweep_points} samples\n{start:g} – {stop:g} GHz"
        self.study_type.setText(f"{title}\nPorts   ·   {len(project.ports)}")
        self.mesh_choice.clear()
        for i, (size, order, result) in enumerate(self.mesh.options, 1):
            self.mesh_choice.addItem(
                f"Mesh {i} · {mesh_size_label(size)} · P{order}", (size, order)
            )
            if result is self.mesh.active:
                self.mesh_choice.setCurrentIndex(i - 1)
        if self.mesh.active is None:
            self.mesh_choice.insertItem(0, f"Build · {mesh_size_label(s.size)} · P{s.order}")
            self.mesh_choice.setCurrentIndex(0)
            self.mesh_summary.setText(
                "No preview for this size. Build and inspect the mesh first or compute directly."
            )
        else:
            self.mesh_summary.setText(
                f"{len(self.mesh.active.elements):,} tetrahedra. The solver checks the rebuilt mesh against this selection."
            )
        configure_backend(self.backend, s.backend)
        reason = self.backend.currentData(Qt.ItemDataRole.ToolTipRole)
        self.backend_hint.setText(
            "Auto selects a solver for the problem size and available hardware."
            if s.backend == "auto"
            else "Point to a disabled backend to see what it requires."
        )
        method = f"Maximum refinements   ·   {s.refinements}"
        if reason:
            method += f"\n{reason} Choose Auto or another available backend."
        self.method.setText(method)

    def _choose_backend(self, row):
        if row >= 0 and self.backend.model().item(row).isEnabled():
            self.backend_changed.emit(self.backend.itemData(row))

    def _choose_mesh(self, index):
        if settings := self.mesh_choice.itemData(index):
            self.study_mesh_changed.emit(*settings, self.refinements)
