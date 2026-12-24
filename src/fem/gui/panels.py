"""Project navigation, parameters and model history."""

from PySide6 import QtWidgets as W
from PySide6.QtCore import Qt, QSignalBlocker, Signal
from PySide6.QtGui import QColor

from fem import shapes
from fem.common.materials import GoodConductor

from .appearance import icon
from .mesh_panel import mesh_size_label
from .project import material_names, material_preset


def material_summary(name, custom=None):
    """Use the same units and parameter expressions in Settings and tree tooltips."""
    if custom is not None:
        if custom.kind == "Impedance":
            return f"Surface impedance · R = {custom.resistance} Ω · X = {custom.reactance} Ω"
        if custom.kind == "Conductor":
            return f"Conductor · σ = {custom.conductivity} S/m · μr = {custom.mu}"
        return (
            f"Dielectric · εr = {custom.epsilon} · μr = {custom.mu} · tan δ = {custom.loss_tangent}"
        )
    preset = material_preset(name)
    if isinstance(preset, GoodConductor):
        return f"Conductor · σ = {preset.conductivity:.6g} S/m · μr = {preset.mu:g}"
    if name == "PEC":
        return "Perfect electric conductor"
    if preset is not None:
        label = "Air (vacuum approximation)" if name == "Air" else name
        return f"{label} · εr = {preset.epsilon.real:g} · μr = {preset.mu.real:g}"
    return "Select or add a material to place an object."


def column(parent, spacing=0):
    layout = W.QVBoxLayout(parent)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(spacing)
    return layout


class Navigation(W.QFrame):
    edited = Signal(str, object)
    selection = Signal(str)
    visibility = Signal(str, bool)
    material_selected = Signal(str)

    def __init__(self):
        super().__init__()
        self.setObjectName("panel")
        layout = column(self)
        label = W.QLabel("Model Builder")
        label.setObjectName("panelTitle")
        layout.addWidget(label)
        self.search = W.QLineEdit()
        self.search.setPlaceholderText("Filter model…")
        self.search.setClearButtonEnabled(True)
        layout.addWidget(self.search)
        self.tree = W.QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setIndentation(14)
        self.tree.setUniformRowHeights(True)
        self.tree.setEditTriggers(W.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tree.setExpandsOnDoubleClick(False)
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.setToolTip("Choose a material to place objects. Double-click an item to edit it.")
        self.tree.itemDoubleClicked.connect(self._activate)
        self.tree.currentItemChanged.connect(self._select)
        self.tree.itemClicked.connect(self._choose_material)
        self.tree.itemChanged.connect(self._check)
        layout.addWidget(self.tree)
        self.search.textChanged.connect(self.filter)
        self.parts = {}
        self.materials = {}
        self.active_material = ""

    def _activate(self, item):
        if item.group:
            self.edited.emit(item.group, item.index)
        else:
            item.setExpanded(not item.isExpanded())

    def _select(self, item):
        self.selection.emit(item.name if item and item.group == "features" else "")
        if item:
            self._choose_material(item)

    def _choose_material(self, item):
        # Also handle a click on the already selected row after a toolbar change.
        if item.material and item.material != self.active_material:
            self.set_active_material(item.material)
            self.material_selected.emit(item.material)

    def set_active_material(self, name):
        """Reflect the placement material without selecting a different tree row."""
        self.active_material = name if name in self.materials else ""
        with QSignalBlocker(self.tree):
            for material, item in self.materials.items():
                active = material == self.active_material
                font = item.font(0)
                font.setBold(active)
                item.setFont(0, font)
                item.setText(0, material + ("   ·   Active" if active else ""))
                if active and self.metals is not None and item.parent() is self.metals:
                    self.metals.setExpanded(True)

    def _check(self, item):
        if item.group == "features" and item.name in self.roots:
            self.visibility.emit(item.name, item.checkState(0) == Qt.CheckState.Checked)

    def pick(self, name):
        item = self.parts.get(name)
        if item and item.isHidden():
            self.search.clear()
        self.tree.setCurrentItem(item)
        if item:
            self.tree.scrollToItem(item)

    def current(self):
        item = self.tree.currentItem()
        return (item.group, item.index) if item else ("", None)

    def filter(self, text):
        match = text.strip().casefold()

        def visit(item, show):
            inherited = show or match in item.text(0).casefold()
            visible = inherited
            for i in range(item.childCount()):
                if visit(item.child(i), inherited):
                    visible = True
            item.setHidden(not visible)
            if match and visible:
                item.setExpanded(True)
            return visible

        for i in range(self.tree.topLevelItemCount()):
            visit(self.tree.topLevelItem(i), False)

    def refresh(self, project, resolved, hidden, results):
        def add(parent, label, key, group="", index=None):
            node = W.QTreeWidgetItem(parent, [label])
            node.group, node.index, node.name, node.material = group, index, "", ""
            node.setIcon(0, icon(key))
            if parent is self.tree:
                font = node.font(0)
                font.setBold(True)
                node.setFont(0, font)
            return node

        with QSignalBlocker(self.tree):
            self.tree.clear()
            self.parts.clear()
            self.materials.clear()
            self.roots = resolved.roots
            definitions = add(self.tree, "Global Definitions", "settings")
            parameters = add(definitions, "Parameters", "parameter", "parameters")
            for i, p in enumerate(project.parameters):
                add(parameters, f"{p.name} = {p.expression}", "parameter", "parameters", i)
            definitions.setExpanded(True)

            component = add(self.tree, "Component 1 (3D)", "domain")
            materials = add(component, "Materials", "material", "materials")
            self.metals = None
            allowed = material_names(project)
            custom = {m.name: i for i, m in enumerate(project.materials) if m.name in allowed}
            presets = [name for name in allowed if name not in custom]
            for name in (*custom, *presets):
                index = custom.get(name)
                group = "materials" if index is not None else ""
                parent = materials
                if index is None and isinstance(material_preset(name), GoodConductor):
                    if self.metals is None:
                        self.metals = add(materials, "Metals", "material")
                        self.metals.setToolTip(
                            0, "Built-in metals with frequency-dependent surface impedance."
                        )
                    parent = self.metals
                item = add(parent, name, "material", group, index)
                item.material = name
                custom_material = project.materials[index] if index is not None else None
                tip = "Double-click to edit." if custom_material else "Built-in material."
                item.setToolTip(
                    0, f"{material_summary(name, custom_material)}\nSelect for new objects. {tip}"
                )
                self.materials[name] = item
            self.set_active_material(self.active_material)
            materials.setExpanded(True)

            geometry = add(component, "Geometry 1", "brick", "geometry")
            s = project.settings
            planes = {}
            for i, plane in enumerate(project.planes):
                axes = "XYZ".replace(plane.axis.upper(), "")
                item = add(geometry, f"{plane.name} · {axes}", "plane", "planes", i)
                item.setToolTip(0, f"Work plane · {plane.axis} = {plane.offset} mm")
                planes[plane.name] = item
            for i, profile in enumerate(project.profiles):
                item = add(
                    planes[profile.plane],
                    f"{profile.name} ({profile.material})",
                    profile.kind.lower(),
                    "profiles",
                    i,
                )
                item.setToolTip(0, f"{profile.kind} · {profile.plane} · {profile.material}")
            for plane in planes.values():
                plane.setExpanded(True)
            descriptions = {
                m.name: material_summary(m.name, m)
                for m in project.materials
                if m.kind in ("Impedance", "Conductor")
            }
            for i, f in enumerate(project.features):
                name = f.name
                shape = resolved.shapes[name]
                sheet = isinstance(shape, shapes.Sheet)
                symbol = "sheet" if sheet else "brick" if f.kind == "Block" else f.kind.lower()
                item = add(
                    geometry,
                    f"{name} ({f.material})",
                    "layer" if f.support and not sheet else symbol,
                    "features",
                    i,
                )
                item.name = name
                if sheet:
                    source = f" · {f.profile}" if f.profile else " · Block"
                    origin = f" · On {f.support}" if f.support else ""
                    item.setToolTip(
                        0,
                        f"Two-sided sheet{source}{origin} · {shape.axis} = "
                        f"{shape.position * 1000:.6g} mm · Zero thickness",
                    )
                elif f.profile:
                    base = f" · On {f.support}" if f.support else ""
                    item.setToolTip(0, f"Extrude {f.profile}{base} · Thickness {f.values[1]} mm")
                else:
                    item.setToolTip(0, " · ".join((f.kind, *f.inputs, f.material)))
                if f.material in descriptions:
                    item.setToolTip(0, f"{item.toolTip(0)}\n{descriptions[f.material]}")
                self.parts[name] = item
                if name in self.roots:
                    if not sheet:
                        item.setToolTip(
                            0,
                            item.toolTip(0)
                            + "\nLater solids replace earlier materials in overlaps.",
                        )
                    item.setCheckState(
                        0, Qt.CheckState.Unchecked if name in hidden else Qt.CheckState.Checked
                    )
                else:
                    item.setForeground(0, QColor("#56728e"))
            geometry.setExpanded(True)

            physics = add(component, "Electromagnetic Waves (PML)", "solver", "solver")
            mode = "Automatic" if not s.pml_distance and not s.pml_thickness else "Custom"
            node = add(
                physics, "PML · " + (mode if s.auto_domain else "Fixed bounds"), "pml", "domain"
            )
            node.setToolTip(0, f"All six sides · {resolved.pml_thickness * 1000:.6g} mm thick")
            monitor = add(physics, "Far field · Automatic", "monitor", "domain")
            monitor.setToolTip(0, "Inspect the closed monitor inside the PML interface.")
            for i, wall in enumerate(project.boundaries):
                label = f"{wall.name} · {wall.solid} {wall.face}"
                item = add(physics, label, "boundary", "boundaries", i)
                item.setToolTip(0, f"Impedance · {wall.material} on {wall.solid} {wall.face}")
            ports = add(physics, "Ports", "port", "ports")
            for i, port in enumerate(project.ports):
                extra = ""
                port_type = "Microstrip" if port.microstrip else port.kind
                if port.kind == "Lumped":
                    if port.shape == "Circle":
                        port_type = "Cylindrical lumped"
                    shape = "Cylinder" if port.shape == "Circle" else "Lumped"
                    label = f"{port.name} · {shape} ({port.impedance} Ω)"
                    symbol = "lumped"
                else:
                    where = (
                        f"{port.solid} {port.face}"
                        if port.solid
                        else f"{port.axis}={port.position} mm"
                    )
                    label = f"{port.name} · {port_type} ({port.axis.upper()})"
                    position = resolved.ports[port.name][0] * 1000
                    extra = f" · Mode {port.mode}\n{where}   ·   {position:.6g} mm"
                    if port.microstrip:
                        a, b, c, d = resolved.ports[port.name][1]
                        extra += f"\nNumerical cross-section · {(b - a) * 1000:.6g} × {(d - c) * 1000:.6g} mm"
                    symbol = "port"
                item = add(ports, label, symbol, "ports", i)
                if port.name in resolved.circles:
                    extra += f" · Radius {resolved.circles[port.name][2] * 1000:.6g} mm"
                if port.other:
                    extra += f" · {port.solid} to {port.other}"
                item.setToolTip(0, f"{port_type} port · {port.axis} · Phase {port.phase}°" + extra)
            ports.setExpanded(True)
            physics.setExpanded(True)
            self.mesh_root = add(component, f"Mesh · {mesh_size_label(s.size)}", "mesh", "mesh")
            component.setExpanded(True)

            study = add(self.tree, "Study 1", "solve", "study")
            if s.sweep_stop:
                label = f"Sweep · {s.frequency}–{s.sweep_stop} GHz"
                item = add(study, label, "sweep", "study")
                item.setToolTip(0, f"Frequency sweep · {s.sweep_points} samples")
            else:
                add(study, f"Frequency Domain · {s.frequency} GHz", "solver", "study")
            study.setExpanded(True)
            output = add(self.tree, "Results", "result", "results")
            for path in results:
                item = add(output, path.name, "result", "results", path)
                item.setToolTip(0, str(path))
            output.setExpanded(True)
            self.filter(self.search.text())

    def sync_meshes(self, options, active, settings):
        """Keep the mesh list and study selection visible when editing other nodes."""
        with QSignalBlocker(self.tree):
            self.mesh_root.takeChildren()
            self.mesh_root.setText(
                0, "Meshes" if options else f"Mesh · {mesh_size_label(settings.size)}"
            )
            for i, (size, order, geometry, mesh) in enumerate(options):
                label = f"Mesh {i + 1} · {mesh_size_label(size)} · P{order} Q{geometry}"
                if mesh is active:
                    label = "✓ " + label
                node = W.QTreeWidgetItem(self.mesh_root, [label])
                node.group, node.index, node.name, node.material = "mesh", i, "", ""
                node.setIcon(0, icon("mesh"))
                status = "Study mesh" if mesh is active else "Preview"
                node.setToolTip(0, f"{label}\n{status} · {len(mesh.elements):,} tetrahedra")
                font = node.font(0)
                font.setBold(mesh is active)
                node.setFont(0, font)
            self.mesh_root.setExpanded(True)
            self.filter(self.search.text())


def table(labels):
    grid = W.QTableWidget(0, len(labels))
    grid.setHorizontalHeaderLabels(labels)
    grid.verticalHeader().hide()
    grid.verticalHeader().setDefaultSectionSize(26)
    grid.setAlternatingRowColors(True)
    grid.setShowGrid(False)
    grid.horizontalHeader().setSectionResizeMode(W.QHeaderView.ResizeMode.Stretch)
    grid.horizontalHeader().setDefaultAlignment(
        Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
    )
    grid.setSelectionBehavior(W.QAbstractItemView.SelectionBehavior.SelectRows)
    grid.setSelectionMode(W.QAbstractItemView.SelectionMode.SingleSelection)
    return grid


def fill_table(grid, rows, editable=()):
    with QSignalBlocker(grid):
        grid.setRowCount(len(rows))
        for i, row in enumerate(rows):
            for j, value in enumerate(row):
                item = W.QTableWidgetItem(value)
                if j not in editable:
                    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                    item.setForeground(QColor("#426789"))
                grid.setItem(i, j, item)
