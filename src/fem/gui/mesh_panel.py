"""Compare initial tetrahedral meshes independently of the active study settings."""

from dataclasses import dataclass
from types import SimpleNamespace

from PySide6 import QtWidgets as W
from PySide6.QtCore import QSignalBlocker, Qt, Signal

from fem.adaptivity.policy import mesh_quality
from fem.common._mesh_sizing import preset_density

from ._expressions import resolve_expression
from .jobs import JobResult
from .project import PHYSICS_PRESETS, validate


def mesh_size_label(size):
    """Describe a manual length or a physics preset in the tree and study controls."""
    if size.startswith("Physics:"):
        return "Physics · " + size.removeprefix("Physics:")
    return f"{size} mm"


@dataclass(frozen=True)
class _Candidate:
    mesh: JobResult
    minimum_edge: float
    maximum_edge: float
    minimum_quality: float


def _measure(mesh):
    # Give the existing quality routine the solver's layout through array views.
    # Limit its temporary vertex and determinant arrays even on very fine meshes.
    low, high, quality = float("inf"), 0.0, float("inf")
    batch = 32768
    for start in range(0, len(mesh.elements), batch):
        cells = mesh.elements[start : start + batch]
        data = mesh_quality(SimpleNamespace(dim=lambda: 3, p=mesh.points.T, t=cells.T))
        low = min(low, data["minimum_edge"])
        high = max(high, data["maximum_edge"])
        quality = min(quality, data["minimum_quality"])
    return _Candidate(mesh, low, high, quality)


def _heading(text):
    label = W.QLabel(text)
    label.setObjectName("panelTitle")
    return label


class MeshPanel(W.QFrame):
    """The selected row is a preview. Only an explicit choice changes the study."""

    build_requested = Signal(str, int, int, int)
    choose_requested = Signal(str, int, int, int)
    inspect_requested = Signal()
    removed = Signal()

    def __init__(self, parent=None):
        from .panels import column, table

        super().__init__(parent)
        self.setObjectName("panel")
        self._candidates = {}
        self._study = None
        self._selected = None
        self._parameters = {}
        self._refinements = 0
        layout = column(self)
        layout.addWidget(_heading("Free tetrahedral"))
        self.form = form = W.QFormLayout()
        form.setContentsMargins(10, 10, 10, 10)
        form.setSpacing(7)
        form.setFieldGrowthPolicy(W.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setRowWrapPolicy(W.QFormLayout.RowWrapPolicy.WrapLongRows)
        layout.addLayout(form)
        self.sizing = W.QComboBox()
        self.sizing.addItems(("Manual size", "Physics-controlled"))
        self.sizing.setAccessibleName("Mesh sizing")
        self.sizing.setToolTip(
            "Choose a maximum length or let the study frequency determine the mesh."
        )
        self.physics_preset = W.QComboBox()
        self.physics_preset.addItems(PHYSICS_PRESETS)
        self.physics_preset.setCurrentText("Normal")
        self.frequency = W.QLabel()
        self.frequency.setWordWrap(True)
        self.preset = W.QComboBox()
        self.preset.setToolTip("Presets use the longest side of the simulation domain.")
        self.size_edit = W.QLineEdit()
        self.size_edit.setToolTip("Enter a length in mm or an expression such as width / 6.")
        self.order = W.QComboBox()
        self.order.addItems(["Linear (1)", "Quadratic (2)"])
        self.geometry_order = W.QComboBox()
        self.geometry_order.addItems(["Q1 (linear)", "Q2 (quadratic)", "Q3 (cubic)"])
        self.geometry_order.setCurrentIndex(1)
        self.geometry_order.setToolTip("Sets the shape of curved edges and faces independently of the field order.")
        self.refinements = W.QSpinBox()
        self.refinements.setRange(0, 2**31 - 1)
        self.refinements.setToolTip(
            "Maximum adaptive refinements during the study. Use 0 to disable."
        )
        form.addRow(self.sizing)
        form.addRow("Resolution", self.physics_preset)
        form.addRow("Frequency", self.frequency)
        form.addRow("Size preset", self.preset)
        form.addRow("Max. size (mm)", self.size_edit)
        form.addRow("Field order", self.order)
        form.addRow("Geometry order", self.geometry_order)
        form.addRow("Max. refinements", self.refinements)
        self.note = W.QLabel()
        self.note.setWordWrap(True)
        self.note.setObjectName("hint")
        form.addRow(self.note)
        self.error = W.QLabel()
        self.error.setObjectName("error")
        self.error.setTextFormat(Qt.TextFormat.PlainText)
        self.error.setWordWrap(True)
        self.error.hide()
        form.addRow(self.error)
        self.build_button = W.QPushButton("Build mesh")
        self.build_button.setObjectName("primary")
        form.addRow(self.build_button)

        layout.addWidget(_heading("Compare meshes"))
        self.empty = W.QLabel(
            "Build an initial mesh to check its quality. Change the size or order and build again to compare."
        )
        self.empty.setWordWrap(True)
        self.empty.setContentsMargins(10, 10, 10, 10)
        self.empty.setObjectName("hint")
        layout.addWidget(self.empty)
        self.table = table(["Sizing", "Order", "Cells"])
        self.table.horizontalHeaderItem(2).setToolTip("Number of tetrahedra")
        self.table.verticalHeader().setSectionResizeMode(W.QHeaderView.ResizeMode.ResizeToContents)
        self.table.setEditTriggers(W.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setFixedHeight(112)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(1, W.QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, W.QHeaderView.ResizeMode.ResizeToContents)
        header.setDefaultAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.table)
        controls = W.QHBoxLayout()
        controls.setContentsMargins(10, 8, 10, 8)
        controls.setSpacing(7)
        layout.addLayout(controls)
        self.choose_button = W.QPushButton("Use for study")
        self.remove_button = W.QPushButton("Remove")
        self.remove_button.setToolTip("Discard the selected preview from this comparison.")
        controls.addWidget(self.choose_button, 1)
        controls.addWidget(self.remove_button)

        self.statistics = W.QWidget()
        stats = column(self.statistics)
        stats.addWidget(_heading("Mesh statistics"))
        grid = W.QGridLayout()
        grid.setContentsMargins(10, 8, 10, 8)
        grid.setVerticalSpacing(4)
        stats.addLayout(grid)
        self.values = []
        for row, title in enumerate(
            ("Nodes", "Tetrahedra", "Min. edge", "Max. edge", "Min. quality")
        ):
            label = W.QLabel(title)
            label.setObjectName("hint")
            value = W.QLabel()
            grid.addWidget(label, row, 0)
            grid.addWidget(value, row, 1, Qt.AlignmentFlag.AlignRight)
            self.values.append(value)
        self.statistics.setToolTip(
            "Mean-ratio quality is 1 for a regular tetrahedron and 0 at collapse."
        )
        layout.addWidget(self.statistics)
        layout.addStretch()

        self.build_button.clicked.connect(self._build)
        self.choose_button.clicked.connect(self._choose)
        self.remove_button.clicked.connect(self._remove)
        self.table.currentCellChanged.connect(self._inspect)
        self.sizing.currentIndexChanged.connect(self._sizing_changed)
        self.physics_preset.currentIndexChanged.connect(self._buttons)
        self.preset.currentIndexChanged.connect(self._apply_preset)
        self.size_edit.textEdited.connect(lambda: self.preset.setCurrentIndex(0))
        self.size_edit.textChanged.connect(self._buttons)
        self.order.currentIndexChanged.connect(self._buttons)
        self.geometry_order.currentIndexChanged.connect(self._buttons)
        self.refinements.valueChanged.connect(self._buttons)
        self._sizing_changed()

    @property
    def options(self):
        return tuple((*key, c.mesh) for key, c in self._candidates.items())

    @property
    def active(self):
        candidate = self._candidates.get(self._study)
        return candidate.mesh if candidate else None

    @property
    def preview(self):
        candidate = self._candidates.get(self._selected)
        return candidate.mesh if candidate else None

    def reset(self, project, resolved=None):
        self._candidates.clear()
        self.sync(project, resolved)

    def sync(self, project, resolved=None):
        """Restore the study selection, retaining alternatives for the same model."""
        s = project.settings
        self._study = (s.size, s.order, s.geometry_order)
        self._refinements = s.refinements
        self.refinements.setValue(s.refinements)
        # Both fixed and automatic PMLs expose the actual outer box in metres.
        resolved = resolved or validate(project)
        self._parameters = resolved.parameters
        limits = [value * 1000 for value in resolved.domain]
        frequency = resolve_expression(s.sweep_stop or s.frequency, self._parameters)
        label = "Sweep maximum" if s.sweep_stop else "Frequency"
        self.form.labelForField(self.frequency).setText(label)
        self.frequency.setText(f"{frequency:.8g} GHz")
        longest = max(b - a for a, b in zip(limits[::2], limits[1::2], strict=True))
        with QSignalBlocker(self.preset):
            self.preset.clear()
            self.preset.addItem("Custom")
            for name, count in (("Coarse", 6), ("Normal", 10), ("Fine", 16), ("Finer", 24)):
                size = longest / count
                self.preset.addItem(f"{name} ({size:.4g} mm)", f"{size:.9g}")
        # A physics-controlled project still needs a valid initial manual alternative.
        self.size_edit.setText(self.preset.itemData(2) if s.size.startswith("Physics:") else s.size)
        self._populate()

    def add(self, project, result, *, activate=True):
        """Cache an initial mesh and inspect it, optionally making it the study choice."""
        s = project.settings
        key = (s.size, s.order, s.geometry_order)
        self._candidates[key] = _measure(result)
        if activate:
            self.sync(project)
        else:
            self.refinements.setValue(s.refinements)
            self._populate(key)

    def _apply_preset(self):
        if self.preset.currentData():
            self.size_edit.setText(self.preset.currentData())

    def _sizing_changed(self):
        physics = self.sizing.currentIndex() == 1
        for widget in (self.physics_preset, self.frequency):
            self.form.setRowVisible(widget, physics)
        for widget in (self.preset, self.size_edit):
            self.form.setRowVisible(widget, not physics)
        self._buttons()

    def _size(self):
        if self.sizing.currentIndex() == 1:
            return "Physics:" + self.physics_preset.currentText()
        return self.size_edit.text().strip()

    def _populate(self, selection=None):
        from .panels import fill_table

        rows = []
        current = -1
        for i, (key, candidate) in enumerate(self._candidates.items()):
            size, order, geometry = key
            if key == (selection or self._study):
                current = i
            marker = "✓ " if key == self._study else ""
            rows.append(
                (marker + mesh_size_label(size), f"P{order} Q{geometry}", f"{len(candidate.mesh.elements):,}")
            )
        with QSignalBlocker(self.table):
            fill_table(self.table, rows)
            for i, key in enumerate(self._candidates):
                for j in range(3):
                    item = self.table.item(i, j)
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    font = item.font()
                    font.setBold(key == self._study)
                    item.setFont(font)
                    status = "Study mesh" if key == self._study else "Preview"
                    item.setToolTip(f"{status} · {mesh_size_label(key[0])} · P{key[1]} Q{key[2]}")
            self.table.setCurrentCell(current, 0)
        self._show(current)

    def _show(self, row):
        self._selected = list(self._candidates)[row] if row >= 0 else None
        size, order, geometry = self._selected or self._study
        physics = size.startswith("Physics:")
        if physics:
            self.physics_preset.setCurrentText(size.removeprefix("Physics:"))
        else:
            self.size_edit.setText(size)
        self.sizing.setCurrentIndex(int(physics))
        self.order.setCurrentIndex(order - 1)
        self.geometry_order.setCurrentIndex(geometry - 1)
        self.preset.setCurrentIndex(max(0, self.preset.findData(self.size_edit.text())))
        candidate = self._candidates.get(self._selected)
        if candidate:
            values = (
                f"{len(candidate.mesh.points):,}",
                f"{len(candidate.mesh.elements):,}",
                f"{candidate.minimum_edge * 1000:.4g} mm",
                f"{candidate.maximum_edge * 1000:.4g} mm",
                f"{candidate.minimum_quality:.4g}",
            )
            for label, text in zip(self.values, values, strict=True):
                label.setText(text)
        self._sizing_changed()

    def _inspect(self, row, column, old_row, old_column):
        if row != old_row:
            self._show(row)
            self.inspect_requested.emit()

    def _buttons(self):
        self.error.hide()
        order = self.order.currentIndex() + 1
        hint = "Adaptive refinement runs during the study."
        if self.sizing.currentIndex() == 1:
            density = preset_density(self.physics_preset.currentText().lower(), 3, order)
            hint = f"Target {density:g} elements per wavelength. " + hint
        self.note.setText(hint)
        self.empty.setVisible(not self._candidates)
        self.table.setVisible(bool(self._candidates))
        self.statistics.setVisible(self.preview is not None)
        self.choose_button.setVisible(bool(self._candidates))
        self.remove_button.setVisible(bool(self._candidates))
        alternative = self._selected is not None and self._selected != self._study
        self.remove_button.setEnabled(alternative)
        controls = (self._size(), order, self.geometry_order.currentIndex() + 1)
        self.choose_button.setEnabled(
            controls == self._selected
            and (alternative or self.refinements.value() != self._refinements)
        )

    def _build(self):
        size = self._size()
        try:
            if self.sizing.currentIndex() != 1 and resolve_expression(size, self._parameters) <= 0:
                raise ValueError("Enter a positive maximum element size.")
        except ValueError as exc:
            self.error.setText(str(exc))
            self.error.show()
            return
        self.build_requested.emit(
            size, self.order.currentIndex() + 1, self.geometry_order.currentIndex() + 1,
            self.refinements.value(),
        )

    def _choose(self):
        self.choose_requested.emit(*self._selected, self.refinements.value())

    def _remove(self):
        del self._candidates[self._selected]
        self._populate()
        self.removed.emit()
        self.inspect_requested.emit()
