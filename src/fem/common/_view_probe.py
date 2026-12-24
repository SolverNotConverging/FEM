"""Point inspection and line profiles on recorded FEM samples."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from ._modal_phase import _samples


@dataclass
class Samples:
    """Nearest recorded sample values. No interpolation across material boundaries."""

    axes: tuple[str, ...]
    points: np.ndarray
    values: np.ndarray
    label: str

    def __post_init__(self):
        self.tree = cKDTree(self.points)

    @property
    def headers(self):
        return ("distance (m)", *(f"{a} (m)" for a in self.axes),
                *(f"sample {a} (m)" for a in self.axes), "offset (m)", self.label)

    def profile(self, start, end=None, count=101):
        """Columns give distance along the cut, query point, sample point, offset and value."""
        first = np.asarray(start, dtype=float)
        last = first if end is None else np.asarray(end, dtype=float)
        for point in (first, last):
            if point.shape != (len(self.axes),) or not np.isfinite(point).all():
                raise ValueError(f"Enter one finite coordinate per axis ({', '.join(self.axes)}) in metres.")
        if end is not None and not 2 <= count <= 10000:
            raise ValueError("Choose between 2 and 10,000 points on the line.")
        locations = np.linspace(first, last, 1 if end is None else count)
        distances = np.linalg.norm(locations - first, axis=1)
        offsets, indices = self.tree.query(locations)
        return np.column_stack((distances, locations, self.points[indices], offsets, self.values[indices]))

    def save(self, path, data):
        np.savetxt(Path(path), data, delimiter=",", comments="", header=",".join(self.headers),
                   fmt="%.16g", encoding="utf-8")


def field_samples(source, case, index, component, quantity, angle=None):
    """Return samples in the same coordinate and phase convention as the active view."""
    if source.modal:
        mode = source.selected_mode(case, index)
        vector = component in ("E", "H")
        points, values = _samples(mode, component, "xyz" if vector else "", bloch=angle is not None)
        unit = "V/m" if component.startswith("E") else "A/m"
        axes = "xz" if source.xz_modal and source.dimension == 2 else "xyz"[:source.dimension]
        if source.periodic:
            component += " envelope" if angle is None else " physical"
    else:
        mesh = source.mesh_data(case)
        axes = mesh.axes
        points = mesh.coordinates
        cells = mesh.elements
        unit = "V/m" if component.endswith("E") else "A/m"
        if source.static:
            if component == "potential":
                return Samples(tuple(axes), points, case.potential, "Potential (V)")
            values = case.element_electric_field if component == "E" else case.element_displacement_field
            unit = "V/m" if component == "E" else "C/m²"
            return Samples(tuple(axes), mesh.cell_centers, np.linalg.norm(values, axis=1),
                           f"|{component}| ({unit})")
        if component == "Surface current":
            cells = case.current_facets
            values = case.surface_current
        elif source.antenna:
            values = case.electric_field if component.endswith("E") else case.magnetic_field
        elif source.scattering:
            field, symbol = component.lower().split()
            if case.dimension == 2:
                transverse = symbol == ("e" if case.polarization == "TE" else "h")
                if not transverse:
                    cells = None
                field += "_transverse" if transverse else ""
            elif symbol == "h":
                field += "_h"
            values = getattr(case, field)
        if cells is not None:
            if component == "Surface current":
                from ._mesh_display import face_points
                points = face_points(points, cells, mesh.metadata.get("geometry"), np.full((1, 3), 1/3))[:, 0]
            else:
                points = mesh.cell_centers
        values = np.asarray(values).reshape(len(points), -1)
        vector = True
    if angle is not None:
        values = values * np.exp(1j * np.deg2rad(angle))
    if vector:
        # Static arrows use full phasor magnitude. Phase playback colours the instantaneous norm.
        if angle is not None:
            values = values.imag if quantity == "imag" else values.real
        shown = np.linalg.norm(values, axis=1)
        label = f"|{component}|"
    else:
        transform = {"real": np.real, "imag": np.imag, "magnitude": np.abs, "phase": np.angle}[quantity]
        shown = transform(values[:, 0])
        unit = "rad" if quantity == "phase" else unit
        label = f"{quantity}({component})"
    if angle is not None:
        label += f" at {angle:g}°" if not vector else f" {quantity} at {angle:g}°"
    return Samples(tuple(axes), points, shown, f"{label} ({unit})")


def inspect_samples(parent, samples):
    """Create a modal inspector for a snapshot of the current field and phase."""
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
    from matplotlib.figure import Figure
    from PySide6.QtWidgets import (
        QDialog, QFileDialog, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox,
        QPushButton, QSpinBox, QVBoxLayout,
    )

    dialog = QDialog(parent)
    dialog.setWindowTitle("Probe and line cut")
    dialog.resize(690, 525)
    layout = QVBoxLayout(dialog)
    layout.addWidget(QLabel(f"{samples.label}   ·   Nearest recorded sample in metres"))
    grid = QGridLayout()
    layout.addLayout(grid)
    start, end = [], []
    for i, axis in enumerate(samples.axes):
        grid.addWidget(QLabel(f"{axis} (m)"), 0, i + 1)
        for row, (editors, bound) in enumerate(((start, np.min), (end, np.max)), 1):
            editor = QLineEdit(f"{bound(samples.points[:, i]):.10g}")
            editors.append(editor)
            grid.addWidget(editor, row, i + 1)
    grid.addWidget(QLabel("Start / probe"), 1, 0)
    grid.addWidget(QLabel("End"), 2, 0)
    actions = QHBoxLayout()
    layout.addLayout(actions)
    probe, plot, save = QPushButton("Probe start"), QPushButton("Plot line"), QPushButton("Save CSV…")
    size = QSpinBox()
    size.setRange(2, 10000)
    size.setValue(101)
    size.setSuffix(" points")
    for control in (probe, size, plot, save):
        actions.addWidget(control)
    figure = Figure(layout="constrained")
    axes = figure.subplots()
    canvas = FigureCanvasQTAgg(figure)
    layout.addWidget(canvas)
    message = QLabel()
    message.setWordWrap(True)
    layout.addWidget(message)
    data = None

    def invalidate():
        save.setEnabled(False)
        message.setText("Select Probe start or Plot line to update the values.")

    def draw(line):
        nonlocal data
        try:
            first = [float(edit.text()) for edit in start]
            last = [float(edit.text()) for edit in end] if line else None
            data = samples.profile(first, last, size.value())
        except ValueError as error:
            message.setText(str(error))
            save.setEnabled(False)
            return
        axes.clear()
        axes.set(xlabel="Distance along cut (m)", ylabel=samples.label)
        axes.plot(data[:, 0], data[:, -1], ".-" if line else "o", markersize=4 if line else 8)
        canvas.draw_idle()
        point = ", ".join(f"{v:.6g}" for v in data[0, 1 + len(start):-2])
        message.setText(f"Start value {data[0, -1]:.7g} at ({point}) m. "
                        f"Largest distance to a recorded sample {data[:, -2].max():.5g} m.")
        save.setEnabled(True)

    def export():
        path, _ = QFileDialog.getSaveFileName(dialog, "Save displayed samples", "profile.csv", "CSV (*.csv)")
        if path:
            try:
                samples.save(path, data)
            except OSError as error:
                QMessageBox.warning(dialog, "Cannot save profile", str(error))

    for editor in start + end:
        editor.textChanged.connect(invalidate)
    size.valueChanged.connect(invalidate)
    probe.clicked.connect(lambda: draw(False))
    plot.clicked.connect(lambda: draw(True))
    save.clicked.connect(export)
    draw(True)
    dialog.exec()
    dialog.deleteLater()
