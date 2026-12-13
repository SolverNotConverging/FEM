"""Coordinate and face-based placement for antenna feeds."""

from PySide6 import QtWidgets as W
from PySide6.QtCore import QSignalBlocker, Signal

from . import project as model
from .editors import Editor, RANGES, unused


def _millimetres(bounds):
    return tuple(f"{v * 1000:.12g}" for v in bounds)


class PortEditor(Editor):
    pick_requested = Signal(bool)
    modes_requested = Signal()

    def __init__(self, parent, project, resolved, index, kind, selected, preview):
        old = project.ports[index] if index is not None else None
        self.lumped = (old.kind if old else kind) == "Lumped"
        super().__init__(parent, "Lumped port" if self.lumped else "Waveguide port", preview)
        self.index = index
        self.resolved = resolved
        self._first = None
        names = (p.name for p in project.ports)
        name = old.name if old else unused("Feed" if self.lumped else "Port", names)
        self.text("name", "Name", name)
        if not self.lumped:
            microstrip = old.microstrip if old else kind == "Microstrip"
            self.port_type = self.combo(
                "type",
                "Port type",
                ("Waveguide", "Microstrip"),
                "Microstrip" if microstrip else "Waveguide",
            )
            self._guide_options = None
            self.frequency = W.QLineEdit(project.settings.sweep_stop or project.settings.frequency)
            self.frequency.setToolTip("Frequency used only for this port mode preview, in GHz.")
            self.form.addRow("Preview (GHz)", self.frequency)
            self.calculate = W.QPushButton("Calculate port modes")
            self.calculate.setToolTip(
                "Solve the port cross-section without a driven 3D simulation."
            )
            self.calculate.clicked.connect(self.modes_requested)
            self.form.addRow(self.calculate)

        self.section("Placement")
        if not self.lumped:
            self.strip_hint = self.hint(
                "Place a rectangular section at the board edge. Align one edge with ground "
                "and include the strip, substrate and air above the strip."
            )
        metals = set(model.conductor_names(project))
        boxes = [
            f.name
            for f in project.features
            if f.name in resolved.roots
            and model.port_box(resolved.shapes[f.name])
            and (f.material in metals) == self.lumped
        ]
        self.cylinders = {}
        self.terminals = {}
        if self.lumped:
            self.terminals = {name: model.port_axes(resolved.shapes[name]) for name in boxes}
        else:
            for f in project.features:
                if f.name in resolved.roots and f.material not in metals:
                    cap = model.port_circle(resolved.shapes[f.name])
                    if cap is not None:
                        self.cylinders[f.name] = cap
        candidates = [*boxes, *self.cylinders]
        method = "Between faces" if self.lumped else "Block face"
        if self.cylinders:
            method = "Solid face" if boxes else "Cylinder end"
        targets = ("Coordinates", method)
        sole_bore = not boxes and len(self.cylinders) == 1
        linked = (
            bool(old.solid) if old else (selected in candidates or sole_bore) and not self.lumped
        )
        self.placement = self.combo("placement", "Method", targets, targets[1 if linked else 0])
        self.pick = W.QPushButton("Pick two faces" if self.lumped else "Pick face")
        self.pick.setCheckable(True)
        self.pick.toggled.connect(self._picking)
        self.form.addRow(self.pick)
        if self.cylinders:
            self.link_hint = self.hint(
                f"For a circular guide, choose {method} and select the inner cylinder. "
                "The aperture follows its end face."
            )
        eligible = bool(candidates)
        if self.lumped:
            eligible = any(
                sum(axis in axes for axes in self.terminals.values()) >= 2 for axis in "xyz"
            )
        self.pick.setEnabled(eligible)
        self.placement.model().item(1).setEnabled(eligible)
        self.face_hint = None
        if not eligible:
            self.face_hint = self.hint(
                "Choose two conductors with parallel rectangular faces. "
                "Blocks, rectangular layers and rectangular sheets are supported."
                if self.lumped
                else "Face placement needs a dielectric or vacuum block or cylinder."
            )
        solid = old.solid if old and old.solid else selected
        self.solid = self.combo("solid", "Lower" if self.lumped else "Solid", candidates, solid)
        self.other = None
        axis = old.axis if old else "z"
        if self.lumped:
            lower = self.read("solid")
            other = next(
                (
                    n
                    for n in boxes
                    if n != lower and set(self.terminals[lower]) & set(self.terminals[n])
                ),
                "",
            )
            if other and not old:
                common = set(self.terminals[lower]) & set(self.terminals[other])
                # Preselect the actual lower terminal even if the user started
                # from the upper sheet. A sheet pair has a unique gap axis.
                if len(common) == 1:
                    i = 2 * "xyz".index(next(iter(common)))
                    if resolved.shapes[other].bounds[i + 1] < resolved.shapes[lower].bounds[i]:
                        self.solid.setCurrentText(other)
                        other = lower
            self.other = self.combo(
                "other", "Upper", boxes, old.other if old and old.other else other
            )
        signs = "+" if self.lumped else "-+"
        sides = [a + sign for a in "xyz" for sign in signs]
        face = old.face if old and old.face else axis + signs[0]
        cap = self.cylinders.get(self.solid.currentText())
        if cap:
            normal = cap[0]
            sides = [normal + "-", normal + "+"]
            if not old:
                # Place a second port on the other end by default.
                used = {p.face for p in project.ports if p.solid == self.solid.currentText()}
                face = next((side for side in sides if side not in used), sides[0])
                axis = normal
            elif not old.solid:
                limits = resolved.shapes[self.solid.currentText()].bounds
                k = 2 * "xyz".index(normal)
                pos = resolved.ports[name][0]
                face = sides[int(abs(pos - limits[k + 1]) < abs(pos - limits[k]))]
        self.face = self.combo("face", "Lower face" if self.lumped else "Face", sides, face)
        self.axis = self.combo("axis", "Direction" if self.lumped else "Normal", "xyz", axis)
        self.position = None
        if self.lumped:
            self.solid.currentTextChanged.connect(self._terminal_changed)
            self.other.currentTextChanged.connect(self._terminal_changed)
            bounds = ("-1", "1", "-1", "1", "0", "1")
            if old:
                bounds = _millimetres(resolved.gaps[name]) if old.solid else old.gap
            self.grid = self.coordinates(RANGES, bounds)
            transverse = tuple(v for i, v in enumerate(bounds) if "xyz"[i // 2] != axis)
            self.transverse = W.QGridLayout()
            self.form.addRow(self.transverse)
            self.coord_labels = []
            for i, value in enumerate(old.aperture if old and old.solid else transverse):
                label = W.QLabel()
                self.coord_labels.append(label)
                self.transverse.addWidget(label, i // 2 * 2, i % 2)
                self.transverse.addWidget(self.text(f"span{i}", None, value), i // 2 * 2 + 1, i % 2)
        else:
            position, bounds = "0", ("-10", "10", "-4", "4")
            circle = ("0", "0", "5")
            if cap:
                circle = _millimetres((*cap[1], cap[2]))
                position = _millimetres(resolved.shapes[self.read("solid")].bounds)[
                    2 * "xyz".index(cap[0]) + int(face.endswith("+"))
                ]
            if old and old.solid:
                pos, aperture, _ = resolved.ports[name]
                position, bounds = f"{pos * 1000:.12g}", _millimetres(aperture)
            elif old and old.shape == "Circle":
                position, circle = old.position, old.aperture
            elif old:
                position, bounds = old.position, old.aperture
            circular = name in resolved.circles if old else cap is not None
            shape = "Circle" if circular else "Rectangle"
            self.shape = self.combo("shape", "Aperture", ("Rectangle", "Circle"), shape)
            self.position = self.text("position", "Position (mm)", position)
            self.grid = self.coordinates(RANGES[:4], bounds)
            self.circle = [
                self.text(key, label, value)
                for key, label, value in zip(
                    ("u", "v", "radius"),
                    ("U centre (mm)", "V centre (mm)", "Radius (mm)"),
                    circle,
                    strict=True,
                )
            ]
            self.shape.currentIndexChanged.connect(self._placement)
            self.solid.currentTextChanged.connect(self._solid_changed)
        self.geometry_info = self.hint("")
        self.section("Excitation")
        if self.lumped:
            self.text("impedance", "Reference (Ω)", old.impedance if old else "50")
        else:
            self.combo(
                "mode",
                "Mode",
                [str(i) for i in range(1, project.settings.modes + 1)],
                old.mode if old else 1,
            )
            self.hint("Set the number of modes per port in Physics settings.")
        self.text("amplitude", "Amplitude (√W)", old.amplitude if old else "1")
        self.text("phase", "Phase (°)", old.phase if old else "0")
        self.hint("Use zero amplitude for a passive port.")
        self.placement.currentIndexChanged.connect(self._placement)
        self.face.currentIndexChanged.connect(self._placement)
        self.axis.currentIndexChanged.connect(self._placement)
        if self.lumped:
            self._terminal_changed()
        else:
            self.port_type.currentTextChanged.connect(self._type_changed)
            self._type_changed()
        if old:
            self.display(resolved, old)

    @property
    def microstrip(self):
        return not self.lumped and self.read("type") == "Microstrip"

    def _type_changed(self):
        """A microstrip section is defined by coordinates, independent of solid faces."""
        with QSignalBlocker(self.placement), QSignalBlocker(self.shape):
            if self.microstrip:
                self._guide_options = self.placement.currentIndex(), self.read("shape")
                self.placement.setCurrentIndex(0)
                self.shape.setCurrentText("Rectangle")
            elif self._guide_options is not None:
                index, shape = self._guide_options
                self.placement.setCurrentIndex(index)
                self.shape.setCurrentText(shape)
                self._guide_options = None
        if self.microstrip:
            self.pick.setChecked(False)
        for field in (self.placement, self.pick, self.face_hint):
            if field is not None:
                self.form.setRowVisible(field, not self.microstrip)
        self.form.setRowVisible(self.strip_hint, self.microstrip)
        self._placement()

    def _solid_changed(self, name):
        cap = self.cylinders.get(name)
        axes = cap[0] if cap else "xyz"
        current = self.read("face")
        with QSignalBlocker(self.face):
            self.face.clear()
            self.face.addItems([a + sign for a in axes for sign in "-+"])
            self.face.setCurrentText(current)
        self._placement()

    def _terminal_changed(self):
        """A rectangular sheet has one normal, even when paired with a solid."""
        lower = self.terminals.get(self.read("solid"), "")
        upper = self.terminals.get(self.read("other"), "")
        current = self.read("face")
        with QSignalBlocker(self.face):
            self.face.clear()
            self.face.addItems([a + "+" for a in lower if a in upper])
            self.face.setCurrentText(current)
        self._placement()

    def _placement(self):
        linked = not self.microstrip and self.placement.currentIndex() == 1
        if self.cylinders:
            self.form.setRowVisible(self.link_hint, not linked and not self.microstrip)
        for field in (self.solid, self.face, self.other):
            if field is not None:
                self.form.setRowVisible(field, linked)
        self.form.setRowVisible(self.axis, not linked)
        circular = not self.lumped and not self.microstrip and self.read("shape") == "Circle"
        self.form.setRowVisible(self.grid, not linked and not circular)
        if self.position is not None:
            self.form.setRowVisible(self.position, not linked)
        if self.lumped:
            self.form.setRowVisible(self.transverse, linked)
        axis = self.read("face")[:1] if linked else self.read("axis")
        if not axis:
            self.geometry_info.setText("Choose conductors with parallel rectangular faces.")
            return
        transverse = "xyz".replace(axis, "")
        if not self.lumped:
            self.form.setRowVisible(self.shape, not linked and not self.microstrip)
            for field in self.circle:
                self.form.setRowVisible(field, not linked and circular)
            for a, field in zip(transverse.upper(), self.circle[:2], strict=True):
                self.form.labelForField(field).setText(f"{a} centre (mm)")
        for i, label in enumerate(self.coord_labels):
            side = "max" if i % 2 else "min"
            label.setText(f"{transverse[i // 2].upper()} {side} (mm)")
        self.geometry_info.setText(
            "Set transverse bounds in mm. The gap follows the two facing conductors."
            if self.lumped and linked
            else "Enter the gap bounds in mm. Both ends must touch conductors."
            if self.lumped
            else "The plane and aperture follow the selected end face."
            if linked
            else "Set the plane coordinate, centre and radius."
            if circular
            else "The rectangle defines a numerical mode calculation plane."
            if self.microstrip
            else "Set the plane coordinate and aperture limits."
        )

    def _picking(self, enabled):
        self._first = None
        if enabled:
            self.pick.setText("Cancel picking")
            self.geometry_info.setText(
                "Click two opposing conductor faces. A rectangular sheet can be picked from either side."
                if self.lumped
                else "Click a rectangular face or a circular end of the guide filling."
            )
        else:
            self.pick.setText("Pick two faces" if self.lumped else "Pick face")
            self._placement()
        self.pick_requested.emit(enabled)

    def accept_face(self, name, face):
        if self.microstrip:
            raise ValueError(
                "Set microstrip placement with the plane coordinate and aperture limits."
            )
        if self.solid.findText(name) < 0 or len(face) != 2 or face[0] not in "xyz":
            if self.lumped:
                raise ValueError("Choose a rectangular conductor face or a rectangular sheet.")
            raise ValueError("Choose a rectangular face or a circular end of an eligible solid.")
        if name in self.cylinders and face[0] != self.cylinders[name][0]:
            raise ValueError("Choose the flat end of the cylinder.")
        if self.lumped:
            if face[0] not in self.terminals[name]:
                raise ValueError("Pick the sheet along its normal.")
            if not self._first:
                self._first = name, face
                self.geometry_info.setText(f"Selected {name} {face}. Pick the opposing face.")
                return False
            first, side = self._first
            first_sheet = len(self.terminals[first]) == 1
            second_sheet = len(self.terminals[name]) == 1
            if (
                first == name
                or side[0] != face[0]
                or (not (first_sheet or second_sheet) and side[1] == face[1])
            ):
                raise ValueError("Select a different conductor with the opposing normal.")
            axis = "xyz".index(face[0])
            # A sheet is a single geometric face. Whichever side was visible
            # during picking, the terminal must face into the chosen gap.
            if first_sheet and second_sheet:
                first_below = (
                    self.resolved.shapes[first].position < self.resolved.shapes[name].position
                )
            else:
                first_below = face[1] == "-" if first_sheet else side[1] == "+"
            lower, upper = (first, name) if first_below else (name, first)
            a, b = (self.resolved.shapes[n].bounds for n in (lower, upper))
            if a[2 * axis + 1] >= b[2 * axis]:
                raise ValueError("Choose two faces separated by a positive gap.")
            spans = []
            # Retain the original feed footprint (including named parameters)
            # if it already fits both selected terminals.
            try:
                existing = [
                    model.resolve_expression(self.read(f"span{i}"), self.resolved.parameters) * 1e-3
                    for i in range(4)
                ]
            except ValueError:
                existing = []
            fits = bool(existing) and face[0] == self.read("face")[:1]
            for i in range(3):
                if i == axis:
                    continue
                lo, hi = max(a[2 * i], b[2 * i]), min(a[2 * i + 1], b[2 * i + 1])
                if lo >= hi:
                    raise ValueError("The two conductor faces do not overlap.")
                if fits:
                    left, right = existing[len(spans) : len(spans) + 2]
                    fits = lo <= left < right <= hi
                centre, radius = (lo + hi) / 2, min((hi - lo) / 4, 1e-3)
                spans.extend((centre - radius, centre + radius))
            if not fits:
                for i, value in enumerate(_millimetres(spans)):
                    self.fields[f"span{i}"].setText(value)
            self.other.setCurrentText(upper)
            name, face = lower, face[0] + "+"
        self.solid.setCurrentText(name)
        self.face.setCurrentText(face)
        self.placement.setCurrentIndex(1)
        self.pick.setChecked(False)
        self.changed.emit()
        return True

    def display(self, resolved, port):
        if self.lumped:
            k = 2 * "xyz".index(port.axis)
            lo, hi = _millimetres(resolved.gaps[port.name][k : k + 2])
            text = f"Gap along {port.axis}   ·   {lo} to {hi} mm"
        elif port.name in resolved.circles:
            pos = resolved.ports[port.name][0]
            u, v, r = _millimetres(resolved.circles[port.name])
            text = f"{port.axis} = {pos * 1000:.6g} mm   ·   Radius {r} mm\nCentre ({u}, {v}) mm"
        else:
            pos, (a, b, c, d), _ = resolved.ports[port.name]
            text = f"{port.axis} = {pos * 1000:.6g} mm   ·   {(b - a) * 1000:.6g} × {(d - c) * 1000:.6g} mm"
        self.geometry_info.setText(text)

    def make(self):
        read = self.read
        linked = not self.microstrip and self.placement.currentIndex() == 1
        face = read("face") if linked else ""
        if linked and not face:
            raise ValueError("Choose conductors with parallel rectangular faces.")
        common = dict(
            name=read("name"),
            axis=face[0] if linked else read("axis"),
            amplitude=read("amplitude"),
            phase=read("phase"),
            solid=read("solid") if linked else "",
            face=face,
        )
        if self.lumped:
            return model.Port(
                **common,
                kind="Lumped",
                impedance=read("impedance"),
                gap=() if linked else self.values(),
                other=read("other") if linked else "",
                aperture=tuple(read(f"span{i}") for i in range(4)) if linked else (),
            )
        shape = "Rectangle" if self.microstrip else read("shape")
        if linked:
            shape = "Circle" if read("solid") in self.cylinders else "Rectangle"
            aperture = ()
        elif shape == "Circle":
            aperture = tuple(read(k) for k in ("u", "v", "radius"))
        else:
            aperture = self.values()
        return model.Port(
            **common,
            position="" if linked else read("position"),
            aperture=aperture,
            shape=shape,
            microstrip=self.microstrip,
            mode=int(read("mode")),
        )
