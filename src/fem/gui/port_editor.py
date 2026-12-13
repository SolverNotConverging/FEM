"""Coordinate and face-based placement for antenna feeds."""

from PySide6 import QtWidgets as W
from PySide6.QtCore import QSignalBlocker, Signal

from fem import shapes
from . import project as model
from .editors import Editor, RANGES, unused

_CIRCLE = ("u", "v", "radius")


def _millimetres(bounds):
    return tuple(f"{v * 1000:.12g}" for v in bounds)


def _inscribed_circle(bounds):
    u0, u1, v0, v1 = bounds
    return _millimetres(((u0 + u1) / 2, (v0 + v1) / 2, min(u1 - u0, v1 - v0) / 2))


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
        boxes = []
        self.cylinders = {}
        self.terminals = {}
        for f in project.features:
            if f.name not in resolved.roots or (f.material in metals) != self.lumped:
                continue
            shape = resolved.shapes[f.name]
            cap = model.gap_circle(shape) if self.lumped else model.port_circle(shape)
            if cap:
                self.cylinders[f.name] = cap
                self.terminals[f.name] = cap[0]
            elif axes := model.port_axes(shape):
                boxes.append(f.name)
                self.terminals[f.name] = axes
        candidates = [*boxes, *self.cylinders]
        method = "Between faces" if self.lumped else "Block face"
        if self.cylinders and not self.lumped:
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
        if self.cylinders and not self.lumped:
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
                "Face placement needs two conductors with parallel rectangular or circular faces."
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
                    for n in candidates
                    if n != lower and set(self.terminals[lower]) & set(self.terminals[n])
                ),
                "",
            )
            if other and not (old and old.solid):
                common = set(self.terminals[lower]) & set(self.terminals[other])
                # The selected conductor might be the upper terminal.
                if len(common) == 1:
                    normal = next(iter(common))
                    i = 2 * "xyz".index(normal)
                    if resolved.shapes[other].bounds[i + 1] < resolved.shapes[lower].bounds[i]:
                        lower, other = other, lower
                        self.solid.setCurrentText(lower)
                    if (
                        not old
                        and len(candidates) == 2
                        and self.cylinders
                        and resolved.shapes[lower].bounds[i + 1] < resolved.shapes[other].bounds[i]
                    ):
                        axis = normal
                        self.placement.setCurrentIndex(1)
            self.other = self.combo(
                "other", "Upper", candidates, old.other if old and old.other else other
            )
        signs = "+" if self.lumped else "-+"
        sides = [a + sign for a in "xyz" for sign in signs]
        face = old.face if old and old.face else axis + signs[0]
        cap = self.cylinders.get(self.solid.currentText())
        if cap and not self.lumped:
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
            circle = self._gap_fields(old, axis)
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
            self.solid.currentTextChanged.connect(self._solid_changed)
        self.circle = [
            self.text(key, label, value)
            for key, label, value in zip(
                _CIRCLE, ("U centre (mm)", "V centre (mm)", "Radius (mm)"), circle, strict=True
            )
        ]
        self.shape.currentIndexChanged.connect(self._placement)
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
            self.solid.currentTextChanged.connect(self._terminal_changed)
            self.other.currentTextChanged.connect(self._terminal_changed)
            self.fit.currentIndexChanged.connect(self._placement)
            self._terminal_changed()
        else:
            self.port_type.currentTextChanged.connect(self._type_changed)
            self._type_changed()
        if old:
            self.display(resolved, old)

    def _gap_fields(self, old, axis):
        """Keep the six box coordinates separate from the two axial cylinder limits."""
        cylinder = old is not None and old.shape == "Circle"
        bounds = ("-1", "1", "-1", "1", "0", "1")
        circle = ("0", "0", "1")
        k = 2 * "xyz".index(axis)
        if old:
            bounds = (
                _millimetres(self.resolved.gaps[old.name]) if old.solid or cylinder else old.gap
            )
            if cylinder:
                circle = old.aperture or _millimetres(self.resolved.circles[old.name])
            else:
                box = self.resolved.gaps[old.name]
                circle = _inscribed_circle(box[:k] + box[k + 2 :])
        shape = "Cylinder" if cylinder else "Rectangle"
        self.shape = self.combo("shape", "Gap shape", ("Rectangle", "Cylinder"), shape)
        custom = cylinder and bool(old.aperture)
        self.fit = self.combo(
            "fit", "Fit to ends", ("Automatic", "Custom"), "Custom" if custom else "Automatic"
        )
        self.grid = self.coordinates(RANGES, bounds)
        spans = old.aperture if old and old.solid and not cylinder else bounds[:k] + bounds[k + 2 :]
        self.transverse = W.QGridLayout()
        self.form.addRow(self.transverse)
        self.coord_labels = []
        for i, value in enumerate(spans):
            label = W.QLabel()
            self.coord_labels.append(label)
            self.transverse.addWidget(label, i // 2 * 2, i % 2)
            self.transverse.addWidget(self.text(f"span{i}", None, value), i // 2 * 2 + 1, i % 2)
        limits = old.gap if cylinder and not old.solid else bounds[k : k + 2]
        self.axial = (
            self.text("start", "Min (mm)", limits[0]),
            self.text("stop", "Max (mm)", limits[1]),
        )
        self._axial_defaults = None if old and not old.solid else (axis, *limits)
        self._circle_defaults = None if custom else circle
        return circle

    def _round_end(self):
        return self.read("solid") in self.cylinders or self.read("other") in self.cylinders

    def _seed_circle(self, circle):
        """Offer an initial footprint without replacing user-entered expressions."""
        if tuple(self.read(key) for key in _CIRCLE) == self._circle_defaults:
            for field, value in zip(self.circle, circle, strict=True):
                with QSignalBlocker(field):
                    field.setText(value)
            self._circle_defaults = circle

    def _gap_placement(self, linked, axis):
        round_link = linked and self._round_end()
        self.shape.model().item(0).setEnabled(not round_link)
        if round_link:
            with QSignalBlocker(self.shape):
                self.shape.setCurrentText("Cylinder")
        cylinder = self.read("shape") == "Cylinder"
        automatic = round_link and self.read("fit") == "Automatic"
        self.form.setRowVisible(self.fit, round_link)
        self.form.setRowVisible(self.grid, not linked and not cylinder)
        self.form.setRowVisible(self.transverse, linked and not cylinder)
        for field in self.circle:
            self.form.setRowVisible(field, cylinder and not automatic)
        for field, side in zip(self.axial, ("min", "max"), strict=True):
            self.form.setRowVisible(field, cylinder and not linked)
            self.form.labelForField(field).setText(f"{axis.upper()} {side} (mm)")
        if not axis:
            return "Choose two conductors with parallel faces."
        if not linked:
            return (
                "Set both ends along the gap axis, the transverse centre and the radius."
                if cylinder
                else "Enter the gap bounds in mm. Both ends must touch conductors."
            )
        if not cylinder:
            return "Set transverse bounds in mm. The gap follows the two facing conductors."
        lower, upper = (self.resolved.shapes[self.read(key)] for key in ("solid", "other"))
        k = 2 * "xyz".index(axis)
        limits = lower.bounds[k + 1], upper.bounds[k]
        if limits[0] >= limits[1]:
            return "Choose lower and upper faces separated by a positive gap."
        # Seed the manual gap from the faces unless it already has custom coordinates.
        if (self.read("axis"), self.read("start"), self.read("stop")) == self._axial_defaults:
            values = _millimetres(limits)
            with QSignalBlocker(self.axis):
                self.axis.setCurrentText(axis)
            for field, value in zip(self.axial, values, strict=True):
                with QSignalBlocker(field):
                    field.setText(value)
            self._axial_defaults = (axis, *values)
        if not automatic:
            return "The gap follows both faces. Set a circle that fits on both conductors."
        try:
            circle = _millimetres(model.automatic_gap_circle(lower, upper))
        except ValueError as exc:
            return f"{exc} Choose Custom to enter a centre and radius."
        self._seed_circle(circle)
        u, v, radius = circle
        return f"Centre ({u}, {v}) mm · Radius {radius} mm. The fit follows the conductor ends."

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
        """Sheet faces and cylindrical end caps have one possible gap axis."""
        lower = self.terminals.get(self.read("solid"), "")
        upper = self.terminals.get(self.read("other"), "")
        current = self.read("face")
        with QSignalBlocker(self.face):
            self.face.clear()
            if self.read("solid") != self.read("other"):
                self.face.addItems([a + "+" for a in lower if a in upper])
            self.face.setCurrentText(current)
        self._placement()

    def _placement(self):
        linked = not self.microstrip and self.placement.currentIndex() == 1
        if self.cylinders and not self.lumped:
            self.form.setRowVisible(self.link_hint, not linked and not self.microstrip)
        for field in (self.solid, self.face, self.other):
            if field is not None:
                self.form.setRowVisible(field, linked)
        self.form.setRowVisible(self.axis, not linked)
        axis = self.read("face")[:1] if linked else self.read("axis")
        if self.lumped:
            self.geometry_info.setText(self._gap_placement(linked, axis))
        else:
            circular = not self.microstrip and self.read("shape") == "Circle"
            self.form.setRowVisible(self.grid, not linked and not circular)
            self.form.setRowVisible(self.position, not linked)
            self.form.setRowVisible(self.shape, not linked and not self.microstrip)
            for field in self.circle:
                self.form.setRowVisible(field, not linked and circular)
            self.geometry_info.setText(
                "The plane and aperture follow the selected end face."
                if linked
                else "Set the plane coordinate, centre and radius."
                if circular
                else "The rectangle defines a numerical mode calculation plane."
                if self.microstrip
                else "Set the plane coordinate and aperture limits."
            )
        if not axis:
            return
        transverse = "xyz".replace(axis, "")
        for a, field in zip(transverse.upper(), self.circle[:2], strict=True):
            self.form.labelForField(field).setText(f"{a} centre (mm)")
        for i, label in enumerate(self.coord_labels):
            side = "max" if i % 2 else "min"
            label.setText(f"{transverse[i // 2].upper()} {side} (mm)")

    def _picking(self, enabled):
        self._first = None
        if enabled:
            self.pick.setText("Cancel picking")
            self.geometry_info.setText(
                "Pick opposing conductor faces or circular ends. Sheets can be picked from either side."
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
        if (
            self.solid.findText(name) < 0
            or len(face) != 2
            or face[0] not in "xyz"
            or face[1] not in "+-"
        ):
            if self.lumped:
                raise ValueError("Choose a rectangular or circular conductor face.")
            raise ValueError("Choose a rectangular face or a circular end of an eligible solid.")
        if name in self.cylinders and face[0] != self.cylinders[name][0]:
            raise ValueError("Choose a circular face along its normal.")
        if self.lumped:
            if face[0] not in self.terminals[name]:
                raise ValueError("Pick the sheet along its normal.")
            if not self._first:
                self._first = name, face
                self.geometry_info.setText(f"Selected {name} {face}. Pick the opposing face.")
                return False
            first, side = self._first
            first_sheet = isinstance(self.resolved.shapes[first], shapes.Sheet)
            second_sheet = isinstance(self.resolved.shapes[name], shapes.Sheet)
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
            if lower not in self.cylinders and upper not in self.cylinders:
                self._seed_circle(_inscribed_circle(spans))
            with QSignalBlocker(self.other), QSignalBlocker(self.solid):
                self.other.setCurrentText(upper)
                self.solid.setCurrentText(lower)
            self._terminal_changed()
            self._first = None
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
            if port.shape == "Circle":
                u, v, r = _millimetres(resolved.circles[port.name])
                text += f"\nCentre ({u}, {v}) mm · Radius {r} mm"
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
            raise ValueError("Choose two conductors with parallel faces.")
        common = dict(
            name=read("name"),
            axis=face[0] if linked else read("axis"),
            amplitude=read("amplitude"),
            phase=read("phase"),
            solid=read("solid") if linked else "",
            face=face,
        )
        if self.lumped:
            cylinder = read("shape") == "Cylinder"
            if cylinder:
                automatic = linked and self._round_end() and read("fit") == "Automatic"
                aperture = () if automatic else tuple(read(key) for key in _CIRCLE)
                gap = (read("start"), read("stop"))
            else:
                aperture = tuple(read(f"span{i}") for i in range(4)) if linked else ()
                gap = self.values()
            return model.Port(
                **common,
                kind="Lumped",
                impedance=read("impedance"),
                shape="Circle" if cylinder else "Rectangle",
                gap=() if linked else gap,
                other=read("other") if linked else "",
                aperture=aperture,
            )
        shape = "Rectangle" if self.microstrip else read("shape")
        if linked:
            shape = "Circle" if read("solid") in self.cylinders else "Rectangle"
            aperture = ()
        elif shape == "Circle":
            aperture = tuple(read(k) for k in _CIRCLE)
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
