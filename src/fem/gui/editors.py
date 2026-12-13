"""Model Builder settings. Edits stay separate from the committed project until built."""

from dataclasses import replace
import re

from PySide6 import QtWidgets as W
from PySide6.QtCore import Qt, Signal

from fem import shapes

from ._backend_picker import configure_backend
from .project import (
    Feature,
    Material,
    Parameter,
    conductor_names,
    material_names,
    resolve_expression,
)

BOOLEANS = ("Unite", "Subtract", "Intersect")
TRANSFORMS = ("Translate", "Rotate")
PRIMITIVES = ("Block", "Cylinder", "Sphere")
RANGES = ("X min", "X max", "Y min", "Y max", "Z min", "Z max")
FIELDS = {
    "Block": ("Width", "Depth", "Height", "x", "y", "z"),
    "Brick": RANGES,
    "Cylinder": ("X centre", "Y centre", "Radius", "Z min", "Z max"),
    "Sphere": ("X centre", "Y centre", "Z centre", "Radius"),
    "Translate": ("ΔX", "ΔY", "ΔZ"),
    "Rotate": ("Angle about global Z (°)",),
}


def default_values(kind, domain, placement=""):
    spans = [(a * 1000, b * 1000) for a, b in zip(domain[::2], domain[1::2], strict=True)]
    centres = [(a + b) / 2 for a, b in spans]
    radii = [(b - a) / 6 for a, b in spans]
    limits = [c + s * r for c, r in zip(centres, radii, strict=True) for s in (-1, 1)]
    values = {
        "Block": [*(2 * r for r in radii), *centres],
        "Brick": limits,
        "Cylinder": (
            [min(radii[:2]) / 2, 2 * radii[2], *centres[:2], limits[4]]
            if placement == "Base"
            else [*centres[:2], min(radii[:2]) / 2, *limits[4:]]
        ),
        "Sphere": [*centres, min(radii) / 2],
        "Translate": [radii[0], 0, 0],
        "Rotate": [90],
    }
    return tuple(f"{v:.9g}" for v in values.get(kind, ()))


def reference_point(feature, resolved):
    """Position handle for an object in solver coordinates."""
    if feature.placement:
        xyz = feature.values[-3:]
    elif feature.kind == "Sphere":
        xyz = feature.values[:3]
    elif feature.kind == "Brick":
        xyz = feature.values[::2]
    elif feature.kind == "Cylinder":
        xyz = (*feature.values[:2], feature.values[3])
    else:
        return None
    return tuple(resolve_expression(value, resolved.parameters) * 1e-3 for value in xyz)


def unused(stem, names):
    names = set(names)
    i = 1
    while f"{stem}{i}" in names:
        i += 1
    return f"{stem}{i}"


def update_item(project, group, index, item):
    """Rename references together with their definition in a single undo step."""
    items = list(getattr(project, group))
    if index is None:
        return replace(project, **{group: (*items, item)})
    old = items[index].name
    items[index] = item
    p = replace(project, **{group: tuple(items)})
    if item.name == old:
        return p

    def renamed(name):
        return item.name if name == old else name

    if group == "planes":
        return replace(p, profiles=tuple(replace(s, plane=renamed(s.plane)) for s in p.profiles))
    if group == "profiles":
        return replace(
            p, features=tuple(replace(f, profile=renamed(f.profile)) for f in p.features)
        )
    if group == "features":
        return replace(
            p,
            features=tuple(
                replace(f, inputs=tuple(map(renamed, f.inputs)), support=renamed(f.support))
                for f in p.features
            ),
            boundaries=tuple(replace(b, solid=renamed(b.solid)) for b in p.boundaries),
            ports=tuple(
                replace(port, solid=renamed(port.solid), other=renamed(port.other))
                for port in p.ports
            ),
        )
    if group == "materials":
        return replace(
            p,
            profiles=tuple(replace(s, material=renamed(s.material)) for s in p.profiles),
            boundaries=tuple(replace(b, material=renamed(b.material)) for b in p.boundaries),
            features=tuple(
                replace(f, material=item.name) if f.material == old else f for f in p.features
            ),
        )
    if group != "parameters":
        return p
    pattern = re.compile(r"\b" + re.escape(old) + r"\b")

    def sub(s):
        return pattern.sub(lambda _: item.name, s)

    return replace(
        p,
        domain=tuple(map(sub, p.domain)),
        parameters=tuple(replace(x, expression=sub(x.expression)) for x in p.parameters),
        planes=tuple(replace(pl, offset=sub(pl.offset)) for pl in p.planes),
        profiles=tuple(replace(s, values=tuple(map(sub, s.values))) for s in p.profiles),
        materials=tuple(
            replace(
                m,
                epsilon=sub(m.epsilon),
                loss_tangent=sub(m.loss_tangent),
                mu=sub(m.mu),
                conductivity=sub(m.conductivity),
                resistance=sub(m.resistance),
                reactance=sub(m.reactance),
            )
            for m in p.materials
        ),
        features=tuple(replace(f, values=tuple(map(sub, f.values))) for f in p.features),
        ports=tuple(
            replace(
                port,
                position=sub(port.position),
                aperture=tuple(map(sub, port.aperture)),
                amplitude=sub(port.amplitude),
                gap=tuple(map(sub, port.gap)),
                impedance=sub(port.impedance),
                phase=sub(port.phase),
            )
            for port in p.ports
        ),
        settings=replace(
            p.settings,
            frequency=sub(p.settings.frequency),
            sweep_stop=sub(p.settings.sweep_stop),
            pml_thickness=sub(p.settings.pml_thickness),
            pml_distance=sub(p.settings.pml_distance),
            size=p.settings.size
            if p.settings.size.startswith("Physics:")
            else sub(p.settings.size),
        ),
    )


class Editor(W.QFrame):
    cancelled = Signal()
    changed = Signal()

    def __init__(self, parent, title, preview=None):
        super().__init__(parent)
        self.setObjectName("panel")
        self.fields = {}
        self.preview = preview
        self.layout_box = W.QVBoxLayout(self)
        self.layout_box.setSpacing(8)
        self.layout_box.setContentsMargins(12, 12, 12, 12)
        label = W.QLabel(title)
        label.setObjectName("editorTitle")
        self.layout_box.addWidget(label)
        buttons = W.QHBoxLayout()
        self.apply = W.QPushButton("Apply")
        self.apply.setObjectName("primary")
        self.apply.clicked.connect(lambda: self.submit(False))
        buttons.addWidget(self.apply)
        if preview:
            show = W.QPushButton("Preview")
            show.clicked.connect(lambda: self.submit(True))
            buttons.addWidget(show)
        cancel = W.QPushButton("Cancel")
        cancel.clicked.connect(self.cancelled)
        buttons.addWidget(cancel)
        self.layout_box.addLayout(buttons)
        self.form = W.QFormLayout()
        self.form.setSpacing(6)
        self.form.setRowWrapPolicy(W.QFormLayout.RowWrapPolicy.WrapLongRows)
        self.form.setFieldGrowthPolicy(W.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.layout_box.addLayout(self.form)
        self.error = W.QLabel()
        self.error.setObjectName("error")
        self.error.setTextFormat(Qt.TextFormat.PlainText)
        self.error.setWordWrap(True)
        self.error.hide()
        self.layout_box.addWidget(self.error)
        self.layout_box.addStretch()

    def watch(self):
        for field in self.fields.values():
            if isinstance(field, W.QComboBox):
                field.currentTextChanged.connect(self.changed)
            else:
                field.textChanged.connect(self.changed)

    def section(self, title):
        heading = W.QLabel(title)
        heading.setObjectName("sectionTitle")
        self.form.addRow(heading)

    def submit(self, preview):
        try:
            candidate = self.make()
            if preview:
                self.preview(candidate)
            else:
                self.commit(candidate)
            self.error.clear()
            self.error.hide()
        except Exception as exc:
            self.error.setText(str(exc))
            self.error.show()

    def hint(self, text):
        label = W.QLabel(text)
        label.setObjectName("hint")
        label.setWordWrap(True)
        self.form.addRow(label)
        return label

    def field(self, key, widget, label):
        widget.setObjectName(key)
        self.fields[key] = widget
        if label is not None:
            self.form.addRow(label, widget)
        return widget

    def text(self, key, label, value):
        field = W.QLineEdit(value)
        field.setMaxLength(max(len(value), 256))
        return self.field(key, field, label)

    def combo(self, key, label, choices, value):
        combo = W.QComboBox()
        combo.setSizeAdjustPolicy(
            W.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        combo.setMinimumContentsLength(6)
        combo.addItems(list(choices))
        combo.setCurrentText(str(value))
        return self.field(key, combo, label)

    def coordinates(self, labels, values):
        grid = W.QGridLayout()
        self.form.addRow(grid)
        self.coord_labels = []
        for i, (label, value) in enumerate(zip(labels, values, strict=True)):
            text = W.QLabel(label)
            self.coord_labels.append(text)
            grid.addWidget(text, i // 2 * 2, i % 2)
            grid.addWidget(self.text(str(i), None, value), i // 2 * 2 + 1, i % 2)
        return grid

    def values(self):
        return tuple(self.read(str(i)) for i in range(sum(k.isdigit() for k in self.fields)))

    def read(self, key):
        w = self.fields[key]
        if isinstance(w, W.QPlainTextEdit):
            return w.toPlainText().strip()
        return w.currentText() if isinstance(w, W.QComboBox) else w.text().strip()


def feature_editor(
    parent, project, resolved, kind, index, selected, preview, material, drawn=False
):
    old = project.features[index] if index is not None else None
    choices = [
        name for name in resolved.roots if not isinstance(resolved.shapes[name], shapes.Sheet)
    ]
    if old:
        choices = list(old.inputs)
    elif selected in choices:
        choices.remove(selected)
        choices.insert(0, selected)
    count = 2 if kind in BOOLEANS else int(kind in TRANSFORMS)
    if len(choices) < count:
        raise ValueError(f"{kind} requires {count} available solid(s). Add geometry first.")
    dialog = Editor(parent, kind, preview)
    dialog.apply.setText("Build")
    dialog.apply.setToolTip("Build this feature and update dependent geometry")
    name = old.name if old else unused(kind, (f.name for f in project.features))
    dialog.text("name", "Name", name).selectAll()
    names = material_names(project)
    by_name = {f.name: f.material for f in project.features}
    if count:
        material = by_name[choices[0]]
    mat = dialog.combo("material", "Material", names, old.material if old else material)
    for i in range(count):
        dialog.combo(f"input{i}", ("Solid", "Tool")[i], choices, choices[i])
    placement = (
        old.placement
        if old
        else ("" if drawn else {"Block": "Center", "Cylinder": "Base"}.get(kind, ""))
    )
    work_area = resolved.physical_domain or resolved.domain
    values = old.values if old else default_values(kind, work_area, placement)
    if placement or kind == "Sphere":
        dialog.section("Size  (mm)")
        if kind == "Block":
            sizes, coords = ("Width", "Depth", "Height"), (3, 4, 5)
        elif kind == "Cylinder":
            sizes, coords = ("Radius", "Height"), (2, 3, 4)
        else:
            sizes, coords = ("Radius",), (0, 1, 2)
        for i, label in enumerate(sizes):
            key = 3 if kind == "Sphere" else i
            dialog.text(str(key), label, values[key])
        dialog.section("Position  (mm)")
        if kind == "Block":
            dialog.combo("placement", "Base", ("Corner", "Center"), placement)
        else:
            dialog.hint("Centre of lower face · +Z axis" if kind == "Cylinder" else "Sphere centre")
        for i, label in zip(coords, "xyz", strict=True):
            dialog.text(str(i), label, values[i])
        dialog.hint("Enter numbers or parameter expressions, e.g. width / 2.")
    elif kind in FIELDS:
        dialog.section("Rotation" if kind == "Rotate" else "Coordinates  (mm)")
        dialog.coordinates(FIELDS[kind], values)
    materials = conductor_names(project)
    explanation = dialog.hint(
        "For a two-sided sheet, set exactly one size to 0. "
        "For a solid conductor the solver removes the interior and applies the material to its faces."
        if kind == "Block"
        else "The solver removes the conductor interior and applies its material to the exposed faces."
    )
    mat.currentTextChanged.connect(lambda name: explanation.setVisible(name in materials))
    explanation.setVisible(mat.currentText() in materials)
    if count:
        dialog.fields["input0"].currentTextChanged.connect(lambda n: mat.setCurrentText(by_name[n]))
        if count == 2:

            def swap_duplicate(name):
                if dialog.read("input1") == name:
                    dialog.fields["input1"].setCurrentText(next(n for n in choices if n != name))

            dialog.fields["input0"].currentTextChanged.connect(swap_duplicate)
        dialog.hint("The new solid replaces its inputs. Edit the inputs later in the history list.")
    dialog.make = lambda: Feature(
        dialog.read("name"),
        kind,
        dialog.values() if kind in FIELDS else (),
        dialog.read("material"),
        tuple(dialog.read(f"input{i}") for i in range(count)),
        dialog.read("placement") if kind == "Block" else placement,
    )
    return dialog


def item_editor(parent, project, group, index, preview):
    records = getattr(project, group)
    item = records[index] if index is not None else None
    title = {"materials": "Material", "parameters": "Parameter"}[group]
    dialog = Editor(parent, title, preview if group != "materials" else None)
    name = (
        item.name
        if item
        else unused(
            {"materials": "Material", "parameters": "p"}[group],
            (x.name for x in records),
        )
    )
    dialog.text("name", "Name", name).selectAll()
    read = dialog.read
    if group == "parameters":
        dialog.text("expression", "Expression", item.expression if item else "1")
        dialog.hint(
            "Use a name such as width and a number or expression such as length / 2. Dimensions use mm."
        )
        dialog.make = lambda: Parameter(read("name"), read("expression"))
    elif group == "materials":
        modes = {
            "Dielectric": ("epsilon", "loss_tangent", "mu"),
            "Conductor": ("conductivity", "mu"),
            "Impedance": ("resistance", "reactance"),
        }
        defaults = item or Material(name, "2.25", resistance="0.05")
        mode = dialog.combo("kind", "Type", modes, defaults.kind)
        labels = {
            "epsilon": "Relative permittivity, εr",
            "loss_tangent": "Loss tangent, tan δ",
            "conductivity": "Conductivity (S/m)",
            "mu": "Relative permeability, μr",
            "resistance": "Resistance (Ω)",
            "reactance": "Reactance (Ω)",
        }
        fields = {
            key: dialog.text(key, label, getattr(defaults, key)) for key, label in labels.items()
        }
        hint = dialog.hint("")
        descriptions = {
            "Dielectric": "Use positive εr and μr. Set the loss tangent to 0 for a lossless material.",
            "Conductor": "The solver computes surface impedance at each frequency from conductivity "
            "and μr. This model assumes a thick, smooth metal.",
            "Impedance": "Fixed surface impedance R + jX. Use nonnegative resistance and a nonzero "
            "impedance. A sheet applies this condition to both sides.",
        }

        def update_material(kind):
            for key, field in fields.items():
                dialog.form.setRowVisible(field, key in modes[kind])
            hint.setText(descriptions[kind])

        def make_material():
            kind = read("kind")
            return Material(read("name"), kind=kind, **{key: read(key) for key in modes[kind]})

        mode.currentTextChanged.connect(update_material)
        update_material(mode.currentText())
        dialog.make = make_material
    return dialog


class PmlEditor(Editor):
    """Edit a single six-sided absorber and inspect the solver's actual surfaces."""

    def __init__(self, parent, project, resolved, preview):
        super().__init__(parent, "Perfectly matched layer", preview)
        self.project = project
        s = project.settings
        self.hint("Covers all six sides. The far-field monitor follows the antenna automatically.")
        modes = ("Automatic", "Thickness", "Distance", "Thickness and distance", "Fixed bounds")
        if not s.auto_domain:
            choice = 4
        elif s.pml_distance:
            choice = 3 if s.pml_thickness else 2
        else:
            choice = 1 if s.pml_thickness else 0
        self.mode = self.combo("mode", "Placement", modes, modes[choice])
        thickness = self.text(
            "pml_thickness",
            "Thickness (mm)",
            s.pml_thickness or (f"{resolved.pml_thickness * 1000:.10g}" if s.auto_domain else ""),
        )
        distance = self.text(
            "pml_distance",
            "Distance (mm)",
            s.pml_distance or (f"{resolved.pml_distance * 1000:.10g}" if s.auto_domain else ""),
        )
        # Fixed mode retains expressions from legacy projects. Switching from
        # automatic starts with the visible outer box instead of stale limits.
        initial = (
            tuple(f"{v * 1000:.12g}" for v in resolved.domain) if s.auto_domain else project.domain
        )
        fixed = self.coordinates(RANGES, initial)
        tip = self.hint("")

        def update(index):
            self.form.setRowVisible(thickness, index in (1, 3, 4))
            self.form.setRowVisible(distance, index in (2, 3))
            self.form.setRowVisible(fixed, index == 4)
            tip.setText(
                (
                    "The box follows all solids and ports. Distance is λ₀/4 and thickness is λ₀/3.",
                    "Thickness grows outwards. The air gap stays at λ₀/4.",
                    "Distance is the air gap between the model and the PML. Thickness stays at λ₀/3.",
                    "Distance sets the air gap to the PML. Thickness extends outwards from that point.",
                    "Fixed outer bounds in mm include the PML. Leave thickness blank for automatic sizing.",
                )[index]
            )

        self.mode.currentIndexChanged.connect(update)
        update(choice)
        self.section("Calculated dimensions")
        self.sizing = self.hint("")
        self.form.addRow(W.QLabel("Outer box  ·  mm"))
        self.limits = W.QLabel()
        self.limits.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.form.addRow(self.limits)
        self.section("Far-field monitor")
        self.far_field = self.hint("")
        self.display(resolved)

    def make(self):
        index = self.mode.currentIndex()
        width = self.read("pml_thickness") if index in (1, 3, 4) else ""
        gap = self.read("pml_distance") if index in (2, 3) else ""
        if (index in (1, 3) and not width) or (index in (2, 3) and not gap):
            raise ValueError("Enter positive dimensions in mm or choose Automatic.")
        settings = replace(
            self.project.settings, auto_domain=index != 4, pml_thickness=width, pml_distance=gap
        )
        return replace(
            self.project,
            settings=settings,
            domain=self.values() if index == 4 else self.project.domain,
        )

    def display(self, resolved):
        s = self.project.settings
        fixed = resolved.pml_distance is None
        frequency = resolve_expression(
            (s.sweep_stop if fixed else "") or s.frequency, resolved.parameters
        )
        gap = "" if fixed else f"Air gap   {resolved.pml_distance * 1000:.6g} mm\n"
        self.sizing.setText(
            f"Reference   {frequency:.6g} GHz\n{gap}PML thickness   {resolved.pml_thickness * 1000:.6g} mm"
        )
        self.limits.setText(self._ranges(resolved.domain))
        self.far_field.setText("Automatic  ·  mm\n" + self._ranges(resolved.monitor))

    @staticmethod
    def _ranges(bounds):
        return "\n".join(
            f"{axis}     {lo * 1000:.6g}  to  {hi * 1000:.6g}"
            for axis, lo, hi in zip("XYZ", bounds[::2], bounds[1::2], strict=True)
        )


def _backend_field(dialog, selected):
    combo = dialog.combo("backend", "Backend", (), "")
    hint = dialog.hint("")
    hint.setTextFormat(Qt.TextFormat.PlainText)

    def explain():
        reason = combo.currentData(Qt.ItemDataRole.ToolTipRole)
        dialog.apply.setEnabled(not reason)
        if reason:
            text = f"{reason} Choose Auto or another available backend."
        elif combo.currentData() == "auto":
            text = "Auto chooses a backend based on the problem size and available hardware."
        elif combo.currentData() == "cpu":
            text = "Use an available CPU solver, with SciPy as a fallback."
        elif combo.currentData().startswith("cuda-"):
            text = "Both CUDA options use cuDSS for the antenna solve."
        else:
            text = "Point to a disabled backend to see what it requires."
        hint.setText(text)

    configure_backend(combo, selected)
    combo.currentIndexChanged.connect(explain)
    explain()
    return combo


def setup_editor(parent, project):
    """Edit an antenna frequency or frequency sweep without changing the mesh policy."""
    s = project.settings
    dialog = Editor(parent, "Antenna solver")
    sweep = dialog.combo(
        "range",
        "Study",
        ("Single frequency", "Linear sweep"),
        "Linear sweep" if s.sweep_stop else "Single frequency",
    )
    frequency = dialog.text("frequency", "Frequency (GHz)", s.frequency)
    stop = dialog.text("stop", "Stop (GHz)", s.sweep_stop or f"({s.frequency}) * 1.1")
    points = dialog.text("points", "Samples", str(s.sweep_points))
    dialog.text("modes", "Modes per port", str(s.modes))
    backend = _backend_field(dialog, s.backend)
    hint = dialog.hint("")

    def update():
        multiple = sweep.currentIndex() == 1
        dialog.form.labelForField(frequency).setText(
            "Start (GHz)" if multiple else "Frequency (GHz)"
        )
        dialog.form.setRowVisible(stop, multiple)
        dialog.form.setRowVisible(points, multiple)
        hint.setText(
            "The sweep shares a mesh built at the highest frequency. Review the outer boundary under PML."
            if multiple
            else "The PML surrounds the model. The far-field monitor is placed automatically."
        )

    def make():
        multiple = sweep.currentIndex() == 1
        settings = replace(
            s,
            frequency=dialog.read("frequency"),
            sweep_stop=dialog.read("stop") if multiple else "",
            sweep_points=int(dialog.read("points")) if multiple else s.sweep_points,
            modes=int(dialog.read("modes")),
            backend=backend.currentData(),
        )
        return replace(project, settings=settings)

    sweep.currentIndexChanged.connect(update)
    update()
    dialog.make = make
    return dialog
