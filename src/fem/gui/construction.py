"""Settings for work planes, planar profiles, linked layers and face assignments."""

from PySide6 import QtWidgets as W
from PySide6.QtCore import QSignalBlocker

from fem import shapes

from . import project as model
from .editors import Editor, unused


def plane_editor(parent, project, index, preview):
    old = project.planes[index] if index is not None else None
    panel = Editor(parent, "Work plane", preview)
    axes = {"XY": "z", "XZ": "y", "YZ": "x"}
    panel.text(
        "name", "Name", old.name if old else unused("Plane", (p.name for p in project.planes))
    )
    default = next(k for k, v in axes.items() if v == (old.axis if old else "z"))
    panel.combo("orientation", "Plane", axes, default)
    panel.text("offset", "Offset (mm)", old.offset if old else "0")
    panel.hint(
        "Position along the positive normal. Apply, then add a rectangle, circle or polygon."
    )
    panel.make = lambda: model.WorkPlane(
        panel.read("name"), axes[panel.read("orientation")], panel.read("offset")
    )
    return panel


def profile_editor(parent, project, index, kind, material, plane, preview):
    old = project.profiles[index] if index is not None else None
    kind = old.kind if old else kind
    panel = Editor(parent, kind, preview)
    read = panel.read
    panel.text(
        "name", "Name", old.name if old else unused(kind, (s.name for s in project.profiles))
    )
    panel.combo(
        "material", "Material", model.material_names(project), old.material if old else material
    )
    planes = {p.name: p for p in project.planes}
    select = panel.combo("plane", "Work plane", planes, old.plane if old else plane)
    panel.section("Profile  (mm)")
    coords = panel.hint("")

    def update():
        normal = planes[read("plane")].axis
        u, v = "xyz".replace(normal, "")
        coords.setText(f"u = {u}    ·    v = {v}    ·    extrusion along +{normal}")

    select.currentTextChanged.connect(update)
    update()
    if kind == "Polygon":
        vertices = old.values if old else ("-10", "-6", "10", "-6", "6", "6", "-10", "6")
        field = W.QPlainTextEdit()
        field.setFixedHeight(170)
        field.setPlainText(
            "\n".join(f"{u}, {v}" for u, v in zip(vertices[::2], vertices[1::2], strict=True))
        )
        panel.hint("One u, v pair per line. The last point connects to the first.")
        panel.field("vertices", field, "")

        def values():
            pts = [line.split(",") for line in read("vertices").splitlines() if line.strip()]
            if len(pts) < 3 or any(len(pair) != 2 for pair in pts):
                raise ValueError("Enter at least three rows of u, v coordinates.")
            return tuple(v.strip() for pair in pts for v in pair)
    else:
        if kind == "Rectangle":
            panel.combo(
                "placement", "Base", ("Center", "Corner"), old.placement if old else "Center"
            )
            labels, defaults = ("Width", "Height", "u", "v"), ("20", "12", "0", "0")
        else:
            labels, defaults = ("Radius", "u", "v"), ("5", "0", "0")
        for i, label in enumerate(labels):
            panel.text(str(i), label, old.values[i] if old else defaults[i])
        values = panel.values
    panel.hint("Extrude this profile into a solid, or choose Sheet to place a two-sided conductor.")
    panel.make = lambda: model.Profile(
        read("name"),
        read("plane"),
        kind,
        values(),
        read("material"),
        read("placement") if kind == "Rectangle" else "Center",
    )
    return panel


def _profile_support(panel, profiles, previous, pick, initial):
    """A profile can follow the top of an earlier extrusion on its work plane."""
    base = panel.combo("support", "Start from", (), "")

    def supports(name):
        current = base.currentData()
        with QSignalBlocker(base):
            base.clear()
            base.addItem(f"Plane · {profiles[name].plane}", "")
            for f in previous:
                if profiles[f.profile].plane == profiles[name].plane:
                    base.addItem("Top · " + f.name, f.name)
            base.setCurrentIndex(max(0, base.findData(current)))

    supports(pick.currentText())
    base.setCurrentIndex(max(0, base.findData(initial)))
    pick.currentTextChanged.connect(supports)
    return base


def sheet_editor(parent, project, index, active_profile, active_material, preview, selected=""):
    """Build a zero-thickness conductor from a reusable planar profile."""
    if not project.profiles:
        raise ValueError("Add a work plane and a rectangle, circle or polygon for the sheet.")
    old = project.features[index] if index is not None else None
    profiles = {p.name: p for p in project.profiles}
    previous = [f for f in project.features[:index] if f.kind == "Extrude"]
    default_profile = next(
        (f.profile for f in previous if f.name == selected), project.profiles[-1].name
    )
    sketch = profiles.get(old.profile if old else active_profile, profiles[default_profile])
    materials = model.conductor_names(project)
    default = active_material if active_material in materials else sketch.material
    panel = Editor(parent, "Sheet", preview)
    panel.apply.setText("Build")
    read = panel.read
    panel.text(
        "name", "Name", old.name if old else unused("Sheet", (f.name for f in project.features))
    )
    panel.combo("material", "Material", materials, old.material if old else default)
    panel.hint(
        "A zero-thickness conductor acts on both sides of the profile. "
        "Choose PEC, a metal or a surface impedance material. "
        "The sheet leaves the surrounding volume intact."
    )
    panel.section("Position  (mm)")
    pick = panel.combo("profile", "Profile", profiles, sketch.name)
    base = _profile_support(panel, profiles, previous, pick, old.support if old else selected)
    panel.text("0", "Offset", old.values[0] if old else "0")
    axes = {p.name: p.axis for p in project.planes}
    hint = panel.hint("")

    def direction(name):
        axis = axes[profiles[name].plane]
        hint.setText(
            f"Offset along +{axis} from the work plane or the top of a layer. "
            "An offset of 0 keeps the sheet on that surface."
        )

    direction(sketch.name)
    pick.currentTextChanged.connect(direction)
    panel.make = lambda: model.Feature(
        read("name"),
        "Sheet",
        panel.values(),
        read("material"),
        profile=read("profile"),
        support=base.currentData(),
    )
    return panel


def layer_editor(
    parent, project, index, active_profile, active_material, selected, linked, preview
):
    old = project.features[index] if index is not None else None
    profiles = {p.name: p for p in project.profiles}
    previous = [f for f in project.features[:index] if f.kind == "Extrude"]
    support = next((f for f in previous if f.name == selected), previous[-1] if previous else None)
    default = active_profile
    if (
        linked
        and support
        and (default not in profiles or profiles[default].plane != profiles[support.profile].plane)
    ):
        default = support.profile
    sketch = profiles[
        old.profile if old else default if default in profiles else next(reversed(profiles))
    ]
    panel = Editor(parent, "Layer" if linked or (old and old.support) else "Extrude", preview)
    panel.apply.setText("Build")
    read = panel.read
    panel.text(
        "name", "Name", old.name if old else unused("Layer", (f.name for f in project.features))
    )
    pick = panel.combo("profile", "Profile", profiles, sketch.name)
    default_material = active_material if linked and active_material else sketch.material
    mat = panel.combo(
        "material",
        "Material",
        model.material_names(project),
        old.material if old else default_material,
    )
    panel.section("Position  (mm)")
    initial = old.support if old else support.name if linked and support else ""
    base = _profile_support(panel, profiles, previous, pick, initial)
    pick.currentTextChanged.connect(lambda name: mat.setCurrentText(profiles[name].material))
    panel.text("0", "Offset", old.values[0] if old else "0")
    panel.text("1", "Thickness", old.values[1] if old else "1")
    panel.hint(
        "A layer starting on a previous layer follows its top face as thickness changes. Offset 0 keeps them touching."
    )
    panel.make = lambda: model.Feature(
        read("name"),
        "Extrude",
        panel.values(),
        read("material"),
        profile=read("profile"),
        support=base.currentData(),
    )
    return panel


def boundary_editor(parent, project, resolved, index, selection, preview):
    old = project.boundaries[index] if index is not None else None
    materials = model.impedance_material_names(project)
    eligible = set(model.conductor_names(project))
    faces = {
        f.name: model.boundary_faces(resolved.shapes[f.name])
        for f in project.features
        if f.name in resolved.roots
        and f.material in eligible
        and not isinstance(resolved.shapes[f.name], shapes.Sheet)
    }
    faces = {name: sides for name, sides in faces.items() if sides}
    if not faces:
        raise ValueError("Add a conductor with a supported planar face, such as a PEC block.")
    solid, face = (old.solid, old.face) if old else selection
    if solid not in faces:
        solid = next(iter(faces))
    panel = Editor(parent, "Impedance boundary", preview)
    read = panel.read
    panel.text(
        "name", "Name", old.name if old else unused("Wall", (w.name for w in project.boundaries))
    )
    target = panel.combo("solid", "Conductor", faces, solid)
    side = panel.combo("face", "Face", faces[solid], face)

    def repopulate(name):
        side.clear()
        side.addItems(faces[name])

    target.currentTextChanged.connect(repopulate)
    default = next(
        (m.name for m in reversed(project.materials) if m.name in materials), materials[0]
    )
    panel.combo("material", "Surface", materials, old.material if old else default)
    panel.hint(
        "The assigned surface replaces the conductor condition on the exposed face. Other faces keep their original material."
    )
    panel.make = lambda: model.Boundary(read("name"), read("solid"), read("face"), read("material"))
    return panel
