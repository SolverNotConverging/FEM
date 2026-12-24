"""Data-only antenna projects. Lengths use mm, frequency GHz and rotation degrees."""

from dataclasses import asdict, dataclass, field, replace
import json
import math
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np

import fem
from fem.common.linalg import validate_backend
from fem.common._mesh_sizing import _PRESET_DENSITY, mesh_preset

from . import geometry
from ._expressions import parameter_values, resolve_expression
from ._script import render_script
from .backends import require_backend
from .geometry import Profile as Profile, WorkPlane as WorkPlane

PHYSICS_PRESETS = tuple(name.capitalize() for name in _PRESET_DENSITY)


@dataclass(frozen=True)
class Parameter:
    name: str
    expression: str


@dataclass(frozen=True)
class Material:
    """Bulk dielectric, good conductor (S/m), or constant surface impedance (ohms)."""

    name: str
    epsilon: str = "1"
    kind: str = "Dielectric"
    resistance: str = "50"
    reactance: str = "0"
    conductivity: str = "5.8e7"
    mu: str = "1"
    loss_tangent: str = "0"


@dataclass(frozen=True)
class Boundary:
    name: str
    solid: str
    face: str
    material: str


@dataclass(frozen=True)
class Feature:
    """A construction step, preserving expressions and the chosen position reference.

    Blocks use (width, depth, height, x, y, z) from a corner or the centre.
    An antenna conductor block with one zero size becomes a rectangular sheet.
    Base-placed cylinders use (radius, height, x, y, z). An empty placement
    preserves the original Brick bounds and Cylinder (x, y, radius, zmin, zmax).
    A Sheet uses a profile and a single offset along its work plane normal.
    """

    name: str
    kind: str
    values: tuple[str, ...]
    material: str
    inputs: tuple[str, ...] = ()
    placement: str = ""
    profile: str = ""
    support: str = ""


@dataclass(frozen=True)
class Port:
    """Manual coordinates, one linked waveguide face, or a gap between two conductors.

    A linked lumped port uses the positive face of solid, the opposing face of
    other, and the aperture in the two remaining axes in xyz order. A circle
    uses (u centre, v centre, radius). A manual cylindrical gap also needs
    two axial limits. Leave the aperture empty to fit a linked circular gap
    to its terminals. A microstrip uses a manual rectangular waveguide port.
    """

    name: str
    axis: str
    position: str = ""
    aperture: tuple[str, ...] = ()
    amplitude: str = "1"
    kind: str = "Waveguide"
    gap: tuple[str, ...] = ()
    impedance: str = "50"
    phase: str = "0"
    solid: str = ""
    face: str = ""
    other: str = ""
    mode: int = 1
    shape: str = "Rectangle"
    microstrip: bool = False


@dataclass(frozen=True)
class Settings:
    family: str = "Antenna"
    size: str = "Physics:Coarse"
    order: int = 1
    geometry_order: int = 2
    modes: int = 1
    backend: str = "auto"
    refinements: int = 0
    frequency: str = "8"
    sweep_stop: str = ""
    sweep_points: int = 11
    auto_domain: bool = True
    pml_thickness: str = ""  # Empty uses the solver's automatic thickness.
    pml_distance: str = ""  # Vacuum gap to the inner PML face, in mm.


@dataclass(frozen=True)
class Project:
    parameters: tuple[Parameter, ...] = ()
    materials: tuple[Material, ...] = ()
    features: tuple[Feature, ...] = ()
    domain: tuple[str, ...] = ("-50", "50", "-50", "50", "-25", "25")
    settings: Settings = field(default_factory=Settings)
    ports: tuple[Port, ...] = ()
    boundaries: tuple[Boundary, ...] = ()
    planes: tuple[WorkPlane, ...] = ()
    profiles: tuple[Profile, ...] = ()


@dataclass(frozen=True)
class Resolved:
    """Evaluated project. Geometry and port coordinates are in metres."""

    domain: tuple[float, ...]
    parameters: dict[str, float]
    shapes: dict[str, fem.shapes.Shape]
    roots: tuple[str, ...]
    ports: dict[str, tuple[float, tuple[float, ...], float]]
    gaps: dict[str, tuple[float, ...]]
    profiles: dict[str, fem.shapes.Shape]
    physical_domain: tuple[float, ...] | None = None
    monitor: tuple[float, ...] | None = None
    pml_thickness: float | None = None
    pml_distance: float | None = None
    circles: dict[str, tuple[float, float, float]] = field(default_factory=dict)


def antenna_project():
    """Driven two-port waveguide based on examples/antenna/through_waveguide.py."""
    aperture = ("-width/2", "width/2", "-height/2", "height/2")
    guide = ("width", "height", "length", "0", "0", "0")
    return Project(
        parameters=(
            Parameter("width", "20"),
            Parameter("height", "8"),
            Parameter("length", "30"),
            Parameter("wall", "2"),
        ),
        materials=(Material("Dielectric", "2.25"),),
        features=(
            Feature(
                "Housing",
                "Block",
                ("width+2*wall", "height+2*wall", "length+2*wall", "0", "0", "0"),
                "PEC",
                placement="Center",
            ),
            Feature("Bore", "Block", guide, "Vacuum", placement="Center"),
            Feature("Shell", "Subtract", (), "PEC", ("Housing", "Bore")),
            Feature("Fill", "Block", guide, "Dielectric", placement="Center"),
        ),
        domain=("-36", "36", "-30", "30", "-40", "40"),
        settings=Settings(size="8", modes=3),
        ports=(
            Port("input", "z", "-length/2", aperture),
            Port("output", "z", "length/2", aperture, "0"),
        ),
    )


_METALS = ("Copper", "Aluminium", "Gold", "Molybdenum", "Palladium", "Silver", "Tungsten", "Zinc")
_PRESETS = {
    "Vacuum": fem.materials.vacuum,
    "Air": fem.materials.air,
    "PEC": fem.materials.PEC,
    **{name: getattr(fem.materials, name.lower()) for name in _METALS},
}

# Number of scalar expressions, number of previously visible solids consumed.
_SIGNATURES = {
    "Block": (6, 0),
    "Extrude": (2, 0),
    "Sheet": (1, 0),
    "Brick": (6, 0),
    "Cylinder": (5, 0),
    "Sphere": (4, 0),
    "Translate": (3, 1),
    "Rotate": (1, 1),
    "Subtract": (0, 2),
    "Unite": (0, 2),
    "Intersect": (0, 2),
}
_PLACEMENTS = {"Block": ("Corner", "Center"), "Cylinder": ("", "Base")}


def material_preset(name):
    """Return the built-in FEM material, or None for a user-defined name."""
    return _PRESETS.get(name)


def material_names(project):
    return tuple(_PRESETS) + tuple(m.name for m in project.materials)


def impedance_material_names(project):
    return _METALS + tuple(
        m.name for m in project.materials if m.kind in ("Impedance", "Conductor")
    )


def conductor_names(project):
    return ("PEC", *impedance_material_names(project))


def boundary_faces(shape):
    from fem.antenna._walls import impedance_faces

    return impedance_faces(shape)


def port_box(shape):
    """Can the whole rectangular end face be identified from Cartesian bounds?"""
    if isinstance(shape, fem.shapes.Sheet):
        return type(shape.shape) is fem.shapes.Rectangle
    base = shape
    while isinstance(base, fem.shapes.Transformed):
        base = base.shape
    # A Boolean cut can have six planar patches without a complete rectangular face.
    return (
        isinstance(base, (fem.shapes.Box, fem.shapes.Extrusion)) and len(boundary_faces(shape)) == 6
    )


def port_axes(shape):
    """Allowed directions for a rectangular face link, in global coordinates."""
    if not port_box(shape):
        return ""
    return shape.axis if isinstance(shape, fem.shapes.Sheet) else "xyz"


def port_circle(shape):
    """Return (normal axis, transverse centre, radius) for a complete circular end face."""
    base = shape
    while isinstance(base, fem.shapes.Transformed):
        base = base.shape
    if isinstance(base, fem.shapes.Cylinder):
        disk = base
    elif isinstance(base, fem.shapes.Extrusion) and type(base.shape) is fem.shapes.Circle:
        disk = base.shape
    else:
        return None
    if base is shape:
        return "z", disk.center, disk.radius
    faces = boundary_faces(shape)
    if not faces:
        return None
    axis = faces[0][0]
    bounds = shape.bounds
    # A rotation can inflate the transformed bounding box. Its midpoint stays
    # on the cylinder axis, but its half-width would give an incorrect radius.
    center = tuple((bounds[i] + bounds[i + 1]) / 2 for i in (0, 2, 4) if i != 2 * "xyz".index(axis))
    return axis, center, disk.radius


def gap_circle(shape):
    """Return the circular terminal normal, transverse centre and radius in metres."""
    if isinstance(shape, fem.shapes.Sheet) and type(shape.shape) is fem.shapes.Circle:
        return shape.axis, shape.shape.center, shape.shape.radius
    return port_circle(shape)


def _gap_clearance(shape, axis, center):
    """Largest disk radius at this centre, negative when the centre is outside."""
    cap = gap_circle(shape)
    if cap is not None:
        if cap[0] != axis:
            raise ValueError(f"Select a circular end face normal to {axis}.")
        return cap[2] - math.dist(center, cap[1])
    if axis not in port_axes(shape):
        raise ValueError(f"Select a circular or rectangular terminal normal to {axis}.")
    i = 2 * "xyz".index(axis)
    u0, u1, v0, v1 = shape.bounds[:i] + shape.bounds[i + 2 :]
    u, v = center
    return min(u - u0, u1 - u, v - v0, v1 - v)


def automatic_gap_circle(lower_shape, upper_shape):
    """Fit a disk centred on the round terminal(s), including a smaller opposing flat face."""
    ends = (lower_shape, upper_shape)
    caps = [cap for shape in ends if (cap := gap_circle(shape)) is not None]
    if not caps:
        raise ValueError("An automatic gap needs a round terminal. Enter a centre and radius.")
    axis, center, _ = caps[0]
    if len(caps) == 2 and math.dist(center, caps[1][1]) > 1e-15:
        raise ValueError("An automatic gap needs coaxial circular terminals.")
    radius = min(_gap_clearance(shape, axis, center) for shape in ends)
    if radius <= 0:
        raise ValueError("The centre of the circular gap must lie inside both terminals.")
    return (*center, radius)


def _material(item, parameters):
    if item.kind in ("Dielectric", "Conductor"):
        mu = resolve_expression(item.mu, parameters)
        if mu <= 0:
            raise ValueError(f"{item.name} needs positive relative permeability.")
        if item.kind == "Conductor":
            return fem.materials.GoodConductor(
                name=item.name,
                conductivity=resolve_expression(item.conductivity, parameters),
                mu=mu,
            )
        epsilon = resolve_expression(item.epsilon, parameters)
        if epsilon <= 0:
            raise ValueError(f"{item.name} needs positive relative permittivity.")
        loss = resolve_expression(item.loss_tangent, parameters)
        if loss < 0:
            raise ValueError(f"{item.name} needs a nonnegative loss tangent.")
        # FEM uses exp(+jωt), so a passive dielectric has a negative imaginary part.
        return fem.Material(name=item.name, epsilon=epsilon * (1 - 1j * loss), mu=mu)
    if item.kind == "Impedance":
        value = complex(
            resolve_expression(item.resistance, parameters),
            resolve_expression(item.reactance, parameters),
        )
        return fem.materials.SurfaceImpedance(name=item.name, impedance=value)
    raise ValueError(f"Unknown material type {item.kind!r}.")


def _unique(items, group, reserved=()):
    seen = set(reserved)
    for item in items:
        name = item.name
        if not isinstance(name, str) or not name or not name.isprintable() or name.strip() != name:
            raise ValueError(f"Invalid {group} name {name!r}.")
        if name in seen:
            raise ValueError(f"Duplicate or reserved {group} name {name!r}.")
        seen.add(name)


def _lengths(expressions, parameters):
    return tuple(resolve_expression(text, parameters) * 1e-3 for text in expressions)


def _history_roots(features):
    """Validate the flat history before allocating any nested CAD objects."""
    # Serialising a Boolean descends through a dataclass and a tuple, each with
    # a comprehension. Reserve half the stack for the caller and library code.
    max_depth = sys.getrecursionlimit() // 8
    active = {}
    for item in features:
        if _SIGNATURES.get(item.kind) != (len(item.values), len(item.inputs)):
            raise ValueError(
                f"{item.name}: invalid {item.kind!r} operation or wrong number of arguments."
            )
        if item.placement not in _PLACEMENTS.get(item.kind, ("",)):
            raise ValueError(f"{item.name}: invalid placement {item.placement!r} for {item.kind}.")
        if item.kind not in ("Extrude", "Sheet") and (item.profile or item.support):
            raise ValueError(f"{item.name}: only extrusions and sheets use a profile or support.")
        depth = 0
        for name in item.inputs:
            if name not in active:
                raise ValueError(
                    f"{item.name}: {name!r} does not exist or was already used by another operation."
                )
            depth = max(depth, active.pop(name) + 1)
        if depth > max_depth:
            raise ValueError(
                f"{item.name}: solid operations are nested too deeply (limit {max_depth})."
            )
        active[item.name] = depth
    return tuple(active)


def _placed_shape(item, parameters, *, allow_sheet):
    # Add lengths in display units before converting to metres, so coincident
    # faces agree with equivalent expressions in legacy bounds and port planes.
    values = tuple(resolve_expression(text, parameters) for text in item.values)
    if item.kind == "Block":
        sizes = values[:3]
        if min(sizes) < 0 or sizes.count(0) > (1 if allow_sheet else 0):
            raise ValueError(
                "Block sizes must be positive. For an antenna conductor, set exactly one "
                "size to zero to make a sheet."
            )
        bounds = []
        for size, pos in zip(sizes, values[3:], strict=True):
            if item.placement == "Center":
                lo, hi = pos - size / 2, pos + size / 2
            else:
                lo, hi = pos, pos + size
            bounds.append((lo * 1e-3, hi * 1e-3))
        if 0 in sizes:
            axis = sizes.index(0)
            position = bounds.pop(axis)[0]
            return fem.shapes.Sheet(
                shape=fem.shapes.Rectangle(bounds=tuple(bounds)),
                axis="xyz"[axis],
                position=position,
            )
        return fem.shapes.Box(bounds=tuple(bounds))
    radius, height, x, y, z = values
    if radius <= 0 or height <= 0:
        raise ValueError("Cylinder radius and height must be positive.")
    return fem.shapes.Cylinder(
        center=(x * 1e-3, y * 1e-3), radius=radius * 1e-3, z_range=(z * 1e-3, (z + height) * 1e-3)
    )


def _feature_shape(item, parameters, shapes):
    kind = item.kind
    parts = tuple(shapes[name] for name in item.inputs)
    for name, part in zip(item.inputs, parts, strict=True):
        if isinstance(part, fem.shapes.Sheet):
            raise ValueError(
                f"{kind} cannot use sheet {name!r}. Edit its profile or offset, "
                "or use a solid with positive thickness."
            )
    if kind == "Rotate":
        return parts[0].rotated(angle=resolve_expression(item.values[0], parameters))
    values = _lengths(item.values, parameters)
    if kind == "Brick":
        return fem.shapes.Box(bounds=values)
    if kind == "Cylinder":
        return fem.shapes.Cylinder(center=values[:2], radius=values[2], z_range=values[3:])
    if kind == "Sphere":
        return fem.shapes.Sphere(center=values[:3], radius=values[3])
    if kind == "Translate":
        return parts[0].translated(offset=values)
    if kind == "Subtract":
        return fem.shapes.Difference(shape=parts[0], tool=parts[1])
    operation = fem.shapes.Union if kind == "Unite" else fem.shapes.Intersection
    return operation(shapes=parts)


def _frequency_hz(text, parameters):
    hz = resolve_expression(text, parameters) * 1e9
    if hz <= 0 or not math.isfinite(hz):
        raise ValueError("Frequency must be positive and finite in Hz.")
    return hz


def _mesh_options(settings, parameters):
    size = settings.size
    if isinstance(size, str) and size.startswith("Physics:"):
        return {"preset": mesh_preset(size.removeprefix("Physics:"))}
    maximum = resolve_expression(size, parameters) * 1e-3
    if maximum <= 0:
        raise ValueError("Maximum element size must be positive.")
    return {"max_element_size": maximum}


def _validate_boundaries(project, roots, shapes):
    if not project.boundaries:
        return
    impedances = set(impedance_material_names(project))
    solids = {feature.name: feature.material for feature in project.features}
    used = set()
    for wall in project.boundaries:
        if wall.solid not in roots or solids[wall.solid] not in impedances | {"PEC"}:
            raise ValueError(f"{wall.name}: choose a final conducting solid.")
        if wall.material not in impedances:
            raise ValueError(f"{wall.name}: select a good conductor or surface impedance material.")
        if isinstance(shapes[wall.solid], fem.shapes.Sheet):
            raise ValueError(f"{wall.name}: assign the impedance directly to sheet {wall.solid}.")
        if wall.face not in boundary_faces(shapes[wall.solid]):
            raise ValueError(f"{wall.name}: unsupported face {wall.face!r} on {wall.solid}.")
        key = (wall.solid, wall.face)
        if key in used:
            raise ValueError(f"{wall.solid} {wall.face} already has an impedance boundary.")
        used.add(key)


def _linked_face(port, name, roots, shapes):
    axes = port_axes(shapes[name]) if name in roots else ""
    if not axes:
        choices = (
            "a conducting block, rectangular extrusion or rectangular sheet"
            if port.kind == "Lumped"
            else "a vacuum or dielectric block or rectangular extrusion"
        )
        raise ValueError(f"{port.name}: select {choices} with an axis-aligned face.")
    shape = shapes[name]
    if isinstance(shape, fem.shapes.Sheet):
        if port.kind != "Lumped":
            raise ValueError(f"{port.name}: use a lumped port to connect conducting sheets.")
        if port.axis not in axes:
            raise ValueError(f"{port.name}: use the {shape.axis} normal of sheet {name!r}.")
    bounds = shape.bounds
    i = 2 * "xyz".index(port.axis)
    return bounds[i : i + 2], bounds[:i] + bounds[i + 2 :]


def _linked_gap(port, parameters, roots, shapes, conductors):
    if port.face != port.axis + "+" or not port.other:
        raise ValueError(f"{port.name}: choose a positive face and its opposing conductor.")
    ends_a, area_a = _linked_face(port, port.solid, roots, shapes)
    ends_b, area_b = _linked_face(port, port.other, roots, shapes)
    if port.solid not in conductors or port.other not in conductors:
        raise ValueError(f"{port.name}: both ends of the gap must be conductors.")
    if ends_a[1] >= ends_b[0]:
        raise ValueError(f"{port.name}: the opposing conductor faces need a positive gap.")
    aperture = _lengths(port.aperture, parameters)
    fem.shapes.Rectangle(bounds=aperture)
    for name, area in ((port.solid, area_a), (port.other, area_b)):
        for i in (0, 2):
            if aperture[i] < area[i] - 1e-15 or aperture[i + 1] > area[i + 1] + 1e-15:
                raise ValueError(f"{port.name}: the aperture must fit entirely on {name}.")
    i = 2 * "xyz".index(port.axis)
    return aperture[:i] + (ends_a[1], ends_b[0]) + aperture[i:]


def _cylindrical_gap(port, parameters, roots, shapes, conductors):
    """Return axis-aligned bounds and the true transverse disk, both in SI."""
    i = 2 * "xyz".index(port.axis)
    aperture = _lengths(port.aperture, parameters)
    if port.solid:
        if port.gap or port.face != port.axis + "+" or not port.other:
            raise ValueError(
                "Choose a positive face and its opposing conductor instead of axial limits."
            )
        for name in (port.solid, port.other):
            if name not in roots or name not in conductors:
                raise ValueError(f"Select a final conductor for terminal {name!r}.")
        lower, upper = shapes[port.solid], shapes[port.other]
        ends = (lower.bounds[i + 1], upper.bounds[i])
        # An axis-aligned rotation can leave a roundoff-sized space between touching ends.
        if ends[1] - ends[0] <= 1e-15:
            raise ValueError("The opposing conductor faces need a positive gap.")
        if not aperture:
            aperture = automatic_gap_circle(lower, upper)
    else:
        ends = _lengths(port.gap, parameters)
    if len(ends) != 2 or ends[0] >= ends[1]:
        raise ValueError("A cylindrical gap needs two increasing axial limits.")
    if len(aperture) != 3:
        raise ValueError("Enter two transverse centre coordinates and a radius.")
    disk = fem.shapes.Circle(center=aperture[:2], radius=aperture[2])
    if port.solid:
        for name in (port.solid, port.other):
            if disk.radius > _gap_clearance(shapes[name], port.axis, disk.center) + 1e-15:
                raise ValueError(f"The circular aperture must fit entirely on {name}.")
    return disk.bounds[:i] + ends + disk.bounds[i:], aperture


def _gap_shape(port, model):
    bounds = model.gaps[port.name]
    if port.shape == "Rectangle":
        return fem.shapes.Box(bounds=bounds)
    u, v, radius = model.circles[port.name]
    i = 2 * "xyz".index(port.axis)
    low, high = bounds[i : i + 2]
    # Match work-plane extrusions: the remaining coordinates stay in xyz order.
    span = (-high, -low) if port.axis == "y" else (low, high)
    gap = fem.shapes.Cylinder(center=(u, v), radius=radius, z_range=span)
    if port.axis == "x":
        return gap.rotated(angle=120, axis=(1, 1, 1))
    if port.axis == "y":
        return gap.rotated(angle=90, axis=(1, 0, 0))
    return gap


def _waveguide_section(port, parameters, roots, shapes, conductors):
    if port.other:
        raise ValueError(f"{port.name}: a waveguide port uses only one face.")
    if port.solid:
        shape = shapes.get(port.solid)
        circle = port_circle(shape)
        if circle is not None:
            if port.solid not in roots or port.solid in conductors:
                raise ValueError(f"{port.name}: select a final vacuum or dielectric cylinder.")
            axis, center, radius = circle
            if port.axis != axis:
                raise ValueError(f"{port.name}: choose a circular end face normal to {axis}.")
            i = 2 * "xyz".index(axis) + int(port.face.endswith("+"))
            return shape.bounds[i], fem.shapes.Circle(center=center, radius=radius)
        if port.shape == "Circle":
            raise ValueError(f"{port.name}: select a cylinder or circular extrusion.")
        ends, aperture = _linked_face(port, port.solid, roots, shapes)
        position = ends[int(port.face.endswith("+"))]
    else:
        position = resolve_expression(port.position, parameters) * 1e-3
        aperture = _lengths(port.aperture, parameters)
        if port.shape == "Circle":
            if len(aperture) != 3:
                raise ValueError(f"{port.name}: enter two centre coordinates and a radius.")
            return position, fem.shapes.Circle(center=aperture[:2], radius=aperture[2])
    return position, fem.shapes.Rectangle(bounds=aperture)


def _resolve_ports(project, parameters, roots, shapes):
    metals = set(conductor_names(project))
    conductors = {item.name for item in project.features if item.material in metals}
    ports, gaps, circles = {}, {}, {}
    for port in project.ports:
        if port.shape not in ("Rectangle", "Circle"):
            raise ValueError(f"{port.name}: unsupported port shape {port.shape!r}.")
        if port.axis not in ("x", "y", "z"):
            raise ValueError(f"{port.name} needs an x, y or z normal.")
        linked = bool(port.solid or port.face or port.other)
        if type(port.microstrip) is not bool:
            raise ValueError(f"{port.name}: microstrip must be a boolean.")
        if port.microstrip and (
            port.kind != "Waveguide"
            or port.shape != "Rectangle"
            or linked
            or not port.position
            or len(port.aperture) != 4
        ):
            raise ValueError(
                f"{port.name}: a microstrip port requires a rectangular waveguide aperture "
                "with manual coordinates."
            )
        if linked and (not port.solid or port.face not in (port.axis + "-", port.axis + "+")):
            raise ValueError(f"{port.name}: select a solid face normal to the {port.axis} axis.")
        if type(port.mode) is not int or not 1 <= port.mode <= project.settings.modes:
            raise ValueError(f"{port.name}: choose a mode between 1 and {project.settings.modes}.")
        amplitude = resolve_expression(port.amplitude, parameters)
        if amplitude < 0:
            raise ValueError(f"{port.name} needs a nonnegative amplitude.")
        resolve_expression(port.phase, parameters)
        if port.kind == "Waveguide":
            position, section = _waveguide_section(port, parameters, roots, shapes, conductors)
            if isinstance(section, fem.shapes.Circle):
                circles[port.name] = (*section.center, section.radius)
            ports[port.name] = (position, section.bounds, amplitude)
        elif port.kind == "Lumped":
            if resolve_expression(port.impedance, parameters) <= 0:
                raise ValueError(f"{port.name} needs positive reference impedance.")
            if port.shape == "Circle":
                try:
                    bounds, circles[port.name] = _cylindrical_gap(
                        port, parameters, roots, shapes, conductors
                    )
                except ValueError as exc:
                    raise ValueError(f"{port.name}: {exc}") from exc
            elif linked:
                bounds = _linked_gap(port, parameters, roots, shapes, conductors)
            else:
                bounds = _lengths(port.gap, parameters)
            fem.shapes.Box(bounds=bounds)
            gaps[port.name] = bounds
        else:
            raise ValueError(f"{port.name}: unsupported port type {port.kind!r}.")
    return ports, gaps, circles


def _require_antenna(family):
    if family == "Eigenfrequency":
        raise ValueError(
            "This workbench opens antenna projects only. For eigenfrequency studies, "
            "use fem.EigenfrequencySolver3D in Python. To open a saved result, run "
            "'fem view result.h5' in a terminal."
        )
    if family != "Antenna":
        raise ValueError(f"Expected an antenna project. Unknown solver family {family!r}.")


def _resolve_history(project: Project) -> Resolved:
    s = project.settings
    _require_antenna(s.family)
    validate_backend(s.backend)
    if type(s.order) is not int or s.order not in (1, 2):
        raise ValueError("Use linear or quadratic elements.")
    if type(s.geometry_order) is not int or s.geometry_order not in (1, 2, 3):
        raise ValueError("Use Q1, Q2 or Q3 geometry.")
    if (
        type(s.modes) is not int
        or s.modes <= 0
        or type(s.refinements) is not int
        or s.refinements < 0
    ):
        raise ValueError("Use a positive mode count and nonnegative refinement count.")
    parameters = parameter_values(project.parameters)
    _mesh_options(s, parameters)
    start = _frequency_hz(s.frequency, parameters)
    if not isinstance(s.sweep_stop, str) or type(s.sweep_points) is not int or s.sweep_points < 2:
        raise ValueError("A frequency sweep needs a stop expression and at least two points.")
    if s.sweep_stop and _frequency_hz(s.sweep_stop, parameters) <= start:
        raise ValueError("Sweep stop frequency must exceed the start frequency.")
    if type(s.auto_domain) is not bool or not all(
        isinstance(v, str) for v in (s.pml_thickness, s.pml_distance)
    ):
        raise ValueError("Check the antenna domain mode and PML expressions.")
    if len(project.domain) != 6:
        raise ValueError("Expected six domain coordinates.")
    domain = ()
    if not s.auto_domain:
        domain = _lengths(project.domain, parameters)
        fem.shapes.Box(bounds=domain)
    _unique(project.materials, "material", _PRESETS)
    _unique(project.features, "feature")
    _unique(project.ports, "port")
    _unique(project.boundaries, "boundary")
    _unique(project.planes, "work plane")
    _unique(project.profiles, "profile")
    for material in project.materials:
        _material(material, parameters)
    names = set(material_names(project))
    metals = set(conductor_names(project))
    for profile in project.profiles:
        if profile.material not in names:
            raise ValueError(f"{profile.name} has an unsupported material {profile.material!r}.")
    profiles = geometry.resolve_profiles(project, parameters)
    roots = _history_roots(project.features)
    positions = geometry.layer_positions(project, parameters)
    shapes = {}
    for item in project.features:
        if item.material not in names:
            raise ValueError(
                f"{item.name} has an unknown or unsupported material {item.material!r}."
            )
        try:
            if item.kind == "Sheet" and item.material not in metals:
                raise ValueError(
                    "Use PEC, Copper, another good conductor or a surface impedance for a sheet."
                )
            if item.kind in ("Extrude", "Sheet"):
                shapes[item.name] = geometry.layer_shape(item, profiles, positions)
            elif item.placement:
                shapes[item.name] = _placed_shape(
                    item, parameters, allow_sheet=item.material in metals
                )
            else:
                shapes[item.name] = _feature_shape(item, parameters, shapes)
        except ValueError as exc:
            raise ValueError(f"{item.name}: {exc}") from exc

    _validate_boundaries(project, roots, shapes)
    ports, gaps, circles = _resolve_ports(project, parameters, roots, shapes)
    return Resolved(domain, parameters, shapes, roots, ports, gaps, profiles, circles=circles)


def _configure(project, model):
    """Use the same solver geometry, PML and monitor for previews and jobs."""
    s = project.settings
    xyz = {}
    if model.domain:
        xyz = dict(x_range=model.domain[:2], y_range=model.domain[2:4], z_range=model.domain[4:])
    if s.auto_domain and s.sweep_stop:
        xyz["domain_frequency"] = _frequency_hz(s.frequency, model.parameters)
    if s.pml_distance:
        if not s.auto_domain:
            raise ValueError("A PML distance requires a domain that follows the model.")
        distance = resolve_expression(s.pml_distance, model.parameters) * 1e-3
        if distance <= 0:
            raise ValueError("PML distance must be positive.")
        xyz["pml_distance"] = distance
    solver = fem.AntennaSolver3D(
        **xyz, frequency=_frequency_hz(s.sweep_stop or s.frequency, model.parameters)
    )
    materials = _PRESETS | {m.name: _material(m, model.parameters) for m in project.materials}
    walls = {}
    for wall in project.boundaries:
        walls.setdefault(wall.solid, {})[wall.face] = materials[wall.material]
    features = {f.name: f for f in project.features}
    for name in model.roots:
        solver.add_geometry(
            shape=model.shapes[name],
            material=materials[features[name].material],
            face_impedances=walls.get(name),
        )
    for port in project.ports:
        phase = resolve_expression(port.phase, model.parameters)
        if port.kind == "Lumped":
            solver.add_discrete_port(
                name=port.name,
                axis=port.axis,
                gap=_gap_shape(port, model),
                impedance=resolve_expression(port.impedance, model.parameters),
                amplitude=resolve_expression(port.amplitude, model.parameters),
                phase_deg=phase,
            )
            continue
        position, aperture, amplitude = model.ports[port.name]
        circle = model.circles.get(port.name)
        cross_section = (
            fem.shapes.Circle(center=circle[:2], radius=circle[2])
            if circle is not None
            else fem.shapes.Rectangle(bounds=aperture)
        )
        solver.add_waveguide_port(
            name=port.name,
            axis=port.axis,
            position=position,
            cross_section=cross_section,
            amplitude=amplitude,
            phase_deg=phase,
            num_modes=s.modes,
            mode=port.mode,
            **({"microstrip": True} if port.microstrip else {}),
        )
    width = "auto"
    if s.pml_thickness:
        width = resolve_expression(s.pml_thickness, model.parameters) * 1e-3
        if width <= 0:
            raise ValueError("PML thickness must be positive.")
    pml = solver.add_pml(thickness=width)
    solver.add_nf2ff(distance="auto")
    model = replace(
        model,
        domain=solver.domain_bounds,
        physical_domain=solver.physical_bounds,
        monitor=solver.nf2ff_bounds,
        pml_thickness=pml.thickness,
        pml_distance=solver.pml_distance,
    )
    return model, solver


def validate(project: Project) -> Resolved:
    """Evaluate the construction and radiation boundaries without generating a mesh."""
    model, _ = _configure(project, _resolve_history(project))
    return model


def build_solver(project):
    """Build a fresh solver in the job process and generate the initial mesh."""
    model, solver = _configure(project, _resolve_history(project))
    s = project.settings
    solver.mesh(element_order=s.order, geometry_order=s.geometry_order, **_mesh_options(s, model.parameters))
    return solver


def solve(project, solver):
    settings = project.settings
    _require_antenna(settings.family)
    require_backend(settings)
    options = _solve_options(settings)
    if settings.sweep_stop:
        params = parameter_values(project.parameters)
        frequencies = np.linspace(
            _frequency_hz(settings.frequency, params),
            _frequency_hz(settings.sweep_stop, params),
            settings.sweep_points,
        )
        return solver.sweep(frequencies=frequencies, **options)
    return solver.solve(**options)


def python_source(project):
    """Create an editable script using the public FEM API, with NumPy for sweeps."""
    return render_script(
        project, validate(project), _solve_options(project.settings), conductor_names(project)
    )


def _solve_options(settings):
    return dict(backend=settings.backend, max_refinements=settings.refinements)


def save_project(project, path):
    """Publish only complete, validated JSON, even if the write fails."""
    validate(project)
    text = json.dumps({"schema": "fem-project-1", **asdict(project)}, indent=2) + "\n"
    target = Path(path)
    stream = NamedTemporaryFile(dir=target.parent, delete=False, mode="w", encoding="utf-8")
    temp = Path(stream.name)
    try:
        with stream:
            stream.write(text)
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)


def _strings(value):
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ValueError("Expected a list of expressions or names.")
    return tuple(value)


def _records(rows, cls, *sequences):
    if not isinstance(rows, list):
        raise ValueError(f"Expected a list of {cls.__name__} records.")
    result = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"Invalid {cls.__name__} record.")
        for name, value in row.items():
            if name in sequences:
                row[name] = _strings(value)
            elif cls is Port and name == "mode":
                if type(value) is not int:
                    raise ValueError("Expected a whole number for the port mode.")
            elif cls is Port and name == "microstrip":
                if type(value) is not bool:
                    raise ValueError("Expected a boolean for the microstrip option.")
            elif not isinstance(value, str):
                raise ValueError(f"Expected text in {name}.")
        result.append(cls(**row))
    return tuple(result)


def _upgrade_metal_names(project):
    """Preserve legacy definitions when a formerly free name becomes a metal preset."""
    names = {item.name for item in project.materials}
    renamed = {}
    for name in names.intersection(_METALS) - {"Copper"}:
        # Copper was reserved even in the first version of the project format.
        target = f"{name} (custom)"
        suffix = 2
        while target in names:
            target = f"{name} (custom {suffix})"
            suffix += 1
        renamed[name] = target
    if not renamed:
        return project

    def reassign(records):
        return tuple(
            replace(item, material=renamed.get(item.material, item.material)) for item in records
        )

    return replace(
        project,
        materials=tuple(replace(m, name=renamed.get(m.name, m.name)) for m in project.materials),
        profiles=reassign(project.profiles),
        features=reassign(project.features),
        boundaries=reassign(project.boundaries),
    )


def load_project(path):
    """Read only our versioned data schema. Projects contain no executable Python."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.pop("schema", None) != "fem-project-1":
            raise ValueError("Expected a fem-project-1 file.")
        settings = data.pop("settings")
        if not isinstance(settings, dict):
            raise ValueError("Expected project settings.")
        _require_antenna(settings.get("family", "Antenna"))
        # Earlier antenna projects also stored an unused cavity wall setting.
        settings.pop("boundary", None)
        # Previously saved radiation boxes already include the PML. Keep their
        # original coordinates and reference frequency until the user opts in.
        settings.setdefault("auto_domain", False)
        materials = data.pop("materials")
        project = Project(
            parameters=_records(data.pop("parameters"), Parameter),
            materials=_records(materials, Material),
            features=_records(data.pop("features"), Feature, "values", "inputs"),
            settings=Settings(**settings),
            domain=_strings(data.pop("domain")),
            ports=_records(data.pop("ports"), Port, "aperture", "gap"),
            boundaries=_records(data.pop("boundaries", []), Boundary),
            planes=_records(data.pop("planes", []), WorkPlane),
            profiles=_records(data.pop("profiles", []), Profile, "values"),
        )
        if data:
            raise ValueError("Unknown project fields.")
        if all("conductivity" not in row for row in materials):
            project = _upgrade_metal_names(project)
        validate(project)
        return project
    except (KeyError, TypeError, ValueError, RecursionError) as exc:
        raise ValueError(f"Invalid project file: {exc}") from exc
