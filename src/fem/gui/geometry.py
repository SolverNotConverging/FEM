"""Planar sketches, sheets and linked extrusions, independent of Qt and the display mesh."""

from dataclasses import dataclass
from math import isfinite

from fem import shapes
from ._expressions import python_expression, resolve_expression


@dataclass(frozen=True)
class WorkPlane:
    name: str
    axis: str
    offset: str


@dataclass(frozen=True)
class Profile:
    name: str
    plane: str
    kind: str
    values: tuple[str, ...]
    material: str
    placement: str = "Center"


def resolve_profiles(project, parameters):
    planes = {plane.name for plane in project.planes}
    for plane in project.planes:
        if plane.axis not in ("x", "y", "z"):
            raise ValueError(f"{plane.name} needs an x, y or z normal.")
        resolve_expression(plane.offset, parameters)
    profiles = {}
    for sketch in project.profiles:
        if sketch.plane not in planes:
            raise ValueError(f"{sketch.name} needs work plane {sketch.plane!r}.")
        values = tuple(resolve_expression(t, parameters) for t in sketch.values)
        if sketch.kind == "Rectangle" and len(values) == 4:
            w, h, u, v = values
            if sketch.placement not in ("Center", "Corner") or min(w, h) <= 0:
                raise ValueError("Check the rectangle base and positive dimensions.")
            if sketch.placement == "Center":
                u, v = u - w / 2, v - h / 2
            shape = shapes.Rectangle(bounds=tuple(x * 1e-3 for x in (u, u + w, v, v + h)))
        elif sketch.kind == "Circle" and len(values) == 3:
            radius, u, v = values
            shape = shapes.Circle(center=(u * 1e-3, v * 1e-3), radius=radius * 1e-3)
        elif sketch.kind == "Polygon" and len(values) >= 6 and len(values) % 2 == 0:
            shape = shapes.Polygon(
                points=tuple(
                    (x * 1e-3, y * 1e-3) for x, y in zip(values[::2], values[1::2], strict=True)
                )
            )
        else:
            raise ValueError(f"{sketch.name} needs a valid rectangle, circle or polygon.")
        profiles[sketch.name] = shape
    return profiles


def sketch_plane(project, name):
    sketch = next((s for s in project.profiles if s.name == name), None)
    if sketch is None:
        raise ValueError(f"Missing profile {name!r}.")
    return next(p for p in project.planes if p.name == sketch.plane)


def layer_positions(project, parameters):
    """Accumulate thickness in mm, including when consecutive layers use different profiles."""
    result = {}
    planes = {p.name: p for p in project.planes}
    referenced = {s.name: planes[s.plane] for s in project.profiles}
    for item in project.features:
        if item.kind not in ("Extrude", "Sheet"):
            continue
        plane = referenced.get(item.profile)
        if plane is None:
            raise ValueError(f"{item.name} needs profile {item.profile!r}.")
        start = resolve_expression(item.values[0], parameters)
        height = 0 if item.kind == "Sheet" else resolve_expression(item.values[1], parameters)
        if item.support:
            support = result.get(item.support)
            if support is None or support[0] != plane or support[1] == support[2]:
                raise ValueError(f"{item.name} needs an earlier layer on {plane.name} as support.")
            origin = support[2]
        else:
            origin = resolve_expression(plane.offset, parameters)
        if not isfinite(origin + start + height):
            raise ValueError(f"{item.name} needs finite coordinates.")
        if item.kind == "Extrude" and height <= 0:
            raise ValueError(f"{item.name} needs positive thickness.")
        result[item.name] = (plane, origin + start, origin + start + height)
    return result


def layer_shape(item, profiles, positions):
    plane, lo, hi = positions[item.name]
    section = profiles[item.profile]
    if item.kind == "Sheet":
        return shapes.Sheet(shape=section, axis=plane.axis, position=lo * 1e-3)
    # Rectangle prisms are axis-aligned boxes even on a vertical plane. Construct
    # them directly so the solver can address their global faces without rotation.
    if isinstance(section, shapes.Rectangle):
        bounds = list(section.bounds)
        axis = 2 * "xyz".index(plane.axis)
        bounds[axis:axis] = (lo * 1e-3, hi * 1e-3)
        return shapes.Box(bounds=tuple(bounds))
    span = (-hi, -lo) if plane.axis == "y" else (lo, hi)
    shape = shapes.Extrusion(shape=section, z_range=tuple(v * 1e-3 for v in span))
    if plane.axis == "x":
        return shape.rotated(angle=120, axis=(1, 1, 1))
    if plane.axis == "y":
        return shape.rotated(angle=90, axis=(1, 0, 0))
    return shape


def geometry_script(project):
    """Emit plain Python with the same mm arithmetic as in the workbench."""
    lines = ["", "# Work planes and sketches", "planes = {}", "profiles = {}"]
    for plane in project.planes:
        lines.append(f"planes[{plane.name!r}] = {python_expression(plane.offset)}")
    for sketch in project.profiles:
        vals = [f"({python_expression(v)})" for v in sketch.values]
        if sketch.kind == "Rectangle":
            w, h, u, v = vals
            if sketch.placement == "Center":
                u, v = f"({u} - {w}/2)", f"({v} - {h}/2)"
            shape = f"Rectangle(bounds=({u}*mm, ({u}+{w})*mm, {v}*mm, ({v}+{h})*mm))"
        elif sketch.kind == "Circle":
            r, u, v = vals
            shape = f"Circle(center=({u}*mm, {v}*mm), radius={r}*mm)"
        else:
            pts = ", ".join(f"({u}*mm, {v}*mm)" for u, v in zip(vals[::2], vals[1::2], strict=True))
            shape = f"Polygon(points=({pts}))"
        lines.append(f"profiles[{sketch.name!r}] = fem.shapes.{shape}")
    if any(f.kind in ("Extrude", "Sheet") for f in project.features):
        lines.extend(
            ["", "# Layer ranges measured along the work plane normal in mm", "layers = {}"]
        )
    for f in project.features:
        if f.kind not in ("Extrude", "Sheet"):
            continue
        plane = sketch_plane(project, f.profile)
        start = python_expression(f.values[0])
        top = "base" if f.kind == "Sheet" else f"base + ({python_expression(f.values[1])})"
        origin = f"layers[{f.support!r}][1]" if f.support else f"planes[{plane.name!r}]"
        lines.extend([f"base = {origin} + ({start})", f"layers[{f.name!r}] = (base, {top})"])
    return lines


def layer_script(item, project):
    plane = sketch_plane(project, item.profile)
    profile = f"profiles[{item.profile!r}]"
    extent = f"layers[{item.name!r}]"
    lo, hi = f"{extent}[0]*mm", f"{extent}[1]*mm"
    if item.kind == "Sheet":
        return f"fem.shapes.Sheet(shape={profile}, axis={plane.axis!r}, position={lo})"
    if next(p.kind for p in project.profiles if p.name == item.profile) == "Rectangle":
        bounds = [f"{profile}.bounds[{i}]" for i in range(4)]
        i = 2 * "xyz".index(plane.axis)
        bounds[i:i] = [lo, hi]
        return "fem.shapes.Box(bounds=(" + ", ".join(bounds) + "))"
    span = f"(-{hi}, -{lo})" if plane.axis == "y" else f"({lo}, {hi})"
    shape = f"fem.shapes.Extrusion(shape={profile}, z_range={span})"
    return (
        shape
        + {
            "z": "",
            "x": ".rotated(angle=120, axis=(1,1,1))",
            "y": ".rotated(angle=90, axis=(1,0,0))",
        }[plane.axis]
    )
