"""Render validated workbench projects as readable, editable Python simulations."""

from fem import shapes

from . import geometry
from ._expressions import python_expression as expr


def _length(text):
    return f"({expr(text)}) * mm"


def _pair(values):
    return f"({_length(values[0])}, {_length(values[1])})"


def _placed_pair(position, size, centered=False):
    pos, span = f"({expr(position)})", f"({expr(size)})"
    if centered:
        return f"(({pos} - {span} / 2) * mm, ({pos} + {span} / 2) * mm)"
    return f"({pos} * mm, ({pos} + {span}) * mm)"


def _shape(feature, sheet_blocks):
    values = feature.values
    parts = [f"solids[{name!r}]" for name in feature.inputs]
    if feature.kind in ("Block", "Brick"):
        if feature.kind == "Block":
            pairs = (
                _placed_pair(pos, size, feature.placement == "Center")
                for size, pos in zip(values[:3], values[3:], strict=True)
            )
        else:
            pairs = (_pair(values[i : i + 2]) for i in (0, 2, 4))
        bounds = ",\n    ".join(pairs)
        constructor = "conducting_block" if feature.name in sheet_blocks else "fem.shapes.Box"
        return f"{constructor}(bounds=(\n    {bounds},\n))"
    if feature.kind == "Cylinder":
        if feature.placement == "Base":
            radius, height, x, y, z = values
            z_range = _placed_pair(z, height)
        else:
            x, y, radius, z0, z1 = values
            z_range = _pair((z0, z1))
        return (
            f"fem.shapes.Cylinder(\n    center={_pair((x, y))}, radius={_length(radius)},\n"
            f"    z_range={z_range},\n)"
        )
    if feature.kind == "Sphere":
        center = ", ".join(map(_length, values[:3]))
        return f"fem.shapes.Sphere(center=({center}), radius={_length(values[3])})"
    if feature.kind == "Translate":
        return f"{parts[0]}.translated(offset=({', '.join(map(_length, values))}))"
    if feature.kind == "Rotate":
        return f"{parts[0]}.rotated(angle={expr(values[0])})"
    if feature.kind == "Subtract":
        return f"fem.shapes.Difference(shape={parts[0]}, tool={parts[1]})"
    kind = {"Unite": "Union", "Intersect": "Intersection"}[feature.kind]
    return f"fem.shapes.{kind}(shapes=({parts[0]}, {parts[1]}))"


def _material(name, materials):
    if name in materials:
        return materials[name]
    return "fem.materials." + (name if name == "PEC" else name.lower())


def _linked_circle(port, model, transverse):
    """Follow the primitive's radius through any translation or rotation."""
    solid = model.shapes[port.solid]
    transformed = isinstance(solid, shapes.Transformed)
    base = f"solids[{port.solid!r}]"
    while isinstance(solid, (shapes.Transformed, shapes.Extrusion)):
        solid = solid.shape
        base += ".shape"
    center = f"{base}.center"
    if transformed:
        coords = ", ".join(f"(face[{i}] + face[{i + 1}]) / 2" for i in transverse)
        center = f"({coords})"
    return f"fem.shapes.Circle(center={center}, radius={base}.radius)"


def _port(port, modes, model):
    lines = [""]
    index = 2 * "xyz".index(port.axis)
    transverse = tuple(i for i in (0, 2, 4) if i != index)
    if port.kind == "Lumped":
        if port.solid:
            pairs = [_pair(port.aperture), _pair(port.aperture[2:])]
            pairs.insert(index // 2, f"(lower[{index + 1}], upper[{index}])")
            lines.extend(
                (
                    f"lower = solids[{port.solid!r}].bounds",
                    f"upper = solids[{port.other!r}].bounds",
                )
            )
        else:
            pairs = [_pair(port.gap[i : i + 2]) for i in (0, 2, 4)]
        lines.extend(("gap = fem.shapes.Box(bounds=(", *(f"    {p}," for p in pairs), "))"))
        if port.solid:
            lines.extend(
                (
                    "for face in (lower, upper):",
                    f"    for i in {transverse}:",
                    "        if gap.bounds[i] < face[i] - 1e-15 or gap.bounds[i+1] > face[i+1] + 1e-15:",
                    '            raise ValueError("The aperture must fit on both conductor faces.")',
                )
            )
        lines.extend(
            (
                "solver.add_discrete_port(",
                f"    name={port.name!r}, axis={port.axis!r}, gap=gap,",
                f"    impedance={expr(port.impedance)},",
            )
        )
    else:
        if port.solid:
            lines.append(f"face = solids[{port.solid!r}].bounds")
            position = f"face[{index + int(port.face.endswith('+'))}]"
            if port.name in model.circles:
                section = _linked_circle(port, model, transverse)
            else:
                area = ", ".join(f"face[{i}:{i + 2}]" for i in transverse)
                section = f"fem.shapes.Rectangle(bounds=({area}))"
        else:
            position = _length(port.position)
            if port.shape == "Circle":
                radius = _length(port.aperture[2])
                section = f"fem.shapes.Circle(center={_pair(port.aperture)}, radius={radius})"
            else:
                area = f"{_pair(port.aperture)}, {_pair(port.aperture[2:])}"
                section = f"fem.shapes.Rectangle(bounds=({area}))"
        lines.extend(
            (
                "solver.add_waveguide_port(",
                f"    name={port.name!r}, axis={port.axis!r}, position={position},",
                f"    cross_section={section},",
                f"    num_modes={modes}, mode={port.mode},",
            )
        )
        if port.microstrip:
            lines.append("    microstrip=True,")
    return [*lines, f"    amplitude={expr(port.amplitude)}, phase_deg={expr(port.phase)},", ")"]


def render_script(project, model, options, conductors):
    settings = project.settings
    lines = [
        '"""FEM simulation. Use --output FILE.h5 to select a new path and --view to inspect fields."""',
        "import argparse",
        "from pathlib import Path",
        "",
        *(["import numpy as np"] if settings.sweep_stop else []),
        "import fem",
        "",
        "# Parameters in display units (mm, GHz, degrees)",
        "mm = 1e-3",
    ]
    definitions = {p.name: p.expression for p in project.parameters}
    for key in model.parameters:
        lines.append(f"p_{key} = {expr(definitions[key])}")
    if settings.sweep_stop:
        lines.append(
            f"frequencies = np.linspace(({expr(settings.frequency)}) * 1e9, "
            f"({expr(settings.sweep_stop)}) * 1e9, {settings.sweep_points})"
        )
    lines.extend(("", "solver = fem.AntennaSolver3D("))
    if not settings.auto_domain:
        for i, axis in enumerate("xyz"):
            lines.append(f"    {axis}_range={_pair(project.domain[2 * i : 2 * i + 2])},")
    if settings.sweep_stop:
        lines.append("    frequency=frequencies[-1],")
        if settings.auto_domain:
            lines.append("    domain_frequency=frequencies[0],")
    else:
        lines.append(f"    frequency=({expr(settings.frequency)}) * 1e9,")
    if settings.pml_distance:
        lines.append(f"    pml_distance={_length(settings.pml_distance)},")
    lines.extend((")", ""))
    materials = {}
    for material in project.materials:
        name = f"material_{len(materials) + 1}"
        materials[material.name] = name
        if material.kind == "Impedance":
            lines.append(
                f"{name} = fem.materials.SurfaceImpedance(name={material.name!r}, "
                f"impedance=complex({expr(material.resistance)}, {expr(material.reactance)}))"
            )
        elif material.kind == "Conductor":
            lines.append(
                f"{name} = fem.materials.GoodConductor(name={material.name!r}, "
                f"conductivity={expr(material.conductivity)}, mu={expr(material.mu)})"
            )
        else:
            epsilon = expr(material.epsilon)
            if material.loss_tangent != "0":
                epsilon = f"({epsilon}) * (1 - 1j * ({expr(material.loss_tangent)}))"
            mu = "" if material.mu == "1" else f", mu={expr(material.mu)}"
            lines.append(f"{name} = fem.Material(name={material.name!r}, epsilon={epsilon}{mu})")
    if project.planes:
        lines.extend(geometry.geometry_script(project))
    sheet_blocks = {
        f.name for f in project.features if f.kind == "Block" and f.material in conductors
    }
    if sheet_blocks:
        lines.extend(
            (
                "",
                "def conducting_block(bounds):",
                "    # A single zero size makes a rectangular sheet.",
                "    for i, (lo, hi) in enumerate(bounds):",
                "        if lo == hi:",
                "            face = fem.shapes.Rectangle(bounds=bounds[:i] + bounds[i+1:])",
                "            return fem.shapes.Sheet(shape=face, axis='xyz'[i], position=lo)",
                "    return fem.shapes.Box(bounds=bounds)",
            )
        )
    lines.extend(("", "# Construction history", "solids = {}"))
    for feature in project.features:
        shape = (
            geometry.layer_script(feature, project)
            if feature.kind in ("Extrude", "Sheet")
            else _shape(feature, sheet_blocks)
        )
        lines.append(f"solids[{feature.name!r}] = {shape}")
    lines.extend(("", "# Assign the solids left after all operations"))
    roots = set(model.roots)
    for feature in project.features:
        if feature.name not in roots:
            continue
        material = _material(feature.material, materials)
        assignments = [
            f"{wall.face!r}: {_material(wall.material, materials)}"
            for wall in project.boundaries
            if wall.solid == feature.name
        ]
        faces = ", face_impedances={" + ", ".join(assignments) + "}" if assignments else ""
        lines.append(
            f"solver.add_geometry(shape=solids[{feature.name!r}], material={material}{faces})"
        )
    for port in project.ports:
        lines.extend(_port(port, settings.modes, model))
    thickness = _length(settings.pml_thickness) if settings.pml_thickness else '"auto"'
    lines.extend(
        ("", f"solver.add_pml(thickness={thickness})", 'solver.add_nf2ff(distance="auto")')
    )
    solve_args = ", ".join(f"{key}={value!r}" for key, value in options.items())
    if settings.size.startswith("Physics:"):
        size = f"preset={settings.size.removeprefix('Physics:')!r}"
    else:
        size = f"max_element_size={_length(settings.size)}"
    run = (
        f"solver.sweep(frequencies=frequencies, {solve_args})"
        if settings.sweep_stop
        else f"solver.solve({solve_args})"
    )
    waveguides = tuple(p.name for p in project.ports if p.kind == "Waveguide")
    lines.extend(
        (
            "",
            'if __name__ == "__main__":',
            "    parser = argparse.ArgumentParser()",
            '    parser.add_argument("--output", type=Path, default=Path(__file__).with_suffix(".h5"))',
            '    parser.add_argument("--view", action="store_true")',
        )
    )
    if waveguides:
        lines.extend(
            (
                f'    parser.add_argument("--port-modes", metavar="NAME", choices={waveguides!r},',
                '                        help="Save only the modes of one waveguide (%(choices)s).")',
                '    parser.add_argument("--frequency-ghz", type=float,',
                '                        help="Port mode frequency in GHz (default: solver frequency).")',
            )
        )
    lines.extend(
        (
            "    args = parser.parse_args()",
            "    if args.output.exists():",
            '        parser.error("Choose a new --output path to preserve the existing file.")',
        )
    )
    if waveguides:
        lines.extend(
            (
                "    frequency = solver.frequency",
                "    if args.frequency_ghz is not None:",
                "        if args.port_modes is None:",
                '            parser.error("--frequency-ghz requires --port-modes NAME.")',
                "        frequency = args.frequency_ghz * 1e9",
                '        if not 0 < frequency < float("inf"):',
                '            parser.error("Choose a positive, finite port frequency.")',
            )
        )
    lines.append(f"    solver.mesh({size}, element_order={settings.order})")
    if waveguides:
        lines.extend(
            (
                "    if args.port_modes is not None:",
                "        result = solver.solve_port_modes(",
                '            port=args.port_modes, frequency=frequency, backend="auto"',
                "        )",
                "    else:",
                f"        result = {run}",
            )
        )
    else:
        lines.append(f"    result = {run}")
    lines.extend(
        (
            "    result.save(args.output)",
            '    print(f"Saved {args.output}")',
            "    if args.view:",
            "        result.show()",
            "",
        )
    )
    return "\n".join(lines)
