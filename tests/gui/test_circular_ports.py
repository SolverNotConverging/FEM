"""Round-trip circular waveguide ports and preview a cylindrical vacuum guide."""

from dataclasses import replace
import json
import runpy

import numpy as np
import pytest

import fem
from fem.gui.project import (
    Feature,
    Parameter,
    Port,
    Profile,
    Project,
    Settings,
    WorkPlane,
    antenna_project,
    build_solver,
    load_project,
    port_circle,
    python_source,
    save_project,
    validate,
)


def _guide():
    return Project(
        parameters=(Parameter("r", "10"), Parameter("h", "24")),
        materials=(),
        features=(
            Feature(
                "Cylinder1",
                "Cylinder",
                ("r+2", "h+4", "3", "-2", "-h/2-2"),
                "PEC",
                placement="Base",
            ),
            Feature(
                "Cylinder2", "Cylinder", ("r", "h", "3", "-2", "-h/2"), "Vacuum", placement="Base"
            ),
        ),
        domain=("-50", "50", "-50", "50", "-50", "50"),
        settings=Settings(family="Antenna", frequency="12", size="5", modes=2),
        ports=(
            Port("input", "z", solid="Cylinder2", face="z-", shape="Circle"),
            # A linked cylinder also determines the shape when the field is omitted.
            Port("output", "z", solid="Cylinder2", face="z+", amplitude="0"),
        ),
    )


def _edited_ports(project, tmp_path):
    source = python_source(project).replace("p_r = 10.0", "p_r = 11.0")
    script = tmp_path / "circular.py"
    script.write_text(source, encoding="utf-8")
    return runpy.run_path(str(script))["solver"]._ports


def test_linked_caps_and_manual_apertures_match_after_replay(tmp_path):
    project = _guide()
    manual = Port("manual", "z", "h/2", ("3", "-2", "r"), shape="Circle")
    project = replace(project, ports=(*project.ports, manual))
    path = tmp_path / "guide.fem.json"
    save_project(project, path)
    assert load_project(path) == project
    model = validate(project)
    replay = _edited_ports(project, tmp_path)
    for name, position in (("input", -0.012), ("output", 0.012), ("manual", 0.012)):
        assert model.circles[name] == pytest.approx((0.003, -0.002, 0.010))
        pos, bounds, amplitude = model.ports[name]
        assert pos == pytest.approx(position)
        assert bounds == pytest.approx((-0.007, 0.013, -0.012, 0.008))
        assert amplitude == (0 if name == "output" else 1)
        section = replay[name].cross_section
        assert isinstance(section, fem.shapes.Circle)
        assert section.center == pytest.approx((0.003, -0.002))
        assert section.radius == pytest.approx(0.011)
        assert replay[name].position == pytest.approx(position)


@pytest.mark.parametrize("axis", "xyz")
def test_linked_extruded_circle_uses_transverse_axes(axis, tmp_path):
    project = replace(
        _guide(),
        planes=(WorkPlane("cross section", axis, "-7"),),
        profiles=(Profile("profile", "cross section", "Circle", ("r", "2", "-5"), "Air"),),
        features=(Feature("Guide", "Extrude", ("1", "h"), "Air", profile="profile"),),
        ports=(Port("face", axis, solid="Guide", face=axis + "+"),),
    )
    model = validate(project)
    normal, center, radius = port_circle(model.shapes["Guide"])
    assert normal == axis
    assert center == pytest.approx((0.002, -0.005))
    assert radius == pytest.approx(0.010)
    assert model.ports["face"][0] == pytest.approx(0.018)
    port = _edited_ports(project, tmp_path)["face"]
    assert port.position == pytest.approx(0.018)
    assert port.cross_section.center == pytest.approx(center)
    assert port.cross_section.radius == pytest.approx(0.011)


def test_rotated_cap_preserves_radius_and_rejects_oblique_normals(tmp_path):
    project = _guide()
    move = Feature("Moved", "Rotate", ("45",), "Vacuum", ("Cylinder2",))
    project = replace(
        project,
        features=(*project.features, move),
        ports=(Port("face", "z", solid="Moved", face="z+"),),
    )
    model = validate(project)
    x, y = (np.array([5, 1]) / np.sqrt(2)) * 1e-3
    assert model.circles["face"] == pytest.approx((x, y, 0.010))
    port = _edited_ports(project, tmp_path)["face"]
    assert port.cross_section.center == pytest.approx((x, y))
    assert port.cross_section.radius == pytest.approx(0.011)
    tilted = model.shapes["Moved"].rotated(angle=45, axis=(1, 0, 0))
    assert port_circle(tilted) is None


def test_invalid_circular_port_placement():
    project = _guide()
    port = project.ports[0]
    for invalid in (
        replace(port, solid="Cylinder1"),
        replace(port, axis="x", face="x-"),
        replace(port, solid="missing"),
        replace(port, shape="Ellipse"),
        Port("bad", "z", "0", ("1", "2"), shape="Circle"),
        Port("bad", "z", "0", ("1", "2", "0"), shape="Circle"),
        Port("bad", "z", kind="Lumped", shape="Circle", gap=project.domain),
    ):
        with pytest.raises(ValueError):
            validate(replace(project, ports=(invalid,)))
    with pytest.raises(ValueError, match="cylinder"):
        validate(replace(antenna_project(), ports=(replace(port, solid="Fill"),)))


def test_legacy_json_defaults_to_rectangular_ports(tmp_path):
    path = tmp_path / "old.fem.json"
    save_project(antenna_project(), path)
    legacy = json.loads(path.read_text(encoding="utf-8"))
    for row in legacy["ports"]:
        del row["shape"]
    path.write_text(json.dumps(legacy), encoding="utf-8")
    project = load_project(path)
    assert project == antenna_project()
    assert not validate(project).circles


@pytest.mark.gmsh
def test_circular_guide_previews_transverse_modes():
    solver = build_solver(_guide())
    modes = solver.solve_port_modes(port="input", backend="cpu")
    assert len(modes) >= 2
    assert modes.frequency == 12e9
    assert modes.neff[0].real > 0
    assert np.isfinite(modes.neff).all()
