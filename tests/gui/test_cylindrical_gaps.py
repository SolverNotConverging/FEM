"""Cylindrical discrete feeds, linked end caps and editable Python exports."""

from dataclasses import replace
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
    automatic_gap_circle,
    build_solver,
    gap_circle,
    load_project,
    python_source,
    save_project,
    validate,
)


def _dipole(axis="z"):
    return Project(
        parameters=(Parameter("r", "2"), Parameter("sep", "2"), Parameter("shift", "0")),
        planes=(WorkPlane("plane", axis, "0"),),
        profiles=(
            Profile("pin", "plane", "Circle", ("r", "2", "-3"), "PEC"),
            Profile("cap", "plane", "Circle", ("3", "2+shift", "-3"), "PEC"),
        ),
        features=(
            Feature("A", "Extrude", ("-4", "4"), "PEC", profile="pin"),
            Feature("B", "Extrude", ("sep", "4"), "PEC", profile="cap"),
        ),
        ports=(
            Port(
                "feed", axis, kind="Lumped", shape="Circle", solid="A", face=axis + "+", other="B"
            ),
        ),
        settings=Settings(size="8", backend="cpu"),
    )


def _replay(source, tmp_path):
    assert "fem.gui" not in source
    path = tmp_path / "feed.py"
    path.write_text(source, encoding="utf-8")
    return runpy.run_path(str(path))["solver"]._ports["feed"]


@pytest.mark.parametrize("axis", "xyz")
@pytest.mark.parametrize("placement", ("manual", "linked", "automatic"))
def test_cylinder_replay_retains_units_orientation_and_expressions(axis, placement, tmp_path):
    project = _dipole(axis)
    port = project.ports[0]
    if placement != "automatic":
        port = replace(port, aperture=("2", "-3", "r"))
    if placement == "manual":
        port = replace(port, solid="", other="", face="", gap=("0", "sep"))
    project = replace(project, ports=(port,))
    path = tmp_path / "feed.json"
    save_project(project, path)
    assert load_project(path) == project
    model = validate(project)
    i = 2 * "xyz".index(axis)
    expected = [0, 4, -5, -1]
    expected[i:i] = [0, 2]
    assert model.circles["feed"] == pytest.approx((0.002, -0.003, 0.002))
    assert model.gaps["feed"] == pytest.approx(np.array(expected) * 1e-3)
    source = python_source(project).replace("p_r = 2.0", "p_r = 1.5")
    replay = _replay(source.replace("p_sep = 2.0", "p_sep = 3.0"), tmp_path)
    expected = [0.5, 3.5, -4.5, -1.5]
    expected[i:i] = [0, 3]
    assert replay.axis == axis
    assert replay.bounds == pytest.approx(np.array(expected) * 1e-3)
    assert isinstance(replay.gap if axis == "z" else replay.gap.shape, fem.shapes.Cylinder)


def test_circular_sheet_clips_to_flat_conductor_edge(tmp_path):
    project = _dipole()
    disk = Feature("A", "Sheet", ("0",), "Copper", profile="pin")
    flat = Feature("B", "Block", ("6", "8", "0", "0", "-3", "sep"), "PEC", placement="Center")
    project = replace(project, features=(disk, flat))
    model = validate(project)
    assert gap_circle(model.shapes["A"])[0] == "z"
    assert gap_circle(model.shapes["B"]) is None
    expected = (0.002, -0.003, 0.001)
    assert automatic_gap_circle(*model.shapes.values()) == pytest.approx(expected)
    assert model.circles["feed"] == pytest.approx(expected)
    assert _replay(python_source(project), tmp_path).gap.radius == pytest.approx(expected[-1])
    flat_bottom = replace(flat, name="A", values=("6", "8", "0", "0", "-3", "0"))
    project = replace(project, features=(flat_bottom, flat))
    with pytest.raises(ValueError, match="round terminal"):
        validate(project)
    port = replace(project.ports[0], aperture=("2", "-3", "1"))
    project = replace(project, ports=(port,))
    assert validate(project).circles["feed"] == pytest.approx(expected)
    assert _replay(python_source(project), tmp_path).gap.radius == pytest.approx(expected[-1])


def test_rotated_primitive_caps_use_the_true_radius(tmp_path):
    project = _dipole()
    project = replace(
        project,
        planes=(),
        profiles=(),
        features=(
            Feature("lower", "Cylinder", ("2", "-3", "r", "-4", "0"), "PEC"),
            Feature("upper", "Cylinder", ("2", "-3", "3", "sep", "6"), "PEC"),
            Feature("A", "Rotate", ("45",), "PEC", ("lower",)),
            Feature("B", "Rotate", ("45",), "PEC", ("upper",)),
        ),
    )
    center = np.asarray((5, -1)) * 1e-3 / np.sqrt(2)
    assert validate(project).circles["feed"] == pytest.approx((*center, 0.002))
    replay = _replay(python_source(project).replace("p_r = 2.0", "p_r = 4.0"), tmp_path)
    assert replay.gap.center == pytest.approx(center)
    assert replay.gap.radius == pytest.approx(0.003)


def test_diameter_is_checked_against_real_disk_and_follows_parameter_edits(tmp_path):
    project = _dipole()
    # The disk fits within both bounding boxes but overhangs A's curved edge.
    port = replace(project.ports[0], aperture=("2.8", "-2.2", "1"))
    with pytest.raises(ValueError, match="fit entirely on A"):
        validate(replace(project, ports=(port,)))
    source = python_source(project)
    with pytest.raises(ValueError, match="coaxial"):
        _replay(source.replace("p_shift = 0.0", "p_shift = 1.0"), tmp_path)
    project = replace(project, parameters=(*project.parameters[:2], Parameter("shift", "1")))
    with pytest.raises(ValueError, match="coaxial"):
        validate(project)
    port = replace(port, aperture=("2.5", "-3", "1"))
    project = replace(project, ports=(port,))
    assert validate(project).circles["feed"] == pytest.approx((0.0025, -0.003, 0.001))
    with pytest.raises(ValueError, match="fit entirely"):
        _replay(python_source(project).replace("p_shift = 1.0", "p_shift = 3.0"), tmp_path)


def test_reject_malformed_limits_and_incompatible_faces():
    project = _dipole()
    port = project.ports[0]
    manual = Port("feed", "z", kind="Lumped", shape="Circle", gap=("0", "sep"))
    for invalid in (
        manual,
        replace(manual, aperture=("0", "0", "0")),
        replace(manual, aperture=("0", "0", "1"), gap=("sep", "0")),
        replace(manual, aperture=("0", "0", "1"), gap=("0",)),
        replace(port, axis="x", face="x+"),
        replace(port, face="z-"),
        replace(port, solid="B", other="A"),
        replace(port, gap=("0", "sep")),
        replace(port, other="missing"),
    ):
        with pytest.raises(ValueError):
            validate(replace(project, ports=(invalid,)))
    dielectric = replace(project.features[0], material="Air")
    with pytest.raises(ValueError, match="conductor"):
        validate(replace(project, features=(dielectric, project.features[1])))


@pytest.mark.gmsh
@pytest.mark.parametrize("axis", "xyz")
def test_cylindrical_mesh_has_cells_and_mated_conductors(axis):
    project = _dipole(axis)
    solver = build_solver(project)
    assert solver._ports["feed"].bounds == pytest.approx(validate(project).gaps["feed"])
    assert len(solver.mesh_data.metadata["port_gap_cells"]["feed"])
    _, _, sections, _ = solver._prepare(solver.frequency)
    assert sections["feed"].nnz
