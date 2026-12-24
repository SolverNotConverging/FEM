"""Project persistence, parametric history and independent FEM script replay."""

from dataclasses import replace
import json
import runpy
import sys

import numpy as np
import pytest

import fem
from fem.gui.patch import patch_project
from fem.gui.project import (
    Boundary,
    Feature,
    Material,
    Parameter,
    Port,
    Profile,
    Project,
    Settings,
    WorkPlane,
    antenna_project,
    build_solver,
    load_project,
    python_source,
    resolve_expression,
    save_project,
    solve,
    validate,
)
from tests.gui.models import insert_project


def test_empty_project_defaults_to_antenna_with_automatic_radiation_box(tmp_path):
    project = Project()
    assert project.settings == Settings()
    assert project.settings.family == "Antenna"
    assert project.settings.size == "Physics:Coarse"
    assert project.settings.modes == 1
    assert project.settings.backend == "auto"
    model = validate(project)
    assert not model.roots and not model.ports and not model.gaps
    assert model.monitor and model.physical_domain and model.pml_thickness > 0
    path = tmp_path / "empty.json"
    save_project(project, path)
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["settings"]["family"] == "Antenna"
    assert "boundary" not in record["settings"]
    assert load_project(path) == project


def test_legacy_antenna_ignores_obsolete_wall_field(tmp_path):
    project = antenna_project()
    path = tmp_path / "guide.json"
    save_project(project, path)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["settings"]["boundary"] = "PMC"
    path.write_text(json.dumps(data), encoding="utf-8")
    assert load_project(path) == project


def test_incompatible_studies_are_rejected_without_converting_geometry(tmp_path):
    project = insert_project()
    path = tmp_path / "old.json"
    save_project(project, path)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["settings"].update(family="Eigenfrequency", boundary="PEC")
    path.write_text(json.dumps(data), encoding="utf-8")
    original = path.read_bytes()
    with pytest.raises(
        ValueError, match=r"antenna projects only.*EigenfrequencySolver3D.*fem view result\.h5"
    ):
        load_project(path)
    unsupported = replace(project, settings=Settings(family="Eigenfrequency"))
    for action in (validate, python_source, build_solver):
        with pytest.raises(ValueError, match="antenna projects only"):
            action(unsupported)
    with pytest.raises(ValueError, match="antenna projects only"):
        save_project(unsupported, path)
    assert path.read_bytes() == original


def _fed_blocks():
    """A gap feed between two layers, with one coated face on each arm."""
    return Project(
        parameters=(Parameter("gap", "2"), Parameter("start", "7.5")),
        materials=(Material("Film", kind="Impedance", resistance="0.25", reactance="-0.1"),),
        features=(
            Feature("A", "Extrude", ("0", "8"), "PEC", profile="Pad"),
            Feature("B", "Extrude", ("gap", "8"), "Copper", profile="Pad", support="A"),
        ),
        planes=(WorkPlane("Base", "z", "-8-gap/2"),),
        profiles=(Profile("Pad", "Base", "Rectangle", ("3", "3", "0", "0"), "PEC"),),
        domain=("-35", "35", "-35", "35", "-35", "35"),
        settings=Settings(
            family="Antenna",
            size="Physics:Extremely coarse",
            frequency="start",
            sweep_stop="start+0.5",
            sweep_points=2,
        ),
        ports=(
            Port(
                "Feed",
                "z",
                kind="Lumped",
                impedance="75",
                phase="35",
                gap=("-1.5", "1.5", "-1.5", "1.5", "-gap/2", "gap/2"),
            ),
        ),
        boundaries=(Boundary("Left", "A", "x+", "Film"), Boundary("Right", "B", "x+", "Film")),
    )


@pytest.mark.gmsh
def test_impedance_faces_gap_and_sweep_replay_on_physics_mesh(tmp_path):
    project = _fed_blocks()
    project = replace(project, settings=replace(project.settings, geometry_order=3))
    path = tmp_path / "fed.fem.json"
    save_project(project, path)
    assert load_project(path) == project
    model = validate(project)
    assert model.ports == {}
    assert model.gaps["Feed"][4:] == (model.shapes["A"].bounds[5], model.shapes["B"].bounds[4])
    script = tmp_path / "fed.py"
    script.write_text(python_source(project), encoding="utf-8")
    assert "geometry_order=3" in script.read_text(encoding="utf-8")
    replay = runpy.run_path(str(script))
    assert replay["solids"] == model.shapes
    np.testing.assert_array_equal(replay["frequencies"], [7.5e9, 8e9])
    assert replay["material_1"].impedance == 0.25 - 0.1j
    solver = build_solver(project)
    assert solver.frequency == replay["solver"].frequency == 8e9
    assert solver.mesh_data.info["mesh_preset"] == "extremely coarse"
    assert solver.mesh_data.info["geometry_order"] == 3
    assert set(solver.mesh_data.metadata["face_impedance_facets"]) == {1, 2}
    assert len(solver.mesh_data.metadata["port_gap_cells"]["Feed"])


def test_invalid_material_boundary_port_and_sweep_are_rejected():
    project = _fed_blocks()
    left = project.boundaries[0]
    for invalid in (
        replace(project, materials=(replace(project.materials[0], resistance="-1"),)),
        replace(project, boundaries=(left, replace(left, name="Also left"))),
        replace(project, boundaries=(replace(left, face="z"),)),
        replace(project, boundaries=(replace(left, material="PEC"),)),
        replace(project, boundaries=(replace(left, solid="Pad"),)),
        replace(project, ports=(replace(project.ports[0], gap=("0", "1")),)),
        replace(project, ports=(replace(project.ports[0], impedance="0"),)),
        replace(project, settings=replace(project.settings, sweep_stop="start")),
        replace(project, settings=replace(project.settings, sweep_points=1)),
        replace(project, settings=replace(project.settings, size="Physics:Unknown")),
        replace(project, settings=replace(project.settings, geometry_order=4)),
        replace(project, features=(replace(project.features[0], support="B"), project.features[1])),
    ):
        with pytest.raises(ValueError):
            validate(invalid)


@pytest.mark.parametrize(
    "text",
    ["", "1e999", "1/0", "True", "2 ** 1000000", "missing", "a.__class__", "a[0]", "max(1, 2)"],
)
def test_reject_non_arithmetic_and_undefined_expressions(text):
    with pytest.raises(ValueError):
        resolve_expression(text, {"a": 5})


def test_dimensional_expressions_and_cycles():
    project = insert_project()
    derived = Parameter("radius", "(dia**2)**0.5 / 2")
    project = replace(
        project, parameters=(*project.parameters[:-1], derived, Parameter("dia", "14"))
    )
    resolved = validate(project)
    assert resolved.parameters["radius"] == 7
    assert resolved.shapes["Bore"].radius == pytest.approx(0.007)
    assert resolved.roots == ("Insert",)
    assert not resolved.shapes["Insert"].contains(0, 0, 0.01)
    assert resolved.shapes["Insert"].contains(0.009, 0, 0.01)
    source = python_source(project)
    assert source.index("p_dia =") < source.index("p_radius =")
    with pytest.raises(ValueError, match="Circular"):
        validate(replace(project, parameters=(derived, Parameter("dia", "radius*2"))))


@pytest.mark.parametrize(
    "kind,placement,values,bounds,changed",
    [
        (
            "Block",
            "Corner",
            ("width/2", "8", "4", "-width/4", "-4", "2"),
            (-12, 12, -4, 4, 2, 6),
            (-8, 8, -4, 4, 2, 6),
        ),
        (
            "Block",
            "Center",
            ("width/2", "8", "4", "3", "-4", "2"),
            (-9, 15, -8, 0, 0, 4),
            (-5, 11, -8, 0, 0, 4),
        ),
        (
            "Cylinder",
            "Base",
            ("width/8", "width/2", "1", "-4", "3"),
            (-5, 7, -10, 2, 3, 27),
            (-3, 5, -8, 0, 3, 19),
        ),
    ],
)
def test_parameterised_placement_replays_with_edited_width(
    kind, placement, values, bounds, changed, tmp_path
):
    feature = Feature("placed", kind, values, "Ceramic", placement=placement)
    project = replace(insert_project(), features=(feature,))
    actual = validate(project).shapes["placed"]
    np.testing.assert_allclose(actual.bounds, np.array(bounds) * 1e-3)
    script = tmp_path / "geometry.py"
    source = python_source(project)
    script.write_text(source, encoding="utf-8")
    assert runpy.run_path(str(script))["solids"]["placed"] == actual
    script.write_text(source.replace("p_width = 48.0", "p_width = 32.0"), encoding="utf-8")
    edited = runpy.run_path(str(script))["solids"]["placed"]
    np.testing.assert_allclose(edited.bounds, np.array(changed) * 1e-3)


def test_legacy_bounds_match_placed_antenna_geometry(tmp_path):
    project = insert_project()
    path = tmp_path / "legacy.json"
    save_project(project, path)
    data = json.loads(path.read_text(encoding="utf-8"))
    block, bore, _ = data["features"]
    for step in data["features"]:
        step.pop("placement", None)
    block.update(kind="Brick", values=["-width/2", "width/2", "-depth/2", "depth/2", "0", "height"])
    bore.update(values=["0", "0", "radius", "-1", "height+1"])
    path.write_text(json.dumps(data), encoding="utf-8")
    legacy = load_project(path)
    old = validate(legacy)
    new = validate(project)
    assert old == new
    script = tmp_path / "legacy.py"
    script.write_text(python_source(legacy), encoding="utf-8")
    assert runpy.run_path(str(script))["solids"] == old.shapes


@pytest.mark.parametrize(
    "kind,placement,values,reason",
    [
        ("Block", "Center", ("1", "0", "2", "0", "0", "0"), "positive"),
        ("Block", "Corner", ("1", "4", "-1", "0", "0", "0"), "positive"),
        ("Cylinder", "Base", ("0", "1", "0", "0", "0"), "positive"),
        ("Cylinder", "Base", ("1", "-1", "0", "0", "0"), "positive"),
        ("Block", "", ("1", "2", "3", "0", "0", "0"), "placement"),
        ("Cylinder", "Center", ("1", "2", "0", "0", "0"), "placement"),
        ("Sphere", "Base", ("1", "2", "3", "4"), "placement"),
    ],
)
def test_invalid_placement(kind, placement, values, reason):
    feature = Feature("bad", kind, values, "Ceramic", placement=placement)
    with pytest.raises(ValueError, match=reason):
        validate(replace(insert_project(), features=(feature,)))


@pytest.mark.parametrize("op", ["Unite", "Intersect"])
def test_transforms_and_booleans_replay_as_public_shapes(op, tmp_path):
    project = replace(
        insert_project(),
        features=(
            Feature("a", "Sphere", ("2", "0", "5", "4"), "PEC"),
            Feature("b", "Rotate", ("90",), "PEC", ("a",)),
            Feature("c", "Translate", ("1", "0", "0"), "PEC", ("b",)),
            Feature("d", "Sphere", ("0", "0", "5", "4"), "PEC"),
            Feature("Bob's solid", op, (), "PEC", ("c", "d")),
        ),
    )
    resolved = validate(project)
    assert resolved.roots == ("Bob's solid",)
    np.testing.assert_allclose(resolved.shapes["c"].bounds, np.array([-3, 5, -2, 6, 1, 9]) * 1e-3)
    script = tmp_path / "example.py"
    script.write_text(python_source(project), encoding="utf-8")
    assert runpy.run_path(str(script))["solids"] == resolved.shapes
    duplicate = Feature("again", "Rotate", ("30",), "PEC", ("a",))
    with pytest.raises(ValueError, match="already used"):
        validate(replace(project, features=(*project.features, duplicate)))


def test_invalid_edit_preserves_saved_file(tmp_path):
    project = insert_project()
    path = tmp_path / "example.fem.json"
    save_project(project, path)
    for invalid in (
        replace(project, parameters=(*project.parameters, Parameter("radius", "1"))),
        replace(project, materials=(Material("PEC", "5"),)),
        replace(project, settings=replace(project.settings, size="0")),
        replace(project, features=(replace(project.features[0], material="Missing"),)),
        replace(project, ports=(Port("Feed", "z", solid="Missing", face="z+"),)),
    ):
        with pytest.raises(ValueError):
            save_project(invalid, path)
        assert load_project(path) == project


def test_nesting_limit_applies_to_dependency_depth_not_history_length():
    project = insert_project()
    count = sys.getrecursionlimit() // 8 + 2
    blocks = tuple(replace(project.features[0], name=str(i)) for i in range(count))
    assert len(validate(replace(project, features=blocks)).roots) == count
    chain = tuple(
        Feature(str(i), "Rotate", ("1",), "Ceramic", (str(i - 1),)) for i in range(1, count)
    )
    with pytest.raises(ValueError, match="nested too deeply"):
        validate(replace(project, features=(blocks[0], *chain)))


@pytest.mark.parametrize(
    "changes",
    [
        {"schema": "unknown"},
        {"features": {}},
        {"ports": [{}]},
        {"domain": "123456"},
        {"settings": {"order": True}},
        {"settings": {"family": "bogus"}},
        {"parameters": [{"name": "x", "expression": "__import__('os')"}]},
    ],
)
def test_reject_malformed_projects(tmp_path, changes):
    path = tmp_path / "project.json"
    save_project(Project(), path)
    data = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps(data | changes), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid project"):
        load_project(path)


@pytest.mark.gmsh
@pytest.mark.slow
@pytest.mark.parametrize("template", [antenna_project, patch_project])
def test_exported_run_reproduces_project(template, tmp_path, monkeypatch):
    project = template()
    path = tmp_path / "study.fem.json"
    save_project(project, path)
    restored = load_project(path)
    assert restored == project
    source = python_source(restored)
    assert "fem.gui" not in source and "PySide" not in source
    script = tmp_path / "study.py"
    script.write_text(source, encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [str(script)])
    runpy.run_path(str(script), run_name="__main__")
    saved = fem.load(script.with_suffix(".h5"))
    reference = solve(project, build_solver(project))
    np.testing.assert_allclose(saved.s_parameters, reference.s_parameters, atol=1e-8)
    if template is patch_project:
        np.testing.assert_allclose(saved.frequencies, np.linspace(2.35e9, 2.55e9, 5))
        for case, expected in zip(saved, reference, strict=True):
            assert case.port_modes["Feed"][0].metadata["classification"] == "propagating"
            assert case.port_modes["Feed"].metadata["port_microstrip"]
            assert 0 < case.radiated_power < case.accepted_power
            assert 0 < case.metadata["port_rear_power_w"] < case.accepted_power
            accounted = case.radiated_power + sum(
                case.metadata[key] for key in ("port_rear_power_w", "bulk_loss_w", "surface_loss_w")
            )
            assert accounted == pytest.approx(case.accepted_power, rel=0.05)
            assert 0 < case.metadata["bulk_loss_w"] < case.accepted_power
            assert case.metadata["bulk_loss_w"] == pytest.approx(expected.metadata["bulk_loss_w"])
            for owner in (3, 4):
                losses = case.metadata["face_impedance_losses_w"][owner]
                assert losses["z+"] > 0 and losses["z-"] > 0
                assert sum(losses.values()) == pytest.approx(
                    expected.metadata["region_surface_losses_w"][owner]
                )
            assert case.metadata["surface_loss_w"] == pytest.approx(
                expected.metadata["surface_loss_w"]
            )
            np.testing.assert_array_equal(case.mesh_data.elements, saved[0].mesh_data.elements)
    with pytest.raises(SystemExit, match="2"):
        runpy.run_path(str(script), run_name="__main__")
