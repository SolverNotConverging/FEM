"""Headless round trips for work planes, linked layers and the patch example."""

from dataclasses import replace
import json
import runpy

import numpy as np
import pytest

import fem
from fem.gui.patch import lumped_patch_project, patch_project
from fem.gui.project import (
    Feature,
    Parameter,
    Profile,
    Project,
    Settings,
    WorkPlane,
    load_project,
    python_source,
    save_project,
    validate,
)
from tests.gui.models import insert_project


def _layers(normal):
    return Project(
        parameters=(Parameter("depth", "2"),),
        materials=(),
        planes=(WorkPlane("Plane", normal, "depth"),),
        profiles=(
            Profile("Base", "Plane", "Rectangle", ("6", "8", "-5", "4"), "PEC", "Corner"),
            Profile("Round", "Plane", "Circle", ("depth", "-2", "8"), "PEC"),
            Profile(
                "L",
                "Plane",
                "Polygon",
                ("-6", "4", "3", "4", "3", "6", "-1", "6", "-1", "10", "-6", "10"),
                "PEC",
            ),
        ),
        features=(
            Feature("Slab", "Extrude", ("1", "depth"), "PEC", profile="Base"),
            Feature("Post", "Extrude", ("0.5", "3"), "PEC", profile="Round", support="Slab"),
            Feature("Cap", "Extrude", ("0", "4"), "PEC", profile="L", support="Post"),
        ),
        domain=("-20", "20", "-20", "20", "-20", "20"),
        settings=Settings(),
    )


def _round_trip(project, tmp_path):
    path = tmp_path / "layers.fem.json"
    save_project(project, path)
    loaded = load_project(path)
    assert loaded == project
    resolved = validate(loaded)
    script = tmp_path / "layers.py"
    script.write_text(python_source(loaded), encoding="utf-8")
    replayed = runpy.run_path(str(script))
    assert replayed["profiles"] == resolved.profiles
    assert replayed["solids"] == resolved.shapes
    return resolved, replayed


@pytest.mark.parametrize(
    "normal,slab,post,cap,inside,notch",
    [
        (
            "x",
            (3, 5, -5, 1, 4, 12),
            (5.5, 8.5, -4, 0, 6, 10),
            (8.5, 12.5, -6, 3, 4, 10),
            (10, -2, 9),
            (10, 1, 9),
        ),
        (
            "y",
            (-5, 1, 3, 5, 4, 12),
            (-4, 0, 5.5, 8.5, 6, 10),
            (-6, 3, 8.5, 12.5, 4, 10),
            (-2, 10, 9),
            (1, 10, 9),
        ),
        (
            "z",
            (-5, 1, 4, 12, 3, 5),
            (-4, 0, 6, 10, 5.5, 8.5),
            (-6, 3, 4, 10, 8.5, 12.5),
            (-2, 9, 10),
            (1, 9, 10),
        ),
    ],
)
def test_linked_layers_follow_global_axes(normal, slab, post, cap, inside, notch, tmp_path):
    model, replay = _round_trip(_layers(normal), tmp_path)
    assert replay["layers"] == {"Slab": (3, 5), "Post": (5.5, 8.5), "Cap": (8.5, 12.5)}
    for name, expected in (("Slab", slab), ("Post", post), ("Cap", cap)):
        np.testing.assert_allclose(model.shapes[name].bounds, np.array(expected) * 1e-3, atol=1e-16)
    assert model.shapes["Cap"].contains(*(np.array(inside) * 1e-3))
    assert not model.shapes["Cap"].contains(*(np.array(notch) * 1e-3))


def test_lumped_patch_board_contacts_follow_thickness_edit(tmp_path):
    project = lumped_patch_project()
    parameters = tuple(
        replace(p, expression="3.1") if p.name == "hs" else p for p in project.parameters
    )
    model, replay = _round_trip(replace(project, parameters=parameters), tmp_path)
    ground, laminate, patch = (
        model.shapes[name].bounds for name in ("Ground", "Laminate", "Patch")
    )
    assert ground[5] == laminate[4] == model.gaps["Feed"][4] == 0
    assert laminate[5] == patch[4] == model.gaps["Feed"][5] == 3.1 * 1e-3
    assert model.gaps["Feed"][0] >= patch[0] and model.gaps["Feed"][1] <= patch[1]
    assert model.gaps["Feed"][2] >= patch[2] and model.gaps["Feed"][3] <= patch[3]
    np.testing.assert_allclose(replay["frequencies"], [3e9, 3.2e9, 3.4e9])


def test_microstrip_feed_follows_board_and_inset_in_script_and_model(tmp_path):
    project = patch_project()
    edits = {"A": "64", "L": "27.6", "hs": "1.9", "strip": "3.2", "inset": "8"}
    parameters = tuple(
        replace(p, expression=edits.get(p.name, p.expression)) for p in project.parameters
    )
    model, replay = _round_trip(replace(project, parameters=parameters), tmp_path)
    assert not project.boundaries and not model.gaps
    assert project.ports[0].kind == "Waveguide"
    assert project.ports[0].microstrip
    assert model.roots == ("Ground", "Laminate", "Patch", "Feed line")
    assert [p.name for p in project.planes] == ["Board plane"]
    assert set(model.profiles) == {"Board", "Strip", "Radiator"}
    assert {"wall", "launch"}.isdisjoint(model.parameters)
    solver = replay["solver"]
    patch, line = (model.shapes[k] for k in ("Patch", "Feed line"))
    assert isinstance(patch, fem.shapes.Sheet) and isinstance(line, fem.shapes.Sheet)
    assert model.shapes["Laminate"].bounds[-1] == patch.position == line.position == 0.0019
    assert line.bounds[0] == model.shapes["Ground"].bounds[0] == model.ports["Feed"][0] == -0.032
    assert line.bounds[1] == pytest.approx((-27.6 / 2 + 8) * 1e-3)
    assert line.bounds[2:4] == pytest.approx((-0.0016, 0.0016))
    assert not patch.contains(line.bounds[1] - 1e-5, 0, line.position)
    assert patch.contains(line.bounds[1] + 1e-5, 0, line.position)
    assert model.ports["Feed"][1] == pytest.approx((-0.0225, 0.0225, 0, 0.020))
    assert len(solver._regions) == 4
    assert solver._ports["Feed"].microstrip
    assert solver._ports["Feed"].position == line.bounds[0]
    assert solver._regions[1][1].epsilon == pytest.approx(4.4 - 0.088j)
    for _, material in solver._regions[2:4]:
        assert isinstance(material, fem.SurfaceImpedance)
        assert material.impedance == pytest.approx(0.05 + 0.02j)
    np.testing.assert_allclose(replay["frequencies"], np.linspace(2.35e9, 2.55e9, 5))


def test_invalid_support_and_profile_references():
    project = _layers("z")
    slab, post, cap = project.features
    for support in ("Missing", "Cap", "Post"):
        with pytest.raises(ValueError, match="earlier layer"):
            validate(replace(project, features=(slab, replace(post, support=support), cap)))
    with pytest.raises(ValueError, match="earlier layer"):
        validate(
            replace(
                project,
                planes=(*project.planes, WorkPlane("Other", "y", "0")),
                profiles=(*project.profiles[:2], replace(project.profiles[2], plane="Other")),
            )
        )
    with pytest.raises(ValueError, match="profile"):
        validate(replace(project, profiles=project.profiles[:2]))
    with pytest.raises(ValueError, match="thickness"):
        validate(replace(project, features=(slab, post, replace(cap, values=("0", "-1")))))


def test_projects_without_work_plane_fields_still_open(tmp_path):
    project = insert_project()
    path = tmp_path / "old.fem.json"
    save_project(project, path)
    data = json.loads(path.read_text(encoding="utf-8"))
    for key in ("planes", "profiles", "boundaries"):
        data.pop(key)
    for feature in data["features"]:
        feature.pop("profile")
        feature.pop("support")
    path.write_text(json.dumps(data), encoding="utf-8")
    assert load_project(path) == project
