"""Geometry-linked ports and independent port-mode script replay."""

from dataclasses import replace
import json
import runpy
import sys

import numpy as np
import pytest

import fem
from fem.gui.patch import lumped_patch_project
from fem.gui.project import (
    Feature,
    Port,
    antenna_project,
    build_solver,
    load_project,
    port_box,
    python_source,
    save_project,
    validate,
)


def _guide():
    project = antenna_project()
    return replace(
        project,
        ports=(
            Port("input", "z", solid="Fill", face="z-", mode=2),
            Port("output", "z", solid="Fill", face="z+", amplitude="0"),
        ),
    )


def _feed(axis="z"):
    project = lumped_patch_project()
    port = Port(
        "feed",
        axis,
        kind="Lumped",
        solid="Ground",
        face=axis + "+",
        other="Patch",
        aperture=("feed_x-1", "feed_x+1", "-2", "2"),
    )
    return replace(project, planes=(replace(project.planes[0], axis=axis),), ports=(port,))


def _replay(tmp_path, source):
    script = tmp_path / "study.py"
    script.write_text(source, encoding="utf-8")
    return runpy.run_path(str(script))["solver"]


@pytest.mark.parametrize("face", ("x-", "x+", "y-", "y+", "z-", "z+"))
def test_linked_plane_uses_active_box_bounds_on_every_axis(tmp_path, face):
    project = _guide()
    move = Feature("Moved", "Translate", ("1", "2", "3"), "Dielectric", ("Fill",))
    port = replace(project.ports[0], axis=face[0], face=face, solid=move.name)
    project = replace(project, features=(*project.features, move), ports=(port,))
    model = validate(project)
    i = 2 * "xyz".index(port.axis)
    end = i + int(face.endswith("+"))
    bounds = model.shapes["Moved"].bounds
    position, area, _ = model.ports["input"]
    assert position == bounds[end]
    assert area == bounds[:i] + bounds[i + 2 :]
    source = python_source(project).replace("p_width = 20.0", "p_width = 22.0")
    edited = _replay(tmp_path, source)._ports["input"]
    bounds = np.asarray((-10, 12, -2, 6, -12, 18)) * 1e-3
    assert edited.mode == 2
    assert edited.position == pytest.approx(bounds[end])
    assert edited.cross_section.bounds == pytest.approx(np.delete(bounds, [i, i + 1]))


@pytest.mark.parametrize("axis", ("x", "y", "z"))
def test_linked_gap_spans_opposing_rectangular_layers(tmp_path, axis):
    project = _feed(axis)
    path = tmp_path / "gap.json"
    save_project(project, path)
    assert load_project(path) == project
    expected = [-8, -6, -2, 2]
    i = 2 * "xyz".index(axis)
    expected[i:i] = [0, 2.4]
    assert validate(project).gaps["feed"] == pytest.approx(np.asarray(expected) * 1e-3)
    source = python_source(project).replace("p_hs = 2.4", "p_hs = 4.5")
    replay = _replay(tmp_path, source)
    expected[i + 1] = 4.5
    assert replay._ports["feed"].gap.bounds == pytest.approx(np.asarray(expected) * 1e-3)
    with pytest.raises(ValueError, match="aperture"):
        _replay(tmp_path, source.replace("p_feed_x = -7.0", "p_feed_x = 14.0"))


def test_reject_incomplete_and_ambiguous_face_links():
    project = _guide()
    prism = fem.shapes.Extrusion(shape=fem.shapes.Rectangle(bounds=(0, 1, 2, 4)), z_range=(0, 1))
    assert port_box(prism.rotated(angle=90))
    assert not port_box(prism.rotated(angle=45))
    for invalid in (
        dict(solid="Bore"),
        dict(solid="Shell"),
        dict(solid=""),
        dict(face=""),
        dict(face="x-"),
        dict(other="Fill"),
        dict(mode=0),
        dict(mode=4),
    ):
        with pytest.raises(ValueError):
            validate(replace(project, ports=(replace(project.ports[0], **invalid),)))


def test_gap_must_fit_on_both_conductors_and_have_positive_height():
    project = _feed()
    for invalid in (
        dict(solid="Patch", other="Ground"),
        dict(other="Ground"),
        dict(other=""),
        dict(face="z-"),
        dict(other="Laminate"),
        dict(aperture=("0", "1")),
        dict(aperture=("-15", "-12", "-1", "1")),
    ):
        with pytest.raises(ValueError):
            validate(replace(project, ports=(replace(project.ports[0], **invalid),)))
    # Move the lower conductor so the upper face alone covers the aperture.
    profile = replace(project.profiles[0], values=("10", "10", "8", "0"))
    with pytest.raises(ValueError, match="Ground"):
        validate(replace(project, profiles=(profile, project.profiles[1])))


def test_port_mode_json_and_legacy_manual_coordinates(tmp_path):
    path = tmp_path / "guide.json"
    save_project(_guide(), path)
    assert load_project(path) == _guide()
    data = json.loads(path.read_text(encoding="utf-8"))
    for value in (True, 1.0, "1", None):
        data["ports"][0]["mode"] = value
        path.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(ValueError, match="mode"):
            load_project(path)
    save_project(antenna_project(), path)
    data = json.loads(path.read_text(encoding="utf-8"))
    for row in data["ports"]:
        for key in ("mode", "solid", "face", "other"):
            del row[key]
    path.write_text(json.dumps(data), encoding="utf-8")
    assert load_project(path) == antenna_project()


@pytest.mark.gmsh
@pytest.mark.parametrize("args, hz", [([], 9e9), (["--frequency-ghz", "8.25"], 8.25e9)])
def test_export_port_modes_uses_the_study_mesh_and_protects_output(tmp_path, monkeypatch, args, hz):
    project = _guide()
    project = replace(project, settings=replace(project.settings, sweep_stop="9"))
    script = tmp_path / "study.py"
    output = tmp_path / "modes.h5"
    script.write_text(python_source(project), encoding="utf-8")
    argv = [str(script), "--output", str(output), "--port-modes", "input", *args]
    monkeypatch.setattr(sys, "argv", argv)
    replay = runpy.run_path(str(script), run_name="__main__")["solver"]
    modes = fem.load(output)
    assert modes.metadata["port_name"] == "input"
    assert modes.frequency == pytest.approx(hz)
    assert len(modes) >= project.settings.modes
    assert replay.result is None
    direct = build_solver(project)
    assert direct._ports["input"].mode == replay._ports["input"].mode == 2
    np.testing.assert_allclose(replay.mesh_data.coordinates, direct.mesh_data.coordinates)
    before = output.read_bytes()
    with pytest.raises(SystemExit, match="2"):
        runpy.run_path(str(script), run_name="__main__")
    assert output.read_bytes() == before


def test_invalid_port_mode_cli_rejected_before_meshing(tmp_path, monkeypatch):
    script = tmp_path / "study.py"
    script.write_text(python_source(_guide()), encoding="utf-8")
    for args in (
        ["--port-modes", "unknown"],
        ["--frequency-ghz", "7"],
        ["--port-modes", "output", "--frequency-ghz", "nan"],
    ):
        monkeypatch.setattr(sys, "argv", [str(script), *args])
        with pytest.raises(SystemExit, match="2"):
            runpy.run_path(str(script), run_name="__main__")
    assert not script.with_suffix(".h5").exists()
    assert "--port-modes" not in python_source(_feed())
