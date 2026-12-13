"""Unshielded microstrip options, ordinary waveguide compatibility and script replay."""

from dataclasses import asdict, replace
import json
import runpy

import pytest

from fem.gui.patch import patch_project
from fem.gui.project import antenna_project, load_project, python_source, save_project, validate


@pytest.mark.parametrize(
    "changes",
    [
        {"kind": "Lumped", "gap": ("0", "1", "0", "1", "0", "1")},
        {"shape": "Circle", "aperture": ("0", "0", "2")},
        {"solid": "Laminate", "face": "x-"},
        {"other": "Ground"},
        {"face": "x+"},
        {"position": ""},
        {"aperture": ("0", "1")},
    ],
)
def test_microstrip_requires_manual_rectangular_waveguide(changes):
    p = patch_project()
    port = replace(p.ports[0], **changes)
    with pytest.raises(ValueError, match="microstrip.*rectangular.*manual"):
        validate(replace(p, ports=(port,)))


@pytest.mark.parametrize("value", [1, 0, "true", "False", None])
def test_microstrip_flag_is_strictly_boolean(value, tmp_path):
    p = patch_project()
    p = replace(p, ports=(replace(p.ports[0], microstrip=value),))
    with pytest.raises(ValueError, match="microstrip.*boolean"):
        validate(p)
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps({"schema": "fem-project-1", **asdict(p)}), encoding="utf-8")
    with pytest.raises(ValueError, match="boolean.*microstrip"):
        load_project(path)


def test_older_waveguides_keep_standard_port_behaviour(tmp_path):
    p = antenna_project()
    path = tmp_path / "guide.json"
    save_project(p, path)
    data = json.loads(path.read_text(encoding="utf-8"))
    for port in data["ports"]:
        assert port.pop("microstrip") is False
    path.write_text(json.dumps(data), encoding="utf-8")
    loaded = load_project(path)
    assert loaded == p
    assert "microstrip=" not in python_source(loaded)


def test_microstrip_aperture_follows_edited_script_parameters(tmp_path):
    p = patch_project()
    path = tmp_path / "patch.json"
    save_project(p, path)
    assert json.loads(path.read_text(encoding="utf-8"))["ports"][0]["microstrip"] is True
    source = python_source(load_project(path))
    assert "microstrip=True" in source
    assert "Shield" not in source and "Port backing" not in source
    source = source.replace("p_port_w = 45.0", "p_port_w = 40.0")
    source = source.replace("p_port_h = 20.0", "p_port_h = 18.0")
    source = source.replace("p_A = 58.0", "p_A = 64.0")
    script = tmp_path / "patch.py"
    script.write_text(source, encoding="utf-8")
    replay = runpy.run_path(str(script))
    feed = replay["solver"]._ports["Feed"]
    assert feed.microstrip and feed.axis == "x"
    assert feed.position == replay["solids"]["Feed line"].bounds[0] == -0.032
    assert feed.cross_section.bounds == pytest.approx((-0.020, 0.020, 0, 0.018))
