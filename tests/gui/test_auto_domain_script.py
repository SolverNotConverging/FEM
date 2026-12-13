"""Antenna domain parity between the workbench and exported public FEM calls."""

from dataclasses import asdict, replace
import json
import runpy

import numpy as np
import pytest

import fem
from fem.gui.patch import patch_project
from fem.gui.project import Project, antenna_project, load_project, python_source, validate


def _replay(source, tmp_path):
    script = tmp_path / "antenna.py"
    script.write_text(source, encoding="utf-8")
    return runpy.run_path(str(script))["solver"]


def _check_bounds(project, solver):
    model = validate(project)
    assert solver.pml_distance == model.pml_distance
    np.testing.assert_allclose(solver.domain_bounds, model.domain)
    np.testing.assert_allclose(solver.physical_bounds, model.physical_domain)
    np.testing.assert_allclose(solver.nf2ff_bounds, model.monitor)
    widths = np.abs(np.subtract(solver.domain_bounds, solver.physical_bounds))
    np.testing.assert_allclose(widths, model.pml_thickness)


@pytest.mark.parametrize("automatic", [True, False])
@pytest.mark.parametrize("stop", ["", "9"])
@pytest.mark.parametrize("thickness", ["", "wall * 3"])
def test_waveguide_script_preserves_domain_controls(automatic, stop, thickness, tmp_path):
    project = antenna_project()
    settings = replace(
        project.settings,
        auto_domain=automatic,
        frequency="8",
        sweep_stop=stop,
        pml_thickness=thickness,
    )
    project = replace(project, settings=settings)
    source = python_source(project)
    assert ("domain_frequency=" in source) == (automatic and bool(stop))
    assert "pml_distance=" not in source
    for axis in "xyz":
        assert (f"{axis}_range=" in source) == (not automatic)
    solver = _replay(source, tmp_path)
    assert solver.frequency == (9e9 if stop else 8e9)
    _check_bounds(project, solver)
    if automatic:
        pml = 6e-3 if thickness else fem.C_0 / (3 * 8e9)
        np.testing.assert_allclose(validate(project).pml_thickness, pml)
    else:
        np.testing.assert_allclose(solver.domain_bounds, np.array(project.domain, float) * 1e-3)


def test_patch_script_recomputes_geometry_clearance_and_pml_after_parameter_edits(tmp_path):
    project = patch_project()
    project = replace(
        project, settings=replace(project.settings, auto_domain=True, pml_thickness="th * 20")
    )
    source = python_source(project)
    original = _replay(source, tmp_path)
    _check_bounds(project, original)

    # Change only the exported parameter definitions, without regenerating the script.
    updated = {"A": "64", "fmin": "2.5", "th": "0.4"}
    parameters = []
    for p in project.parameters:
        if p.name in updated:
            source = source.replace(
                f"p_{p.name} = {float(p.expression)}", f"p_{p.name} = {updated[p.name]}"
            )
            p = replace(p, expression=updated[p.name])
        parameters.append(p)
    edited = _replay(source, tmp_path)
    _check_bounds(replace(project, parameters=tuple(parameters)), edited)
    assert edited.frequency == original.frequency
    assert edited.domain_bounds[1] > original.domain_bounds[1]
    assert edited.domain_bounds[1] == pytest.approx(32e-3 + fem.C_0 / (4 * 2.5e9) + 8e-3)


def test_antenna_script_keeps_user_padding_and_thickness_independent(tmp_path):
    project = antenna_project()
    settings = replace(
        project.settings, auto_domain=True, pml_distance="height + 4", pml_thickness="wall * 2"
    )
    project = replace(project, settings=settings)
    source = python_source(project)
    solver = _replay(source, tmp_path)
    _check_bounds(project, solver)
    # The waveguide housing reaches x = 12 mm. Changing its height also changes
    # the clearance expression along x, leaving the 4 mm PML thickness alone.
    assert solver.physical_bounds[1] == pytest.approx(24e-3)
    assert solver.domain_bounds[1] == pytest.approx(28e-3)
    adjusted = _replay(source.replace("p_height = 8.0", "p_height = 10.0"), tmp_path)
    assert adjusted.physical_bounds[1] == pytest.approx(26e-3)
    assert adjusted.domain_bounds[1] == pytest.approx(30e-3)


def test_blank_antenna_script_uses_automatic_domain_and_monitor(tmp_path):
    project = Project()
    source = python_source(project)
    assert "domain_frequency" not in source
    assert 'solver.add_pml(thickness="auto")' in source
    assert 'solver.add_nf2ff(distance="auto")' in source
    assert all(f"{axis}_range=" not in source for axis in "xyz")
    solver = _replay(source, tmp_path)
    assert isinstance(solver, fem.AntennaSolver3D)
    _check_bounds(project, solver)


def test_legacy_antenna_json_keeps_parametric_fixed_bounds(tmp_path):
    data = {"schema": "fem-project-1", **asdict(antenna_project())}
    data["settings"].pop("auto_domain")
    data["settings"].pop("pml_thickness")
    data["settings"].pop("pml_distance")
    data["settings"]["boundary"] = "PEC"
    data["domain"] = ["-2*width", "2*width", "-30", "30", "-40", "40"]
    path = tmp_path / "fixed.fem.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    project = load_project(path)
    assert not project.settings.auto_domain
    source = python_source(project)
    solver = _replay(source, tmp_path)
    _check_bounds(project, solver)
    np.testing.assert_allclose(solver.domain_bounds[:2], [-0.04, 0.04])
    changed = _replay(source.replace("p_width = 20.0", "p_width = 22.0"), tmp_path)
    np.testing.assert_allclose(changed.domain_bounds[:2], [-0.044, 0.044])
