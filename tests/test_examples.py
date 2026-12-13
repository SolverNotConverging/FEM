"""Examples use only the public API; FEM_RUN_EXAMPLES=1 executes them.

``FEM_RUN_EXAMPLES=1`` skips the simulation scripts named ``3d_*``.
``FEM_RUN_EXAMPLES=all`` includes those runs. Each run saves to a temporary
output folder, and the test reopens the HDF5 result.
"""

import ast
import os
import runpy
from shutil import copyfile
import sys
from pathlib import Path

import numpy as np
import pytest

import fem

ROOT = Path(__file__).resolve().parents[1] / "examples"
EXAMPLES = sorted(p for p in ROOT.rglob("*.py") if "outputs" not in p.parts)
LAUNCHER = ROOT / "antenna" / "launch_gui.py"
SCRIPTS = [p for p in EXAMPLES if "post_processing" not in p.parts and p != LAUNCHER]


@pytest.mark.parametrize("path", EXAMPLES, ids=[p.relative_to(ROOT).as_posix() for p in EXAMPLES])
def test_example_imports_only_public_names(path):
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("fem"):
            module = __import__(node.module, fromlist=[a.name for a in node.names])
            for alias in node.names:
                assert hasattr(module, alias.name), f"{path.name}: {node.module}.{alias.name}"
            assert not any(part.startswith("_") for part in node.module.split(".")), path.name
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "fem":
            assert hasattr(fem, node.attr), f"{path.name}: fem.{node.attr}"
    if path != LAUNCHER:
        # Simulation and postprocessing examples run top to bottom. The
        # interactive launcher locates this checkout and guards its event loop.
        assert "sys.path" not in source
        assert "__main__" not in source and "def main" not in source, path.name


def test_every_family_has_examples_and_an_index():
    for family in ("antenna", "eigenfrequency", "electrostatics", "waveguide", "periodic", "scattering"):
        assert (ROOT / family / "README.rst").is_file()
        assert list((ROOT / family).glob("*.py"))


@pytest.mark.parametrize("path", SCRIPTS, ids=[p.relative_to(ROOT).as_posix() for p in SCRIPTS])
def test_example_meshes_solves_and_saves_before_display(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name)]
    solver_calls = [n for n in calls if n.func.value.id == "solver"]
    mesh, = [n for n in solver_calls if n.func.attr == "mesh"]
    solves = sorted((n for n in solver_calls if n.func.attr in ("solve", "sweep")), key=lambda n:n.lineno)
    assert solves and mesh.lineno < solves[0].lineno
    for call in solves:
        assert any(k.arg == "backend" for k in call.keywords), path.name
        budget, = [k.value for k in call.keywords if k.arg == "max_refinements"]
        assert isinstance(ast.literal_eval(budget), int) and ast.literal_eval(budget) >= 0
    solve = solves[-1]
    assignment, = [n for n in ast.walk(tree) if isinstance(n, ast.Assign) and n.value is solve]
    result = assignment.targets[0].id
    save, = [n for n in calls if n.func.value.id == result and n.func.attr == "save"]
    show, = [n for n in calls if n.func.value.id == result and n.func.attr == "show"]
    assert mesh.lineno < solve.lineno < save.lineno < show.lineno


@pytest.mark.parametrize("path", sorted(ROOT.glob("*/post_processing/*.py")), ids=lambda p: p.relative_to(ROOT).as_posix())
def test_postprocessor_default_matches_example_archive(path, monkeypatch):
    """Check every default folder and filename without requiring generated output."""
    from unittest.mock import Mock

    class ArchiveSelected(Exception):
        pass

    load = Mock(side_effect=ArchiveSelected)
    monkeypatch.setattr(fem, "load", load)
    monkeypatch.setattr(fem, "show", Mock())
    with pytest.raises(ArchiveSelected):
        runpy.run_path(str(path))
    archive, = load.call_args.args
    family = path.parents[1]
    assert archive.parent.parent == family / "outputs"
    example = family / (archive.parent.name + ".py")
    calls = [n for n in ast.walk(ast.parse(example.read_text(encoding="utf-8")))
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "save"]
    # A continuation example can save a seed before the final result.
    save = max(calls, key=lambda call: call.lineno)
    filename = save.args[0].right
    if example.stem == "2d_dielectric_cylinder":
        assert archive.name in ("TE.h5", "TM.h5")
    else:
        assert archive.name == ast.literal_eval(filename)


def test_modal_examples_select_forward_propagation_and_explicit_open_faces():
    for path in SCRIPTS:
        if path.parent.name not in ("waveguide", "periodic"):
            continue
        calls = [n for n in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                 and isinstance(n.func.value, ast.Name) and n.func.value.id == "solver"]
        for call in calls:
            keywords = {kw.arg: kw.value for kw in call.keywords}
            if call.func.attr in ("solve", "sweep"):
                if "selection" in keywords:
                    keywords = {kw.arg:kw.value for kw in keywords["selection"].keywords}
                assert ast.literal_eval(keywords["direction"]) == "forward", path.name
            if call.func.attr == "add_pml":
                values = {name: ast.literal_eval(value) for name, value in keywords.items()
                          if name in ("thickness", "sigma_max", "direction")}
                assert values.get("thickness", "auto") == "auto"
                assert values.get("sigma_max") in (None, "auto")
                face = values.get("direction", "all")
                if path.name.startswith("2d_leaky_wave"):
                    assert face == "x+"
                if "leaky_slab" in path.name:
                    assert face == "x+"
        if "leaky_slab" in path.name:
            assert any(call.func.attr == "add_pml" for call in calls)


@pytest.mark.skipif(
    os.environ.get("FEM_RUN_EXAMPLES") not in ("1", "all"), reason="set FEM_RUN_EXAMPLES=1 to run examples"
)
@pytest.mark.parametrize("path", SCRIPTS, ids=[p.relative_to(ROOT).as_posix() for p in SCRIPTS])
def test_example_runs(path, monkeypatch, tmp_path):
    if path.name.startswith("3d_") and os.environ.get("FEM_RUN_EXAMPLES") != "all":
        pytest.skip("3D examples run with FEM_RUN_EXAMPLES=all")
    from fem.common.contracts import ResultMixin, SolverMixin

    monkeypatch.setattr(ResultMixin, "show", lambda self, **kwargs: None)
    monkeypatch.setattr(SolverMixin, "show", lambda self, **kwargs: None)
    monkeypatch.setattr("fem.common.viewer.show", lambda result, **kwargs: None)
    monkeypatch.setattr("matplotlib.pyplot.show", lambda *args, **kwargs: None)
    script = tmp_path / path.name
    copyfile(path, script)
    monkeypatch.setattr(sys, "argv", [str(script)])
    namespace = runpy.run_path(str(script), run_name="__main__")
    folder = tmp_path / "outputs" / path.stem
    if path.stem == "2d_dielectric_cylinder":
        filenames = ["TE.h5", "TM.h5"]
    else:
        filenames = ["sweep.h5" if "sweep" in namespace else "results.h5"]
    for filename in filenames:
        result = fem.load(folder / filename)
        assert callable(result.show)
        if path.stem == "2d_uniform_cell_dispersion":
            branch = result.branch(0)
            assert all(m.direction == "forward" and m.power.real > 0 for m in branch)
            assert branch[0].beta.real > 0 > branch[-1].beta.real
            assert all(-np.pi <= m.beta.real*m.period < np.pi for m in branch)
            assert (folder / "dispersion.png").is_file()
        if path.stem.startswith("2d_leaky_slab"):
            cases = result if "dispersion" in path.stem else [result]
            for case in cases:
                assert case.solve_info["pml_converged"]
                assert len(case) == 1 and case[0].fields.dimension == 2
                assert all(1.44 < mode.neff.real < 1.75 and mode.alpha > 0 for mode in case)
    if path.parent.name == "antenna":
        sweep = namespace["sweep"]
        assert isinstance(sweep, fem.AntennaSweep) and len(sweep) > 1
        assert all(case.mesh_data is sweep.mesh_data for case in sweep)
        assert all(case.solve_info["mesh_adaptation_frequency"] == sweep.frequencies[-1]
                   for case in sweep)


@pytest.mark.skipif(
    os.environ.get("FEM_RUN_EXAMPLES") not in ("1", "all"), reason="set FEM_RUN_EXAMPLES=1 to run examples"
)
def test_readme_example_runs(tmp_path, monkeypatch):
    import re

    from fem.common.contracts import ResultMixin

    readme = (ROOT.parent / "README.md").read_text(encoding="utf-8")
    code = re.search(r"```python\n(.*?)```", readme, re.S).group(1)
    monkeypatch.setattr(ResultMixin, "show", lambda self, **kwargs: None)
    monkeypatch.chdir(tmp_path)
    namespace = {}
    exec(compile(code, "README.md", "exec"), namespace)
    neff = namespace["modes"][0].neff
    assert neff.real == pytest.approx(1.887, abs=0.01) and neff.imag < 0
    assert (tmp_path / "microstrip.h5").is_file()
