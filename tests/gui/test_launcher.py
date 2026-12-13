"""The interactive antenna example opens a clean project from any working directory."""

from pathlib import Path
import runpy
import sys

import pytest
from PySide6.QtWidgets import QApplication

from fem.gui import window
from fem.gui.circular import dipole_project
from fem.gui.patch import patch_project
from fem.gui.project import antenna_project, save_project


LAUNCHER = Path(__file__).resolve().parents[2] / "examples" / "antenna" / "launch_gui.py"


@pytest.mark.parametrize("choice", ["default", "dipole", "saved"])
def test_example_opens_a_clean_antenna_without_starting_a_study(monkeypatch, tmp_path, choice):
    monkeypatch.chdir(tmp_path)
    args = [str(LAUNCHER)]
    if choice == "saved":
        path = tmp_path / "two ports.fem.json"
        save_project(antenna_project(), path)
        args.append(path.name)
    elif choice == "dipole":
        args.extend(["--example", "dipole"])
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    app = QApplication.instance() or QApplication([])
    workbench = window.Workbench()
    monkeypatch.setattr(window, "Workbench", lambda: workbench)
    monkeypatch.setattr(app, "exec", lambda: 0)
    monkeypatch.setattr(workbench, "_error", pytest.fail)
    try:
        with pytest.raises(SystemExit) as exc:
            runpy.run_path(str(LAUNCHER), run_name="__main__")
        assert exc.value.code == 0
        assert Path(sys.path[0]) == LAUNCHER.parents[2] / "src"
        assert workbench.isVisible()
        assert workbench.project == workbench.saved
        assert not workbench.past and not workbench.future
        assert workbench.mesh is None and not workbench.runner.busy
        if choice == "saved":
            assert workbench.project == antenna_project()
            assert workbench.path == path
        else:
            expected = dipole_project() if choice == "dipole" else patch_project()
            assert workbench.project == expected
            assert workbench.path is None
            assert not list(tmp_path.iterdir())
    finally:
        workbench.saved = workbench.project
        workbench.close()
        app.processEvents()


def test_launcher_reports_a_missing_project_before_opening_qt(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [str(LAUNCHER), "missing.fem.json"])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(LAUNCHER), run_name="__main__")
    assert exc.value.code == 2
    assert "missing.fem.json" in capsys.readouterr().err
