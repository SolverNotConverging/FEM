"""Run headless with installed CPU solvers. CUDA and SPARTA tests are opt-in."""
import os

import pytest

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture
def drag_to_rotate():
    def drag(viewer):
        import numpy as np

        viewer._app.processEvents()
        plotter = viewer._plotter
        interactor = plotter.iren.interactor
        x, y = (size // 2 for size in plotter.window_size)
        before = plotter.renderer.camera.direction
        interactor.SetEventInformation(x, y)
        interactor.LeftButtonPressEvent()
        interactor.SetEventInformation(x + 50, y + 30)
        interactor.MouseMoveEvent()
        interactor.LeftButtonReleaseEvent()
        assert not np.allclose(plotter.renderer.camera.direction, before)
        return plotter.renderer.camera.direction

    return drag


@pytest.fixture(autouse=True, scope="session")
def cpu_regression_environment():
    from fem.common import _sparta, gpu
    with pytest.MonkeyPatch.context() as patch:
        if os.environ.get("FEM_TEST_CUDA") != "1":
            patch.setattr(gpu, "is_available", lambda: False)
        if os.environ.get("FEM_TEST_SPARTA") != "1":
            patch.setattr(_sparta, "is_available", lambda backend: False)
        yield


@pytest.fixture
def x86_runtime(monkeypatch):
    from fem.common import linalg
    monkeypatch.setattr(linalg, "machine", lambda: "x86_64")
