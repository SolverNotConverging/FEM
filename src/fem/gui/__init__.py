"""Optional antenna workbench. Project I/O and workers do not require Qt."""

EXAMPLES = ("patch", "lumped_patch", "dipole", "radiator", "circular", "guide")


def launch(path=None, *, example=None):
    """Open an existing project or result, or start a new antenna from an example."""
    from importlib.util import find_spec

    missing = [name for name in ("PySide6", "pyvista", "pyvistaqt") if find_spec(name) is None]
    if missing:
        raise ImportError(
            f"Missing {', '.join(missing)}. Install the workbench with "
            'pip install "electromagnetics-fem[viewer]".'
        )
    from PySide6.QtWidgets import QApplication

    from .window import Workbench

    app = QApplication.instance() or QApplication([])
    window = Workbench()
    window.show()
    if path:
        window.open_path(path)
    elif example:
        window.new(example)
    return app.exec()
