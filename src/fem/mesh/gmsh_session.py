"""Process-wide ownership of Gmsh's current model, options and views."""
from contextlib import contextmanager, ExitStack
from threading import RLock
from uuid import uuid4


_LOCK = RLock()
_OPTIONS = (
    "General.Terminal", "Mesh.ElementOrder", "Mesh.SecondOrderLinear", "Mesh.SecondOrderIncomplete", "Mesh.Algorithm", "Mesh.RecombineAll",
    "Mesh.MeshSizeMax", "Mesh.MeshSizeMin", "Mesh.MeshSizeFromCurvature",
    "Mesh.MeshSizeExtendFromBoundary", "Mesh.MeshSizeFromPoints",
)


def _remove_model(gmsh, name):
    gmsh.model.setCurrent(name)
    gmsh.model.remove()


def _remove_views(gmsh, existing):
    for tag in set(gmsh.view.getTags()) - existing:
        gmsh.view.remove(tag)


@contextmanager
def gmsh_session(gmsh):
    """Create a private model. Preserve caller-owned sessions even on failure."""
    with _LOCK, ExitStack() as cleanup:
        if not gmsh.isInitialized():
            gmsh.initialize(interruptible=False)
            cleanup.callback(gmsh.finalize)
        else:
            previous = gmsh.model.getCurrent()
            if previous in gmsh.model.list():
                cleanup.callback(gmsh.model.setCurrent, previous)
            for option in _OPTIONS:
                cleanup.callback(gmsh.option.setNumber, option, gmsh.option.getNumber(option))
            cleanup.callback(_remove_views, gmsh, set(gmsh.view.getTags()))
        gmsh.option.setNumber("General.Terminal", 0)
        name = "fem_" + uuid4().hex
        gmsh.model.add(name)
        cleanup.callback(_remove_model, gmsh, name)
        # Read linear topology before elevating it in read_geometry.
        gmsh.option.setNumber("Mesh.ElementOrder", 1)
        gmsh.option.setNumber("Mesh.SecondOrderLinear", 0)
        gmsh.option.setNumber("Mesh.SecondOrderIncomplete", 0)
        gmsh.option.setNumber("Mesh.RecombineAll", 0)
        yield gmsh.model.occ
