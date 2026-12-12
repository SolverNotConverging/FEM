"""Isolated sessions for an embedded solver or worker."""
from concurrent.futures import ThreadPoolExecutor

import gmsh
import pytest

import fem
from fem.mesh.gmsh_session import gmsh_session


def test_single_worker_mesh():
    # Only one active mesher. No concurrent Gmsh calls.
    s = fem.EigenfrequencySolver2D(x_range=1, z_range=1, polarization="TE")
    with ThreadPoolExecutor(max_workers=1) as pool:
        mesh = pool.submit(s.mesh, max_element_size=0.2).result()
    assert mesh.mesh.nelements > 0


def test_preserve_external_gmsh_after_failure_and_retry():
    owned = not gmsh.isInitialized()
    if owned:
        gmsh.initialize(interruptible=False)
    try:
        previous = gmsh.model.getCurrent()
        gmsh.model.add("caller")
        options = ("General.Terminal", "Mesh.MeshSizeMax", "Mesh.ElementOrder")
        saved = [gmsh.option.getNumber(key) for key in options]
        models = set(gmsh.model.list())
        with pytest.raises(RuntimeError):
            with gmsh_session(gmsh):
                gmsh.option.setNumber("Mesh.MeshSizeMax", 123)
                raise RuntimeError("test rollback")
        with gmsh_session(gmsh):
            assert gmsh.model.getCurrent() != "caller"
        assert gmsh.model.getCurrent() == "caller"
        assert set(gmsh.model.list()) == models
        assert saved == [gmsh.option.getNumber(key) for key in options]
        gmsh.model.remove()
        if previous:
            gmsh.model.setCurrent(previous)
    finally:
        if owned:
            gmsh.finalize()
