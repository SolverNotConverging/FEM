"""Mesh selection preserves the physical bounds and GUI drawing area."""
from types import SimpleNamespace
import numpy as np
from matplotlib.quiver import Quiver

from fem.common import MeshSnapshot
from fem.common.viewer import ResultViewer
from fem.electrostatics.results import ElectrostaticResult


def test_mesh_and_fields_use_same_spatial_scale():
    mesh = SimpleNamespace(nodes=np.array([[0., 0.], [4e-3, 0.], [4e-3, 1e-3], [0., 1e-3]]),
                           elements=np.array([[0, 1, 2], [0, 2, 3]]))
    result = ElectrostaticResult(mesh=mesh, potential=np.array([-2., 1., 1., -2.]),
                                 electric_field=np.zeros((4, 2)), displacement_field=np.zeros((4, 2)),
                                 reaction=np.zeros(4), conductor_charges={}, energy=0., residual_norm=0.,
                                 element_electric_field=np.array([[-2., 3.], [4., -5.]]),
                                 element_displacement_field=np.array([[3e-11, -4e-11], [-1e-11, 2e-11]]))
    snapshot = MeshSnapshot(mesh.nodes, mesh.elements, ("x", "y"), {}, {
        "element_tags": [1, 2], "physical_names": {1: "background", 2: "substrate"},
        "context": {"materials": [{"name": "substrate", "permittivity": {"tensor": [[4., .25], [.25, 6.]]}}],
                    "potentials": [{"name": "drive", "shape": "right", "value": 1.},
                                   {"name": "electrode", "id": 1, "value": -2.,
                                    "shape": {"type": "Circle", "center": (.002, .0005), "radius": .0001}}]},
    })
    object.__setattr__(result, "_mesh_snapshot", snapshot)
    viewer = result.show(block=False)
    assert isinstance(viewer, ResultViewer)
    try:
        viewer._app.processEvents()
        viewer._canvas.draw()
        reference = viewer._canvas.figure.axes[0].get_position().bounds
        labels = [viewer._component.itemText(i) for i in range(viewer._component.count())]
        assert labels == ["E", "D", "potential"]
        assert [viewer._mesh.text(), viewer._material.text()] == ["Mesh", "Material"]
        assert viewer._mesh.isChecked() and viewer._material.isChecked()
        assert viewer._canvas.figure.axes[0].get_legend() is not None
        assert viewer._canvas.figure.axes[0].lines  # mesh edges on the initial E view
        for name, field in (("E", result.element_electric_field), ("D", result.element_displacement_field)):
            viewer._component.setCurrentText(name)
            viewer._app.processEvents()
            viewer._canvas.draw()
            arrows = next(a for a in viewer._canvas.figure.axes[0].collections if isinstance(a, Quiver))
            np.testing.assert_allclose(arrows.get_offsets(), result.coordinates[result.elements].mean(axis=1))
            np.testing.assert_allclose([arrows.U, arrows.V], field.T, atol=0)
            np.testing.assert_allclose(arrows.get_array(), np.linalg.norm(field, axis=1), atol=0)
        for index in range(len(labels)):
            viewer._mesh.click()
            viewer._component.setCurrentIndex(index)
            viewer._app.processEvents()
            viewer._canvas.draw()
            axis = viewer._canvas.figure.axes[0]
            np.testing.assert_allclose(axis.get_position().bounds, reference)
            np.testing.assert_allclose(axis.get_xlim(), (0., 4e-3))
            np.testing.assert_allclose(axis.get_ylim(), (0., 1e-3))
            assert axis.get_aspect() == 1
            assert axis.get_xlabel() == "x (m)"
            assert axis.get_ylabel() == "y (m)"
        assert "substrate (εr=[[4, 0.25], [0.25, 6]])" in [label.get_text() for label in axis.get_legend().get_texts()]
        assert axis.get_legend().get_title().get_text().splitlines() == ["drive (right) = 1 V", "electrode = -2 V"]
        assert any(getattr(patch, "radius", None) == .0001 for patch in axis.patches)
        assert viewer._canvas.figure.axes[1].get_ylabel() == "V"
        from matplotlib.collections import LineCollection, TriMesh
        potential = next(a for a in axis.collections if isinstance(a, TriMesh))
        np.testing.assert_array_equal(potential.get_array(), result.potential)
        assert any(isinstance(a, LineCollection) and len(a.get_segments()) for a in axis.collections)
        axis.set_xlim((.001, .003))
        axis.set_ylim((.0002, .0007))
        viewer._material.click()
        axis = viewer._canvas.figure.axes[0]
        np.testing.assert_allclose(axis.get_xlim(), (.001, .003))
        assert axis.get_legend() is None
        for component in ("E", "D", "potential"):
            viewer._component.setCurrentText(component)
            axis = viewer._canvas.figure.axes[0]
            np.testing.assert_allclose(axis.get_xlim(), (.001, .003))
            np.testing.assert_allclose(axis.get_ylim(), (.0002, .0007))
    finally:
        viewer._window.close()
