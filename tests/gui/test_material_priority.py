"""Later antenna objects own overlapping volumes in both workbench and script meshes."""

import runpy

import numpy as np
import pytest

import fem
from fem.gui.project import Feature, Material, Project, Settings, build_solver, python_source


@pytest.mark.gmsh
@pytest.mark.parametrize(
    "stack",
    [
        ("Ceramic", "PEC", "Vacuum"),
        ("PEC", "Ceramic", "Air"),
        ("Ceramic", "Vacuum", "PEC"),
    ],
)
def test_last_object_owns_each_overlapping_fragment(stack, tmp_path):
    # Each block extends 4 mm beyond the previous one. All three cover -4 < x < 4.
    project = Project(
        parameters=(),
        materials=(Material("Ceramic", "4"),),
        features=tuple(
            Feature(name, "Block", ("16", "8", "8", x, "0", "0"), material, placement="Center")
            for name, x, material in zip(("Z", "B", "A"), ("-4", "0", "4"), stack, strict=True)
        ),
        domain=("-40", "40", "-40", "40", "-40", "40"),
        settings=Settings(family="Antenna", size="5"),
    )
    script = tmp_path / "overlap.py"
    script.write_text(python_source(project), encoding="utf-8")
    replay = runpy.run_path(str(script))["solver"]
    replay.mesh(max_element_size=5e-3, element_order=1)

    names = {"Vacuum": fem.materials.vacuum.name, "Air": fem.materials.air.name}
    for mesh in (build_solver(project).mesh_data, replay.mesh_data):
        labels = mesh.metadata["physical_names"]
        assert [labels[i] for i in (1, 2, 3)] == [names.get(m, m) for m in stack]
        vertices = mesh.coordinates[mesh.elements] * 1e3
        x, y, z = vertices.mean(axis=1).T
        inside = (abs(x) < 12) & (abs(y) < 4) & (abs(z) < 4)
        expected = np.where(inside, 1 + np.searchsorted([-8, -4], x), 0)
        tags = mesh.metadata["element_tags"]
        np.testing.assert_array_equal(tags, expected)

        # Check volumes as well as centroids. Only the winning PEC volume is excluded.
        volumes = abs(np.linalg.det(vertices[:, 1:] - vertices[:, :1])) / 6
        by_region = np.bincount(tags, weights=volumes, minlength=4)[1:]
        expected = np.array([4, 4, 16]) * 8 * 8
        expected[stack.index("PEC")] = 0
        np.testing.assert_allclose(by_region, expected)
