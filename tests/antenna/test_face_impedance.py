"""Conductor face selection, port inheritance and dissipated power."""

import numpy as np
import pytest

import fem


PEC = fem.materials.PEC
COATING = fem.SurfaceImpedance(impedance=2 + 2j)
BOX = fem.shapes.Box(bounds=((-0.1, 0.1),) * 3)
CYLINDER = fem.shapes.Cylinder(center=(0, 0), radius=0.1, z_range=(-0.1, 0.1))


def _solver():
    return fem.AntennaSolver3D(
        frequency=fem.C_0,
        x_range=(-1.0, 1.0),
        y_range=(-0.85, 0.85),
        z_range=(-0.95, 0.95),
        pml_layers=2,
    )


def _guide(*, top=PEC, faces=None, cap=None, extrude=False):
    # The inner face of the top plate is the only part exposed to the driven field.
    solver = _solver()
    u, v, w = (-0.36, 0.36), (-0.15, 0.15), (-0.275, 0.275)
    x, y = (-0.44, 0.44), (-0.23, 0.23)
    bounds = (x, (0.15, 0.23), w)
    plate = fem.shapes.Box(bounds=bounds)
    if extrude:
        plate = fem.shapes.Extrusion(shape=fem.shapes.Rectangle(bounds=bounds[:2]), z_range=w)
    solver.add_geometry(shape=plate, material=top, face_impedances=faces)
    for bounds in (
        (x, (-0.23, -0.15), w),
        ((-0.44, -0.36), v, w),
        ((0.36, 0.44), v, w),
        (x, y, (0.275, 0.36)),
    ):
        solver.add_geometry(shape=fem.shapes.Box(bounds=bounds), material=PEC)
    solver.add_geometry(
        shape=fem.shapes.Box(bounds=(x, y, (-0.36, -0.275))), material=PEC, face_impedances=cap
    )
    for name, z in zip(("in", "out"), w, strict=True):
        solver.add_waveguide_port(
            name=name,
            axis="z",
            position=z,
            cross_section=fem.shapes.Rectangle(bounds=(u, v)),
            amplitude=float(z < 0),
        )
    solver.mesh(max_element_size=0.19, element_order=1)
    return solver


@pytest.mark.parametrize(
    "shape,material,faces",
    [
        (BOX, PEC, ["x+"]),
        (BOX, PEC, {"top": COATING}),
        (BOX, PEC, {"z+": 1.0}),
        (BOX, PEC, {"x-": PEC}),
        (BOX, fem.materials.vacuum, {"z-": COATING}),
        (CYLINDER, PEC, {"x-": COATING}),
        (fem.shapes.Sphere(center=(0, 0, 0), radius=0.1), PEC, {"z+": COATING}),
    ],
)
def test_invalid_face_assignments_are_rejected_before_insertion(shape, material, faces):
    solver = _solver()
    with pytest.raises(fem.ConfigurationError):
        solver.add_geometry(shape=shape, material=material, face_impedances=faces)
    assert not solver._regions and not solver._face_impedances


def _triangles(rows):
    return {tuple(sorted(face)) for face in rows}


@pytest.mark.gmsh
def test_partial_coating_preserves_pec_and_reaches_the_modal_ports():
    faces = {"y-": COATING}
    solver = _guide(faces=faces)
    faces.clear()
    basis, free, sections, metal = solver._prepare(fem.C_0)
    metadata = solver.mesh_data.metadata
    patch = metadata["face_impedance_facets"][1]["y-"]
    np.testing.assert_allclose(solver.mesh_data.coordinates[patch, 1], 0.15)
    boundaries = metadata["boundary_facets"]
    assert _triangles(patch) == _triangles(boundaries["sibc"])
    assert not (_triangles(patch) & _triangles(boundaries["pec"]))
    assert len(patch) + len(boundaries["pec"]) == len(metal)

    # Shared PEC/SIBC edges stay essential, the interior patch DOFs become free.
    coating = solver._faces[1, "y-"]
    pec = np.setdiff1d(metal, coating)
    assert not np.intersect1d(free, basis.get_dofs(facets=pec).all()).size
    assert np.intersect1d(free, basis.get_dofs(facets=coating).all()).size
    for section in sections.values():
        edges = section.mesh_data.mesh.facets[:, section.wall_facets[COATING]]
        assert edges.size
        np.testing.assert_allclose(section.mesh_data.mesh.p[1, edges], 0.15)

    coated = solver.solve(backend="scipy", max_refinements=0)
    full = _guide(top=COATING).solve(backend="scipy", max_refinements=0)
    assert coated.port_modes["in"][0].neff.imag < 0
    np.testing.assert_allclose(coated.s_parameters, full.s_parameters, atol=1e-7)
    loss = coated.metadata["face_impedance_losses_w"][1]["y-"]
    assert loss > 0
    assert loss == pytest.approx(coated.accepted_power, rel=0.02)


@pytest.mark.gmsh
def test_extruded_face_survives_refinement_and_archive(tmp_path):
    solver = _guide(faces={"y-": COATING, "y+": fem.materials.copper}, extrude=True)
    solver.configure_adaptivity(refinement_backend="gmsh")
    solver._refine_absorber()
    result = solver.solve(backend="scipy", max_refinements=1, adaptive_tolerance=1e-8)
    assert len(result.metadata["adaptive_history"]) == 2
    restored = fem.load(result.save(tmp_path / "coated.h5"))
    metadata = restored.mesh_data.metadata
    for side, y in (("y-", 0.15), ("y+", 0.23)):
        triangles = metadata["face_impedance_facets"][1][side]
        assert len(triangles)
        np.testing.assert_allclose(restored.mesh_data.coordinates[triangles, 1], y)
    assert metadata["context"]["regions"][0]["face_impedances"]["y-"]["impedance"] == 2 + 2j
    losses = restored.metadata["face_impedance_losses_w"][1]
    assert losses["y+"] == pytest.approx(0, abs=1e-12)
    assert losses["y-"] == pytest.approx(restored.metadata["surface_loss_w"])
    assert losses["y-"] == pytest.approx(restored.accepted_power, rel=0.02)


@pytest.mark.gmsh
def test_covered_face_and_reference_cap_cannot_silently_disappear():
    solver = _solver()
    solver.add_geometry(shape=BOX, material=PEC, face_impedances={"z+": COATING})
    solver.add_geometry(shape=BOX.translated(offset=(0, 0, 0.2)), material=PEC)
    with pytest.raises(fem.GeometryError, match="No exposed impedance face"):
        solver.mesh(max_element_size=0.2, element_order=1)
    capped = _guide(cap={"z+": COATING})
    with pytest.raises(fem.GeometryError, match="replace the entire impedance face"):
        capped.solve_port_modes(port="in")


@pytest.mark.gmsh
def test_transformed_caps_and_surviving_exterior_faces_use_global_axes():
    solver = _solver()
    with pytest.raises(fem.GeometryError, match="Unsupported impedance face"):
        solver.add_geometry(
            shape=BOX.rotated(angle=45), material=PEC, face_impedances={"x+": COATING}
        )
    plate = fem.shapes.Box(bounds=((-0.22, 0.22), (-0.16, 0.16), (-0.06, 0.06)))
    drilled = fem.shapes.Difference(shape=plate, tool=CYLINDER).translated(offset=(0, 0, 0.16))
    solver.add_geometry(shape=drilled, material=PEC, face_impedances={"z+": COATING})
    tube = CYLINDER.rotated(angle=90, axis=(0, 1, 0)).translated(offset=(0, 0, -0.12))
    solver.add_geometry(shape=tube, material=fem.materials.copper, face_impedances={"x-": COATING})
    mesh = solver.mesh(max_element_size=0.2, element_order=2)
    patches = mesh.metadata["face_impedance_facets"]
    np.testing.assert_allclose(mesh.coordinates[patches[1]["z+"], 2], 0.22)
    np.testing.assert_allclose(mesh.coordinates[patches[2]["x-"], 0], -0.1)
    # The other copper surfaces keep their default impedance.
    sibc = _triangles(mesh.metadata["boundary_facets"]["sibc"])
    assert _triangles(patches[1]["z+"]) | _triangles(patches[2]["x-"]) < sibc
