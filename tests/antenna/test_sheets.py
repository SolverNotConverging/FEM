"""Power balance and isolation of the two sides of a conducting sheet."""

import numpy as np
import pytest

import fem


def _divided_guide(sign, thickness=0, filling=fem.materials.vacuum):
    # Close the guide at each end with a modal port. The divider is the
    # only lossy boundary and should completely isolate the two cavities.
    solver = fem.AntennaSolver3D(frequency=fem.C_0, pml_layers=2)
    u, v, w = (-0.36, 0.36), (-0.15, 0.15), (-0.275, 0.275)
    metal = fem.shapes.Box(bounds=((-0.44, 0.44), (-0.23, 0.23), (-0.36, 0.36)))
    solver.add_geometry(shape=metal, material=fem.materials.PEC)
    solver.add_geometry(shape=fem.shapes.Box(bounds=(u, v, w)), material=filling)
    opening = fem.shapes.Rectangle(bounds=(u, v))
    divider = (
        fem.shapes.Box(bounds=(u, v, (-thickness / 2, thickness / 2)))
        if thickness
        else fem.shapes.Sheet(shape=opening)
    )
    solver.add_geometry(shape=divider, material=fem.SurfaceImpedance(impedance=50 + 10j))
    for name, z in zip(("lower", "upper"), w, strict=True):
        solver.add_waveguide_port(
            name=name, axis="z", position=z, cross_section=opening, amplitude=float(z * sign > 0)
        )
    solver.mesh(max_element_size=0.19, element_order=1)
    return solver


@pytest.mark.gmsh
@pytest.mark.parametrize("sign,driven,dark", [(-1, "z-", "z+"), (1, "z+", "z-")])
def test_independent_sheet_traces_balance_power_after_reload(tmp_path, sign, driven, dark):
    result = _divided_guide(sign).solve(backend="scipy", max_refinements=0)
    loaded = fem.load(result.save(tmp_path / "divider.h5"))
    np.testing.assert_allclose(loaded.s_parameters[[0, 1], [1, 0]], 0.0, atol=1e-12)
    assert loaded.accepted_power > 0.1
    losses = loaded.metadata["face_impedance_losses_w"][3]
    assert losses[driven] == pytest.approx(loaded.accepted_power, rel=1e-7)
    assert losses[dark] == pytest.approx(0, abs=1e-12)
    assert loaded.metadata["surface_loss_w"] == pytest.approx(losses[driven])
    assert loaded.metadata["bulk_loss_w"] == 0
    assert loaded.metadata["region_surface_losses_w"] == {3: pytest.approx(losses[driven])}


@pytest.mark.gmsh
@pytest.mark.parametrize("eps,mu", [(1.2 - 0.02j, 1.0), (1.0, 1.2 - 0.02j)])
def test_bulk_and_conductor_loss_balance_in_a_sealed_guide(eps, mu):
    medium = fem.Material(epsilon=eps, mu=mu)
    result = _divided_guide(-1, filling=medium).solve(backend="scipy", max_refinements=0)
    bulk = result.metadata["bulk_loss_w"]
    wall = result.metadata["surface_loss_w"]
    assert bulk > 0 and wall > 0
    assert bulk + wall == pytest.approx(result.accepted_power, rel=1e-7)


@pytest.mark.gmsh
def test_solid_impedance_excludes_the_interior_and_dissipates_on_the_boundary():
    solver = _divided_guide(-1, thickness=0.05)
    mesh = solver.mesh_data
    divider = solver._regions[2][0]
    cells = mesh.coordinates[mesh.elements]
    assert not divider.contains(*cells.mean(axis=1).T).any()
    faces = mesh.coordinates[mesh.metadata["boundary_facets"]["sibc"]]
    # Edges of the divider touch the guide's PEC wall. Only two caps are exposed.
    np.testing.assert_allclose(abs(faces[:, :, 2]), 0.025)
    assert set(np.sign(faces[:, 0, 2])) == {-1, 1}
    result = solver.solve(backend="scipy", max_refinements=0)
    assert result.accepted_power > 0.1
    assert result.metadata["region_surface_losses_w"][3] == pytest.approx(result.accepted_power)


def test_sheet_contract():
    solver = fem.AntennaSolver3D(frequency=fem.C_0)
    profile = fem.shapes.Rectangle(bounds=(-1, 1, 2, 4))
    sheet = fem.shapes.Sheet(shape=profile, axis="y", position=0.25)
    assert sheet.bounds == (-1, 1, 0.25, 0.25, 2, 4)
    np.testing.assert_array_equal(sheet.contains([0, 0, 2], [0.25, 0, 0.25], 3), [1, 0, 0])
    with pytest.raises(fem.GeometryError, match="profile"):
        fem.shapes.Sheet(shape=sheet)
    with pytest.raises(fem.GeometryError, match="axis"):
        fem.shapes.Sheet(shape=profile, axis="u")
    with pytest.raises(fem.ConfigurationError, match="sheet"):
        solver.add_geometry(shape=sheet, material=fem.materials.vacuum)
    with pytest.raises(fem.ConfigurationError, match="both sides"):
        solver.add_geometry(
            shape=sheet, material=fem.materials.PEC, face_impedances={"y+": fem.materials.copper}
        )
    solver.add_geometry(shape=sheet, material=fem.materials.copper)
    assert solver.physical_bounds == pytest.approx((-1.25, 1.25, 0, 0.5, 1.75, 4.25))


def test_sheet_cannot_silently_become_a_volume_in_other_solvers():
    extent = (-1.0, 1.0)
    domain = dict(x_range=extent, y_range=extent, z_range=extent)
    sheet = fem.shapes.Sheet(shape=fem.shapes.Circle(center=(0, 0), radius=0.1))
    cavity = fem.EigenfrequencySolver3D(**domain)
    with pytest.raises(fem.BackendCapabilityError, match="AntennaSolver3D"):
        cavity.add_geometry(shape=sheet, material=fem.materials.PEC)
    sphere = fem.shapes.Sphere(center=(0, 0, 0), radius=0.1)
    old = cavity.add_geometry(shape=sphere, material=fem.materials.PEC)
    with pytest.raises(fem.BackendCapabilityError, match="AntennaSolver3D"):
        cavity.set_shape(geometry=old, shape=sheet)
    assert old.shape == sphere
    scattering = fem.ScatteringSolver3D(frequency=fem.C_0, **domain)
    with pytest.raises(fem.GeometryError, match="AntennaSolver3D"):
        scattering.add_geometry(shape=sheet, material=fem.materials.PEC)
