"""Geometry degree is independent of field order, quadrature and corner topology."""

import numpy as np
import pytest
from scipy.special import jnp_zeros
from skfem import Basis, FacetBasis, InteriorFacetBasis, MeshTet

import fem
from fem.common.constants import ETA_0
from fem.common.tet_hcurl import ElementTetN2, conductor_current
from fem.mesh.curved import attach_geometry, read_geometry
from fem.mesh.gmsh_session import gmsh_session

pytestmark = pytest.mark.gmsh


def circular_guide():
    solver = fem.ModeSolver2D(frequency=12e9, x_range=(-0.01, 0.01), y_range=(-0.01, 0.01))
    wall = fem.shapes.Annulus(center=(0.0, 0.0), inner_radius=0.009, outer_radius=0.018)
    solver.add_geometry(shape=wall, material=fem.materials.PEC, clip=True)
    return solver


@pytest.mark.parametrize("value", [True, 0, 1.5, 4, "Q4", "2", None])
def test_reject_bad_geometry_order(value):
    with pytest.raises(fem.ConfigurationError, match="geometry_order"):
        circular_guide().mesh(geometry_order=value)


def test_curved_guide_matches_te11_with_unchanged_field_space(tmp_path):
    solver = circular_guide()
    exact = np.sqrt(
        1 - (fem.C_0 * jnp_zeros(1, 1)[0] / (2 * np.pi * 0.009 * solver.frequency)) ** 2
    )
    errors, dofs, areas = [], [], []
    for degree, options in enumerate(({"geometry_order": "q1"}, {}, {"geometry_order": "Q3"}), 1):
        data = solver.mesh(max_element_size=0.003, boundary_refinement=None, **options)
        assert data.info.geometry_order == degree
        assert data.info.element_order == 2
        dofs.append(solver.system.full_size)
        areas.append(abs(solver.system.basis.dx.sum() / (solver.k0**2 * np.pi * 0.009**2) - 1))
        modes = solver.solve(neff_guess=0.582, num_modes=2, backend="scipy", max_refinements=0)
        assert modes.solve_info["geometry_order"] == degree
        errors.append(max(abs(modes.neff / exact - 1)))
    assert len(set(dofs)) == 1
    assert areas[2] < areas[1] < 0.01 * areas[0]
    assert max(errors[1:]) < min(0.01 * errors[0], 1.0e-4)
    restored = fem.load(modes.save(tmp_path / "cubic.h5"))
    assert restored.mesh_data.info["geometry_order"] == 3
    assert restored.mesh_data.metadata["geometry"]["vertices"].shape[1] == 3
    expected = data.mesh.mapping().F(np.full((2, 1), 1 / 3))[:, :, 0].T
    np.testing.assert_allclose(restored.mesh_data.cell_centers, expected, atol=1e-15)
    np.testing.assert_allclose(
        restored.mesh_data.cell_measures, solver.system.basis.dx.sum(axis=1) / solver.k0**2
    )
    assert solver.refine(1.25).info.geometry_order == 3


@pytest.mark.parametrize("degree", (2, 3))
def test_tetrahedron_map_matches_gmsh_and_preserves_tangential_trace(degree):
    import gmsh

    with gmsh_session(gmsh) as occ:
        occ.addSphere(0, 0, 0, 1)
        occ.synchronize()
        gmsh.option.setNumber("Mesh.MeshSizeMin", 0.48)
        gmsh.option.setNumber("Mesh.MeshSizeMax", 0.48)
        api = gmsh.model.mesh
        api.generate(3)
        tags, xyz, _ = api.getNodes()
        corners, cells = np.unique(api.getElementsByType(4)[1], return_inverse=True)
        order = np.argsort(tags)
        points = xyz.reshape(-1, 3)[order[np.searchsorted(tags[order], corners)]]
        flat = MeshTet(points.T, cells.reshape(-1, 4).T)
        raw = read_geometry(gmsh, 3, degree, np.zeros(3), 1.0)
        mesh = attach_geometry(flat, raw)
        ref = np.array([[0.2, 0.3, 0.1], [0.1, 0.15, 0.6]])
        kind = api.getElementType("Tetrahedron", degree)
        jac, det, x = api.getJacobians(kind, ref.ravel())
        mapping = mesh.mapping()
        np.testing.assert_allclose(
            mapping.F(ref.T), x.reshape(-1, 2, 3).transpose(2, 0, 1), atol=1e-12
        )
        np.testing.assert_allclose(
            mapping.DF(ref.T), jac.reshape(-1, 2, 3, 3).transpose(3, 2, 0, 1), atol=1e-12
        )
        np.testing.assert_allclose(mapping.detDF(ref.T), det.reshape(-1, 2), atol=1e-12)
    # Sorting changes the local orientation on some cells and reverses some cubic edges.
    mesh = attach_geometry(MeshTet(flat.p, flat.t, sort_t=True), raw)
    basis = Basis(mesh, ElementTetN2(), intorder=7)
    wall = FacetBasis(mesh, basis.elem, intorder=6)
    assert abs(basis.dx.sum() / (4 * np.pi / 3) - 1) < 0.003
    assert abs(wall.dx.sum() / (4 * np.pi) - 1) < 0.003
    np.testing.assert_allclose(np.linalg.norm(wall.normals, axis=0), 1.0)
    u = np.random.default_rng(8).normal(size=basis.N)
    mean_current, _ = conductor_current(
        basis, u, np.ones(mesh.nelements), 1.0, mesh.boundary_facets(), 6
    )
    h = 1j * wall.interpolate(u).curl / ETA_0
    flux = np.cross(-wall.normals, h, axis=0)
    expected = np.einsum("ifq,fq->fi", flux, wall.dx) / wall.dx.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(mean_current, expected, atol=1e-12)
    left, right = (InteriorFacetBasis(mesh, basis.elem, side=i, intorder=5) for i in (0, 1))
    jump = left.interpolate(u) - right.interpolate(u)
    np.testing.assert_allclose(np.cross(left.normals, jump, axis=0), 0.0, atol=1e-10)


def test_periodic_cell_keeps_cubic_geometry_when_refined(tmp_path):
    solver = fem.PeriodicModeSolver2D(
        frequency=fem.C_0, x_range=1.0, z_range=0.6, polarization="TM"
    )
    solver.add_circle(center=(0.5, 0.3), radius=0.16, material=fem.Material(epsilon=2.25))
    solver.mesh(max_element_size=0.16, element_order=1, geometry_order=3)
    data = solver.refine(1.2)
    assert data.info.geometry_order == 3 and data.info.element_order == 1
    modes = solver.solve(num_modes=1, max_refinements=0, backend="scipy")
    modes = fem.load(modes.save(tmp_path / "periodic.h5"))
    assert modes.mesh_data.info["geometry_order"] == 3
    np.testing.assert_allclose(
        modes[0].fields.coordinates, modes.mesh_data.cell_centers, atol=2e-15
    )


def test_curved_electrodes_conserve_charge_after_adaptation():
    solver = fem.ElectrostaticSolver(dim=2)
    solver.set_potential(geometry=fem.shapes.Circle(center=(0.5, 0.5), radius=0.2), potential=1.0)
    solver.mesh(max_element_size=0.14, geometry_order="Q3")
    result = solver.solve(max_refinements=1, adaptive_tolerance=1.0e-8, backend="scipy")
    assert len(result.adaptive_history) == 2
    assert result.solve_info["geometry_order"] == 3
    assert result.mesh.mesh.geometry["vertices"].shape[1] == 3
    assert abs(result.charge_imbalance) < 1e-9 * max(map(abs, result.conductor_charges.values()))
