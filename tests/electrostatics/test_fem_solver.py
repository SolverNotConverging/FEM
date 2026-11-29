from __future__ import annotations
from fem.common import Material, SurfaceImpedance, materials, shapes

import numpy as np
import pytest

from fem.electrostatics import ElectrostaticSolver
from fem.common.shapes import Circle, Interval


pytestmark = pytest.mark.gmsh


@pytest.mark.parametrize("dim", [1, 2])
def test_default_nanoscale_capacitor_has_correct_plate_charge(dim):
    from scipy.constants import epsilon_0

    gap = 10e-9
    height = 5e-9
    solver = ElectrostaticSolver(dim=dim, x_range=gap, outer_potential=None,
                                 y_range=height if dim == 2 else None)
    solver.set_potential(geometry="left", potential=0.0, name="ground")
    solver.set_potential(geometry="right", potential=1.0, name="drive")
    result = solver.solve()

    x = result.coordinates[:, 0]
    np.testing.assert_array_equal(solver.fixed_mask, (x == x.min()) | (x == x.max()))
    np.testing.assert_allclose(result.potential, x / gap, atol=1e-11)
    expected_charge = epsilon_0 * (height if dim == 2 else 1.0) / gap
    assert result.conductor_charge("drive") == pytest.approx(expected_charge, rel=1e-8, abs=0)


def test_1d_linear_dirichlet_solution_and_field(capsys) -> None:
    solver = ElectrostaticSolver(dim=1, outer_potential=None, x_range=(0.0, 1.0))
    solver.set_potential(potential=0.0, name='ground', geometry='left')
    solver.set_potential(potential=10.0, name='hot', geometry='right')
    mesh = solver.mesh(max_element_size=0.08, element_order=2, quadrature_order=6)
    result = solver.solve(backend="cpu", max_refinements=0)
    report = capsys.readouterr().err
    ndofs = result.potential_coefficients.size
    assert "element_order=2  quadrature_order=6" in report
    assert f"elements={len(mesh.elements)}  field_dofs={ndofs}  free_field_dofs={ndofs - 2}" in report

    x = mesh.nodes[:, 0]
    np.testing.assert_allclose(result.potential, 10.0 * x, atol=2e-11)
    np.testing.assert_allclose(result.electric_field[:, 0], -10.0, atol=2e-10)
    assert result.residual_norm < 1e-12


def test_1d_dielectric_interface_preserves_displacement() -> None:
    solver = ElectrostaticSolver(dim=1, outer_potential=None, x_range=(0.0, 1.0))
    solver.add_geometry(name='high_dk', material=materials.Material(epsilon=4.0, mu=1.0), shape=shapes.Interval(bounds=(0.5, 1.0)))
    solver.set_potential(potential=0.0, geometry='left')
    solver.set_potential(potential=1.0, geometry='right')
    result = solver.solve()

    x = result.coordinates[:, 0]
    left_field = np.median(result.electric_field[x < 0.4, 0])
    right_field = np.median(result.electric_field[x > 0.6, 0])
    assert left_field / right_field == pytest.approx(4.0, rel=2e-2)

    # Unaveraged P1 fields retain the jump right up to either side of the
    # interface, and normal displacement is continuous without smoothing.
    centers = result.coordinates[result.elements].mean(axis=1)[:, 0]
    expected_e = np.where(centers < 0.5, -1.6, -0.4)
    np.testing.assert_allclose(result.element_electric_field[:, 0], expected_e, atol=1e-10)
    from fem.electrostatics.solver import EPSILON_0
    np.testing.assert_allclose(
        result.element_displacement_field[:, 0], -1.6 * EPSILON_0, rtol=1e-10,
    )
    lengths = np.abs(np.diff(result.coordinates[result.elements, 0], axis=1)[:, 0])
    field_energy = 0.5 * np.sum(
        lengths * np.sum(result.element_electric_field * result.element_displacement_field, axis=1)
    )
    assert field_energy == pytest.approx(result.energy, rel=1e-12)


def test_2d_linear_solution_with_natural_top_and_bottom() -> None:
    solver = ElectrostaticSolver(dim=2, outer_potential=None, x_range=((0.0, 1.0), (0.0, 0.5))[0], y_range=((0.0, 1.0), (0.0, 0.5))[1])
    solver.set_potential(potential=0.0, geometry='left')
    solver.set_potential(potential=1.0, geometry='right')
    result = solver.solve()

    x = result.coordinates[:, 0]
    np.testing.assert_allclose(result.potential, x, atol=2e-10)
    np.testing.assert_allclose(result.electric_field[:, 0], -1.0, atol=2e-9)
    np.testing.assert_allclose(result.electric_field[:, 1], 0.0, atol=2e-9)


def test_charge_density_drives_poisson_solution() -> None:
    solver = ElectrostaticSolver(dim=1, x_range=(0.0, 1.0))
    solver.add_charge_density(density=1e-12, geometry=shapes.Interval(bounds=(0.0, 1.0)))
    result = solver.solve()

    assert result.potential.max() > 0.0
    peak = result.potential[np.argmax(result.potential)]
    assert peak == pytest.approx(1e-12 / (8.854_187_812_8e-12) / 8.0, rel=2e-3)


def test_curved_internal_conductor_is_conforming_and_fixed() -> None:
    solver = ElectrostaticSolver(dim=2, x_range=((0.0, 1.0), (0.0, 1.0))[0], y_range=((0.0, 1.0), (0.0, 1.0))[1])
    electrode = shapes.Circle(center=(0.5, 0.5), radius=0.15)
    solver.set_potential(potential=1.0, name='round_electrode', geometry=electrode)
    result = solver.solve()

    selected = electrode.contains(result.coordinates[:, 0], result.coordinates[:, 1])
    assert np.count_nonzero(selected) > 4
    np.testing.assert_allclose(result.potential[selected], 1.0)
    assert result.potential.min() >= -1e-12
    assert result.potential.max() <= 1.0 + 1e-12


def test_geometry_change_invalidates_mesh_and_solution() -> None:
    solver = ElectrostaticSolver(dim=1)
    solver.solve()
    assert solver.mesh_data is not None and solver.result is not None

    solver.add_geometry(material=materials.Material(epsilon=3.0, mu=1.0), shape=shapes.Interval(bounds=(0.2, 0.4)))

    assert solver.mesh_data is None
    assert solver.result is None
