"""Scene object identity, source ownership and integrated charge balance."""
import numpy as np
import pytest

import fem


def test_boundary_label_cannot_assign_voltage_to_unrelated_pec():
    s = fem.ElectrostaticSolver(dim=1, outer_potential=None)
    bar = s.add_layer(name="bar", material=fem.materials.PEC, x_range=(0.4, 0.6))
    with pytest.raises(fem.GeometryError, match="PEC conductor"):
        s.set_potential(geometry="left", potential=0, name="bar")
    assert not s.geometry.potentials
    s.set_potential(geometry="left", potential=0, name="lo")
    s.set_potential(geometry="right", potential=1, name="hi")
    with pytest.raises(fem.ConfigurationError, match="bar"):
        s.mesh()
    s.set_potential(geometry=bar, potential=.25)
    result = s.solve(max_refinements=0, backend="scipy")
    x = result.coordinates[:, 0]
    np.testing.assert_allclose(result.potential[(x >= .4) & (x <= .6)], .25)


@pytest.mark.parametrize("name", ["drive", "outer"])
def test_uncharged_interval_accounts_for_all_electrode_charge(name):
    s = fem.ElectrostaticSolver(dim=1, x_range=1)
    if name == "outer":
        with pytest.raises(fem.GeometryError, match="reserved"):
            s.set_potential(geometry="right", potential=1, name=name)
        assert not s.geometry.potentials
        return
    s.set_potential(geometry="right", potential=1, name=name)
    result = s.solve(max_refinements=0, backend="cpu")
    assert abs(sum(result.conductor_charges.values())) < 1e-8 * fem.EPSILON_0


def test_object_charge_moves_and_is_removed_but_fixed_source_stays():
    s = fem.ElectrostaticSolver(dim=1, x_range=1)
    bar = s.add_layer(x_range=(0., .2), material=fem.Material(epsilon=2))
    s.add_charge_density(geometry=bar, density=1.)
    s.add_charge_density(geometry=fem.shapes.Interval(bounds=(.3, .4)), density=2.)
    s.set_shape(geometry=bar, shape=fem.shapes.Interval(bounds=(.6, .8)))
    with pytest.raises(fem.ConfigurationError):
        s.set_material(geometry=bar, material=fem.materials.PEC)
    probes = np.array([[.1], [.35], [.7]])
    np.testing.assert_array_equal(s.geometry.charge_at(probes), [0., 2., 1.])
    result = s.solve(backend="scipy", max_refinements=0)
    assert sum(result.conductor_charges.values()) == pytest.approx(-.4)
    s.remove(geometry=bar)
    np.testing.assert_array_equal(s.geometry.charge_at(probes), [0., 2., 0.])


def test_voltage_assignment_survives_move_and_invalid_edits():
    s = fem.ElectrostaticSolver(dim=1)
    bar = s.add_layer(name="bar", material=fem.materials.PEC, x_range=(.25, .5))
    assigned = s.set_potential(geometry=bar, potential=1)
    updated = s.set_potential(geometry=bar, potential=2)
    assert updated.id == assigned.id
    for value in (True, "3", np.nan):
        with pytest.raises(fem.ConfigurationError):
            s.set_potential(geometry=bar, potential=value)
    s.set_shape(geometry=bar, shape=fem.shapes.Interval(bounds=(.5, .75)))
    result = s.solve(backend="scipy", max_refinements=0)
    x = result.coordinates[:, 0]
    np.testing.assert_allclose(result.potential[(x >= .5) & (x <= .75)], 2.)
    s.remove(geometry=bar)
    assert not s.geometry.potentials
