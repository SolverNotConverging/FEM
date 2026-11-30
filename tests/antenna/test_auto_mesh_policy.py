"""Driven mesh sizing and adaptive marking, including frequency rebuilds."""

import pytest

import fem
from benchmarks.amr_observables.amr_observables import two_port_guide


@pytest.mark.parametrize("length,epsilon", [(0.55, 1.0), (0.275, 1.44)])
def test_guide_uses_rf_normal_for_different_lengths_and_fills(length, epsilon):
    solver = two_port_guide(length, epsilon)
    mesh = solver.mesh()
    assert mesh.info["mesh_preset"] == "normal"
    assert mesh.info["size"] == pytest.approx(solver.wavelength / 5)
    assert solver._marking_weights == {}


def test_preset_survives_higher_sweep_frequency_and_adaptation():
    solver = two_port_guide()
    solver.mesh("Coarse", element_order=1)
    solver.configure_adaptivity(marking_strategy="fraction_of_worst_error", refinement_backend="gmsh")
    high = 1.1 * solver.frequency
    result = solver.sweep(frequencies=[solver.frequency, high], backend="cpu", max_refinements=1)
    case = result.cases[-1]
    first, last = case.solve_info["adaptive_history"]
    assert "s_parameter_delta" not in first
    assert first["marking_strategy"] == "fraction_of_worst_error"
    assert last["mesh_preset"] == "coarse"
    assert last["elements"] > first["elements"]
    assert case.mesh_data.info["size"] == pytest.approx(fem.C_0 / high / 8.75)


def test_manual_sizing_and_marking_controls():
    solver = two_port_guide()
    solver.mesh(wavelength_elements=5)
    solver.configure_adaptivity(marking_fraction=0.3, refinement_factor=1.4, marking_weights={"interface": 2})
    result = solver.solve(backend="cpu", max_refinements=0, adaptive_tolerance=10.0)
    (record,) = result.solve_info["adaptive_history"]
    assert record["marking_weights"] == {"interface": 2} and "s_parameter_delta" not in record
    assert (record["marking_strategy"], record["marking_fraction"], record["refinement_factor"]) == ("bulk", 0.3, 1.4)
    assert result.mesh_data.info["size"] == pytest.approx(0.2)
    assert result.mesh_data.info["mesh_preset"] is None
