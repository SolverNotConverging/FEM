from types import SimpleNamespace

import numpy as np
import pytest

import fem
from fem.common._modal_pml import _compare
from fem.periodic._pml_decay import rms_ratio


def test_mixed_faces_and_frequency_sweep_keep_applied_profiles(tmp_path):
    guide = fem.ModeSolver1D(frequency=fem.C_0, x_range=(-1., 1.))
    guide.add_layer(x_range=(-.23, .23), material=fem.Material(epsilon=9.))
    guide.add_pml(thickness=.15, sigma_max=2., direction="left")
    automatic = guide.add_pml(direction="right")
    guide.mesh(max_element_size=.06)
    cases = list(guide.sweep(frequencies=[.9*fem.C_0, fem.C_0], max_refinements=0,
                             direction="forward", backend="cpu", neff_guess=2.9, num_modes=2))
    for case in cases:
        assert case.solve_info["requested_direction"] == "forward"
        assert case.solve_info["pml_converged"]
        fixed, auto = case.solve_info["pml_profiles"]
        assert (fixed["direction"], fixed["sigma_max"], auto["direction"]) == ("x-", 2., "x+")
        assert auto["sigma_max"] == pytest.approx(1.5 * automatic.sigma_max * fem.C_0 / case.frequency)
        assert auto["thickness"] == pytest.approx(automatic.thickness)
        assert min(case.solve_info["pml_history"][-1]["overlaps"]) > .99
    loaded = fem.load(cases[0].save(tmp_path / "modal.h5"))
    assert loaded.solve_info["pml_converged"]
    np.testing.assert_allclose(loaded.solve_info["pml_history"][-1]["matched_neff"], cases[0].neff)
    assert loaded.mesh_data.metadata["context"]["pmls"][1]["sigma_max"] == cases[0].solve_info["pml_profiles"][1]["sigma_max"]


def test_automatic_face_above_ground_preserves_the_outgoing_mode(tmp_path):
    solver = fem.PeriodicModeSolver2D(frequency=20e9, x_range=.01, z_range=.008, polarization="TM")
    solver.add_rectangle(x_range=(0., .00127), z_range=(0., .008), material=fem.Material(epsilon=10.2))
    solver.add_rectangle(x_range=(.00127, .00132), z_range=(.001, .002), material=fem.materials.PEC)
    pml = solver.add_pml(direction="x+")
    assert pml.thickness == pytest.approx(.0025)
    solver.mesh("Fine")
    modes = solver.solve(neff_guess=0., direction="forward", num_modes=1, max_refinements=2, backend="cpu")
    assert modes.solve_info["pml_converged"]
    assert modes[0].power.real > 0 and modes[0].neff == pytest.approx(-.01347-.09092j, abs=5e-4)
    assert modes[0].metadata["pml_rms_ratio"] < 1.
    check = modes.solve_info["pml_history"][-1]
    assert check["imag_changes"][0] < .00091 and check["overlaps"][0] > .99
    loaded = fem.load(modes.save(tmp_path / "grounded.h5"))
    assert loaded[0].metadata["pml_rms_ratio"] == modes[0].metadata["pml_rms_ratio"]
    assert loaded.solve_info["pml_converged"]


def test_unstable_leakage_and_failed_trial_never_claim_convergence(monkeypatch):
    solver = fem.ModeSolver1D(frequency=fem.C_0, x_range=2.)
    solver.add_pml(direction="x+", max_pml_checks=1)
    solver.mesh(resolution=32, element_order=1)
    options = dict(direction="forward", num_modes=1, neff_guess=.94, backend="cpu",
                   max_refinements=0, adaptive_tolerance=10.)
    result = solver.solve(**options)
    assert not result.solve_info["pml_converged"] and not result.solve_info["adaptive_converged"]
    assert result.solve_info["adaptive_history"][-1]["status"] == "pml_limit"
    original = solver._reassemble_frequency

    def fail_stronger():
        if solver._pml_strength_step:
            raise fem.SolverError("trial failed")
        original()

    monkeypatch.setattr(solver, "_reassemble_frequency", fail_stronger)
    recovered = solver.solve(**options)
    assert recovered.solve_info["pml_history"][-1]["reason"] == "trial failed"
    assert solver._pml_strength_step == 0 and solver.result is recovered
    np.testing.assert_allclose(solver.neff, recovered.neff)


def test_mode_matching_checks_leakage_and_accepts_rotated_degenerate_subspaces():
    before = SimpleNamespace(neff=np.array([2.-.001j, 2.-.001j, 1.-.002j]))
    after = SimpleNamespace(neff=np.array([1.-.002j, 2.-.0012j, 2.-.0012j]))
    fields = np.eye(3)
    rotated = np.column_stack((fields[:, 2], (fields[:, 0]+fields[:, 1])/np.sqrt(2),
                               (fields[:, 0]-fields[:, 1])/np.sqrt(2)))
    policies = [SimpleNamespace(relative_tolerance=.01, absolute_tolerance=1e-5)]
    check = _compare(before, after, fields, rotated, policies)
    assert not check["converged"] and check["mode_converged"] == [False, False, True]
    np.testing.assert_allclose(check["overlaps"], 1.)
    after.neff[1:] = before.neff[0]
    assert _compare(before, after, fields, rotated, policies)["converged"]


def test_growth_screen_uses_excited_tangential_fields():
    bands = {"x+": (np.array([1., 0.]), np.array([0., 1.]))}
    assert rms_ratio(bands, primary=np.array([1., 2j])) == pytest.approx(2.)
    electric = np.array([[1., 1e8], [1., .5], [0., 0.]])
    assert rms_ratio(bands, electric=electric, magnetic=np.zeros_like(electric)) == pytest.approx(.5)


def test_forward_1d_root_in_a_passive_negative_index_guide():
    guide = fem.ModeSolver1D(frequency=fem.C_0, x_range=1.,
                             background_material=fem.Material(epsilon=-4-.08j, mu=-1-.02j))
    mode = guide.solve(direction="forward", num_modes=1, max_refinements=0, backend="cpu")[0]
    assert mode.neff == pytest.approx(-2.-.04j, abs=1e-9)
    assert mode.power.real > 0
