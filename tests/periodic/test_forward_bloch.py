import numpy as np
import pytest
from scipy import linalg

from benchmarks.periodic_forward_bloch.periodic_forward_bloch import antenna_cell, compare, right_propagator


def test_one_way_propagator_matches_inside_roots_of_reciprocal_pencil():
    # Complex, unequal LR and RL blocks exercise reciprocity without mirror symmetry.
    upper = np.array([[.8 - .1j, .2 + .3j], [-.7 + .1j, .5 + .05j]])
    diagonal = np.array([[1.2 + .6j, .2 - .02j], [.2 - .02j, -.8 + .9j]])
    zero, identity = np.zeros_like(upper), np.eye(2)
    both = linalg.eigvals(np.block([[zero, identity], [-upper.T, -diagonal]]),
                          np.block([[identity, zero], [zero, upper]]))
    right = linalg.eigvals(right_propagator(diagonal, upper))
    np.testing.assert_allclose(np.sort_complex(right), np.sort_complex(both[abs(both) < 1]),
                               rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.sort_complex(1 / right), np.sort_complex(both[abs(both) > 1]),
                               rtol=1e-12, atol=1e-12)


def test_pml_check_keeps_negative_phase_forward_antenna_branch(capsys):
    kept = compare(antenna_cell(.4e-3), (15., 10.), .02)
    assert len(kept) == 1
    mode = kept[0]
    # Independent outgoing Fourier boundary at the same nominal mesh size.
    assert mode.neff == pytest.approx(-.01331236 - .09037452j, abs=2e-4)
    assert mode.power.real > 0 and abs(mode.multiplier) < 1
    assert mode.layer_ratio < 1
    report = capsys.readouterr().out
    assert "PML-sensitive, field grows across PML" in report
