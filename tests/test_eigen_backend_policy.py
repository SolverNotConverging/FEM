"""Public eigenvalue APIs consistently warn on auto fallback and reject unavailable GPU."""
import numpy as np
import pytest
from scipy.constants import c

from fem.common import _pardiso, gpu, _gpu_arnoldi as hybrid
from fem.common.errors import BackendCapabilityError


FAMILIES = ['waveguide_1d', 'waveguide_2d', 'periodic_te', 'periodic_tm', 'periodic_3d']


def make_solver(family, mesh):
    import fem
    options = dict(num_modes=1, neff_guess=np.sqrt(.75), max_refinements=0)
    if family == 'waveguide_1d':
        solver = fem.ModeSolver1D(frequency=c, x_range=1.)
        if mesh:
            solver.mesh(resolution=16)
    elif family == 'waveguide_2d':
        solver = fem.ModeSolver2D(frequency=c, x_range=1., y_range=.5)
        if mesh:
            solver.mesh(resolution=(5, 3))
    elif family in ('periodic_te', 'periodic_tm'):
        solver = fem.PeriodicModeSolver2D(frequency=c, x_range=1., z_range=.5,
                                         polarization='TE' if family == 'periodic_te' else 'TM')
        if family == 'periodic_tm':
            options['neff_guess'] = 1.
        if mesh:
            solver.mesh(max_element_size=.25)
    elif family == 'periodic_3d':
        solver = fem.PeriodicModeSolver3D(frequency=c, x_range=1., y_range=.5, z_range=.5)
        if mesh:
            solver.mesh(max_element_size=.3)
    return solver, solver.solve, options


def unavailable(monkeypatch, missing):
    def failure():
        raise ImportError(missing)
    monkeypatch.setattr(gpu, 'is_available', lambda: missing != 'cuDSS')
    monkeypatch.setattr(gpu, 'require_available', failure if missing == 'cuDSS' else lambda: None)
    monkeypatch.setattr(hybrid, 'probe_hybrid_available', failure)
    from fem.common import _gpu_resident_arnoldi as resident
    monkeypatch.setattr(resident, 'probe_resident_available', failure)


@pytest.mark.parametrize('family', FAMILIES)
@pytest.mark.parametrize('missing', ['cuDSS', 'kernel compilation'])
def test_explicit_gpu_fails_before_meshing_or_cpu_calculation(monkeypatch, family, missing):
    unavailable(monkeypatch, missing)
    solver, solve, options = make_solver(family, mesh=False)
    with pytest.raises(BackendCapabilityError, match="backend='gpu'"):
        solve(backend='gpu', **options)
    assert solver.mesh_data is None


@pytest.mark.parametrize('family', FAMILIES)
@pytest.mark.parametrize('missing', ['cuDSS', 'kernel compilation'])
def test_auto_warns_and_completes_cpu_eigenproblem(monkeypatch, family, missing):
    unavailable(monkeypatch, missing)
    solver, solve, options = make_solver(family, mesh=True)
    with pytest.warns(RuntimeWarning, match='falling back to CPU') as captured:
        result = solve(backend='auto', **options)
    assert len(captured) == 1
    selected = (result.metadata['backend'] if family.startswith('periodic') else result.backend)
    assert selected == 'cpu'
    assert len(result) == 1 and np.isfinite(result[0].neff)
    assert result[0].residual < 1e-8


@pytest.mark.parametrize('family', FAMILIES)
def test_pardiso_sparse_modes_match_scipy_and_reuse_factors(monkeypatch, family):
    if not _pardiso.is_available():
        pytest.skip('Optional oneMKL PARDISO runtime is unavailable')
    _, solve, options = make_solver(family, mesh=True)
    if family == 'waveguide_1d':
        options['dense_limit'] = 4
    elif family == 'waveguide_2d':
        options['dense_linearization_limit'] = 4
    else:
        options['eigensolver'] = 'sparse'

    with monkeypatch.context() as baseline:
        baseline.setattr(_pardiso, 'is_available', lambda: False)
        reference = solve(backend='cpu', **options)

    calls = {}
    execute = _pardiso._PardisoSystem.execute

    def track(system, phase, *args, **kwargs):
        calls.setdefault(system, []).append(phase)
        return execute(system, phase, *args, **kwargs)

    monkeypatch.setattr(_pardiso._PardisoSystem, 'execute', track)
    accelerated = solve(backend='cpu', **options)
    if family == 'waveguide_1d':
        assert set(accelerated.metadata['methods'].values()) == {'pardiso-shift-invert'}
    else:
        assert accelerated[0].metadata['eigensolver'] == 'pardiso-shift-invert'
    factors = [phases for phases in calls.values() if 12 in phases]
    assert len(factors) == (2 if family == 'waveguide_1d' else 1)
    for phases in factors:
        assert phases[0] == 12 and phases[-1] == -1
        assert len(phases[1:-1]) > 1 and set(phases[1:-1]) == {33}
    assert accelerated[0].neff == pytest.approx(reference[0].neff, abs=1e-8)
    assert accelerated[0].residual < 1e-8
