"""Public eigenvalue APIs use the selected shift-invert factor and fall back on readiness failures."""
import numpy as np
import pytest

from scipy.constants import c

from fem.common import _pardiso, gpu, _gpu_arnoldi as hybrid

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
    monkeypatch.setattr("fem.common.linalg.machine", lambda: "x86_64")
    monkeypatch.setattr(_pardiso, "is_available", lambda: False)

    def failure():
        raise ImportError(missing)
    monkeypatch.setattr(gpu, 'is_available', lambda: missing != 'cuDSS')
    monkeypatch.setattr(gpu, 'require_available', failure if missing == 'cuDSS' else lambda: None)
    monkeypatch.setattr(hybrid, 'probe_hybrid_available', failure)
    from fem.common import _gpu_resident_arnoldi as resident
    monkeypatch.setattr(resident, 'probe_resident_available', failure)


@pytest.mark.parametrize('family', FAMILIES)
@pytest.mark.parametrize('missing', ['cuDSS', 'kernel compilation'])
@pytest.mark.parametrize('request_name', ['auto', 'gpu'])
def test_explicit_gpu_is_strict_and_small_auto_uses_scipy(monkeypatch, family, missing, request_name):
    unavailable(monkeypatch, missing)
    solver, solve, options = make_solver(family, mesh=True)
    if request_name == "gpu":
        from fem import BackendCapabilityError
        with pytest.raises(BackendCapabilityError, match=missing):
            solve(backend=request_name, **options)
        return
    result = solve(backend=request_name, **options)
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

@pytest.mark.parametrize('family', FAMILIES)
@pytest.mark.parametrize('request_name, expected', [('cpu', 'sparta-cpu'), ('gpu', 'sparta-metal')])
def test_modal_families_reuse_selected_sparta_factors(monkeypatch, family, request_name, expected):
    from contextlib import contextmanager
    from scipy.sparse.linalg import splu
    from fem.common import _sparta, linalg

    monkeypatch.setattr(linalg, "machine", lambda: "arm64")
    monkeypatch.setattr(linalg, "system", lambda: "Darwin")
    monkeypatch.setattr(_sparta, "is_available", lambda backend: True)
    solves_per_factor = []

    @contextmanager
    def factorized(matrix, backend):
        assert backend == expected
        factor = splu(matrix.tocsc())
        solves_per_factor.append(0)

        def solve(rhs):
            solves_per_factor[-1] += 1
            return factor.solve(rhs)

        yield solve

    monkeypatch.setattr(_sparta, "factorized", factorized)
    _, solve, options = make_solver(family, mesh=True)
    if family == "waveguide_1d":
        options["dense_limit"] = 4
    result = solve(backend=request_name, **options)
    assert len(solves_per_factor) == (2 if family == 'waveguide_1d' else 1)
    assert min(solves_per_factor) > 1
    assert result[0].residual < 1e-8
