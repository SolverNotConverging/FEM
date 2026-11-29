"""Result envelopes and lazy sweep behavior across FEM families."""
from fem.common import materials
import h5py
import numpy as np
import pytest

from fem.common import PersistenceError


def test_old_archive_is_rejected(tmp_path):
    import fem
    path = tmp_path/'old.h5'
    with h5py.File(path,'w') as archive:
        archive.attrs['format'] = 'old-result'
    with pytest.raises(PersistenceError, match='[Ii]ncompatible'):
        fem.load(path)


def test_periodic_sweep_lazy_roundtrip_and_context(tmp_path, monkeypatch):
    from fem.periodic import PeriodicModeSolver2D, PeriodicSweepResult
    from fem import load
    cases=[]
    for frequency in (10e9, 11e9):
        solver=PeriodicModeSolver2D(frequency=frequency,x_range=.02,z_range=.005)
        solver.mesh(max_element_size=.004)
        cases.append(solver.solve(num_modes=1, neff_guess=.66, max_refinements=0))
    sweep=PeriodicSweepResult.from_results(cases)
    path=tmp_path/'sweep.h5'
    sweep.save(path)
    from fem.periodic.persistence import PeriodicH5Archive
    original = PeriodicH5Archive.load_case
    reads=[]
    def read(self,index,*args,**kwargs):
        reads.append(index)
        return original(self,index,*args,**kwargs)
    monkeypatch.setattr(PeriodicH5Archive,'load_case',read)
    loaded=load(path)
    assert isinstance(loaded,PeriodicSweepResult) and len(loaded)==2
    assert not reads
    case=loaded[1]
    assert reads==[1]
    np.testing.assert_array_equal(case.neff,cases[1].neff)
    assert case.mesh_data.metadata['context']['outer_boundary']=='pec'
    loaded.save(path)  # Atomic replacement while reading the old lazy archive.
    assert len(load(path))==2
    figure=case.plot(component='Ey')
    assert figure.axes


def test_electrostatic_archive_preserves_tensor_and_boundaries(tmp_path):
    from fem.electrostatics import ElectrostaticSolver
    from fem import load
    solver=ElectrostaticSolver(x_range=1.0, outer_potential=None, background_material=materials.Material(epsilon=((2.0, 0.25), (0.25, 1.0)), mu=1.0))
    solver.set_potential(potential=0.0, name='ground', geometry='left')
    solver.set_potential(potential=1.0, name='drive', geometry='right')
    solver.mesh(max_element_size=.2)
    result=solver.solve(max_refinements=0)
    path=tmp_path/'static.h5'
    result.save(path)
    loaded=load(path)
    context=loaded.mesh_data.metadata['context']
    assert len(context['potentials'])==2
    assert context['background']==result.mesh_data.metadata['context']['background']
    np.testing.assert_array_equal(loaded.element_displacement_field,result.element_displacement_field)
    with h5py.File(path,'r+') as archive:
        archive.attrs['time_convention']='exp(-i*omega*t)'
    with pytest.raises(PersistenceError,match='time_convention'):
        load(path)
