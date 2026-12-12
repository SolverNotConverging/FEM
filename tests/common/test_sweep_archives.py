"""All lazy sweeps bind case reads to the exact file whose index was opened."""

import h5py
import numpy as np
import pytest

import fem
from fem.__main__ import main
from fem.common import MeshSnapshot
from fem.common.schema import SCHEMA


def _modal(periodic, scale=1):
    if periodic:
        solver = fem.PeriodicModeSolver2D(
            frequency=fem.C_0, x_range=1, z_range=0.5, polarization="TE"
        )
        solver.mesh(max_element_size=0.25, element_order=1)
    else:
        solver = fem.ModeSolver1D(frequency=fem.C_0, x_range=1)
        solver.mesh(resolution=24)
    return solver.sweep(
        frequencies=fem.C_0 * np.array([scale, scale + 0.1]), num_modes=1,
        neff_guess=0.86, backend="cpu", max_refinements=0,
    )


def _bands():
    solver = fem.EigenfrequencySolver2D(
        x_range=1, z_range=1, periodic_axes=("x", "z"), polarization="TE"
    )
    solver.mesh(max_element_size=0.25, element_order=1)
    return solver.sweep(kpoints=[(0.1, 0), (0.2, 0)], num_modes=2, backend="cpu")


def _network():
    points = np.vstack((np.zeros((1, 3)), np.eye(3)))
    mesh = MeshSnapshot(points, np.arange(4)[None], ("x", "y", "z"), {}, {})
    cases = []
    for index in range(2):
        modal = {("A", 1): np.array([0.5j, 0.3]), ("B", 1): np.array([0.3, 0.6j])}
        if index:
            modal["B", 2] = np.array([0.7, 0])
        cases.append(fem.AntennaResult(
            frequency=(1 + index) * 1e9, channels=(("A", 1), ("B", 1)),
            incident=np.array([1j, index]), modal_s_parameters=modal,
            huygens=None, radiated_power=0, _mesh_snapshot=mesh, electric_field=np.ones((3, 1)),
            port_modes={}, current_facets=None, surface_current=None, accepted_power=0,
            metadata={"backend": "cpu", "requested_backend": "auto", "solve_seconds": index + 0.5},
        ))
    return fem.AntennaSweep(tuple(cases))


@pytest.mark.parametrize("family", ["periodic", "waveguide", "antenna", "eigenfrequency"])
def test_lazy_cases_check_identity_on_replacement(tmp_path, family):
    path = tmp_path / "new" / "sweep.h5"
    modal = family in ("periodic", "waveguide")
    original = (_modal(family == "periodic") if modal
                else _network() if family == "antenna" else _bands())
    original.save(path)
    previous = fem.load(path)
    np.testing.assert_allclose(previous.frequencies, original.frequencies)
    assert len(previous.solve_info) == len(original)
    for live, saved in zip(original.solve_info, previous.solve_info, strict=True):
        assert set(live) == set(saved)
        for key in ("backend", "requested_backend", "solve_seconds", "method", "stopping_reason"):
            assert live.get(key) == saved.get(key)
        with pytest.raises(TypeError):
            saved["backend"] = "invalid"
    # Prime the cache, then replace with an identically shaped sweep.
    assert previous[0].mesh_data is not None
    replacement = _modal(family == "periodic", 1.25) if modal else original
    replacement.save(path)
    with pytest.raises(fem.PersistenceError, match="replaced"):
        previous[0]
    with pytest.raises(fem.PersistenceError, match="replaced"):
        previous[1]
    current = fem.load(path)
    np.testing.assert_allclose(current.frequencies, replacement.frequencies)
    if family == "periodic":
        mode = current[0][0]
        assert mode.index == replacement[0][0].index == 0
        assert mode.metadata["eigensolver"] == replacement[0][0].metadata["eigensolver"]
        assert mode.fields.metadata["sampling"] == replacement[0][0].fields.metadata["sampling"]
        assert current[0].mode(mode.index).neff == mode.neff
        assert mode.k0 == pytest.approx(2 * np.pi * current.frequencies[0] / fem.C_0)
    current.save(path)
    np.testing.assert_allclose(fem.load(path).frequencies, replacement.frequencies)
    with pytest.raises(fem.PersistenceError):
        current[1]


@pytest.mark.parametrize("family", ["antenna", "eigenfrequency"])
def test_compact_indices_can_be_used_without_opening_fields(tmp_path, family, capsys):
    antenna = family == "antenna"
    result = _network() if antenna else _bands()
    path = result.save(tmp_path / "view.h5")
    loaded = fem.load(path)
    if antenna:
        np.testing.assert_allclose(loaded[0].electric_field, result[0].electric_field)
        assert ("B", 2) not in loaded[0].modal_s_parameters
        assert ("B", 2) in loaded[1].modal_s_parameters
    else:
        assert loaded[0].mesh_data is loaded[1].mesh_data
        assert loaded.kpoints == result.kpoints
    with h5py.File(path, "r+") as handle:
        assert handle.attrs["schema"] == SCHEMA
        assert len(handle["mesh_snapshots"]) == 1
        del handle["cases/0/result" if antenna else "cases/0/modes/0/field"]
    assert main(["inspect", str(path)]) == 0
    assert "case_count=2" in capsys.readouterr().out
    loaded = fem.load(path)
    np.testing.assert_allclose(loaded.frequencies, result.frequencies)
    assert len(loaded.solve_info) == len(result)
    if antenna:
        assert loaded.solve_info[0]["requested_backend"] == "auto"
        assert loaded.solve_info[1]["solve_seconds"] == 1.5
        np.testing.assert_allclose(loaded.s_parameters, result.s_parameters)
        np.testing.assert_allclose(loaded.active_s_parameters, result.active_s_parameters)
        assert np.isnan(loaded.modal_s_parameters["B", 2][0]).all()
        assert len(loaded.plot().axes) == 2
    else:
        np.testing.assert_allclose(loaded.frequencies, result.frequencies)
        assert loaded.plot_dispersion().axes
    with pytest.raises(fem.PersistenceError):
        loaded[0]


def test_waveguide_uses_one_snapshot_and_validates_index(tmp_path):
    path = _modal(False).save(tmp_path / "waveguide.h5")
    with h5py.File(path, "r+") as handle:
        assert len(handle["mesh_snapshots"]) == 1
        assert handle["cases/0/mesh"].id == handle["cases/1/mesh"].id
        handle["index/neff"][0] += 0.1
    with pytest.raises(fem.PersistenceError, match="index"):
        fem.load(path)[0]


@pytest.mark.parametrize("name,value", [
    ("result_kind", "unknown"), ("schema", "1.0"), ("archive_id", "nonsense"),
    ("case_count", 2), ("dimension", 2),
])
def test_single_header_validation(tmp_path, name, value):
    original = _modal(False)[0]
    path = original.save(tmp_path / "single.h5")
    with h5py.File(path, "r+") as handle:
        handle.attrs[name] = value
    with pytest.raises(fem.PersistenceError):
        fem.load(path)


def test_periodic_case_frequency_must_match_index(tmp_path):
    path = _modal(True).save(tmp_path / "periodic.h5")
    with h5py.File(path, "r+") as handle:
        handle["cases/000000"].attrs["k0"] = 123.0
    with pytest.raises(fem.PersistenceError, match="index"):
        fem.load(path)[0]
