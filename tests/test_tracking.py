"""Branch identity must be independent of solver rank and arbitrary basis choice."""

import numpy as np
import pytest

import fem
from fem.common._view_model import _Source
from fem.tracking.core import assign, clusters, compare
from fem.tracking.continuation import advance


def test_remesh_transports_only_the_reference_through_ambiguous_mixing():
    from fem.waveguide._mode_identity import _continue_remesh

    reference = dict(
        point_ids=np.arange(8),
        samples=np.eye(24, 2),
        polarizations=["TE"] * 2,
        directions=["forward"] * 2,
        labels=[(None, None)] * 2,
        next_id=2,
        mode_ids=[0, 1],
    )
    basis = np.eye(27, 2, dtype=complex)
    basis[8, 0] = 0.2
    samples = basis @ (np.array([[1, 1j], [1j, 1]]) / np.sqrt(2))
    vectors = np.eye(2, dtype=complex)
    info = [
        dict(degenerate_cluster=0, symmetry_irrep=None, symmetry_resolved=False) for _ in range(2)
    ]
    ids, next_id = _continue_remesh(
        np.arange(9), samples, vectors, info, ["TE"] * 2, ["forward"] * 2, reference, 0.5
    )
    assert ids == [0, 1] and next_id == 2
    assert all(row["mode_id"] is None and row["branch_ids"] == (0, 1) for row in info)
    np.testing.assert_allclose(abs(vectors), np.eye(2))
    np.testing.assert_allclose(samples, basis / np.linalg.norm(basis, axis=0), atol=1e-12)


def test_procrustes_leaves_an_already_separated_mode_out_of_the_tied_block():
    from fem.waveguide._mode_identity import _continue_remesh

    previous = np.eye(24, 3, dtype=complex)
    equal_mix = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)
    samples = previous.copy()
    samples[:, 1:] = previous[:, 1:] @ equal_mix
    reference = dict(
        point_ids=np.arange(8),
        samples=previous,
        polarizations=["TE"] * 3,
        directions=["forward"] * 3,
        labels=[(None, None)] * 3,
        next_id=3,
        mode_ids=[0, 1, 2],
    )
    rows = [
        dict(degenerate_cluster=0, symmetry_irrep=None, symmetry_resolved=False, unresolved_block=b)
        for b in (None, 1, 1)
    ]
    _continue_remesh(
        np.arange(8),
        samples,
        np.eye(3, dtype=complex),
        rows,
        ["TE"] * 3,
        ["forward"] * 3,
        reference,
        0.5,
    )
    assert rows[0]["mode_id"] == 0 and rows[0]["tracking_status"] == "matched"
    assert all(row["mode_id"] is None and row["branch_ids"] == (1, 2) for row in rows[1:])
    np.testing.assert_allclose(samples, previous, atol=1e-12)


def test_refinement_window_requires_a_shrinking_gap_and_overlapping_fields():
    from fem.waveguide._mode_identity import _refinement_windows

    basis = np.eye(3)
    directions = ["forward"] * 3
    reference = dict(directions=directions, values=np.array([0.9, 0.9005, 0.9007]))
    fine = np.array([0.9001, 0.9003, 0.9005])
    windows, drift = _refinement_windows(fine, directions, basis, basis, reference, 0.5, 1e-5)
    np.testing.assert_allclose(drift, [1e-4, 2e-4, 2e-4])
    assert windows[0, 1] == pytest.approx(3e-4)
    assert windows[1, 2] == 1e-5
    assert clusters(fine, 1e-5, pair_windows=windows) == [[0, 1], [2]]


def test_directional_gradients_separate_rotated_copies_and_preserve_ties():
    from fem.tracking.gradients import longitudinal_blocks

    rotation = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2.0)
    zero = np.zeros_like(rotation)
    material = (np.ones(2),) * 2
    hx, hy = np.diag([0.0, 1.0]) @ rotation, np.diag([1.0, 0.0]) @ rotation
    electric = [zero, zero, rotation]
    blocks = longitudinal_blocks(
        electric, [hx, hy, zero], np.zeros(2), 1.0, material, material, np.ones(2)
    )
    assert len(blocks) == 2
    np.testing.assert_allclose(abs(rotation @ np.column_stack(blocks)), np.eye(2)[::-1], atol=1e-12)
    tied = longitudinal_blocks(
        electric, [rotation, rotation, zero], np.zeros(2), 1.0, material, material, np.ones(2)
    )
    assert len(tied) == 1 and tied[0].shape == (2, 2)


def test_svd_transport_preserves_only_span_through_an_ambiguous_merge():
    seed = np.eye(3, 2, dtype=complex)
    rotation = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)
    sectors = ["TE", "TE"]
    _, start, counter = advance(None, seed, [[0], [1]], sectors, 0.5, 0, None)
    merge, previous, counter = advance(start, seed @ rotation, [[0, 1]], sectors, 0.5, counter, 0)
    assert all(r["mode_id"] is None and r["branch_ids"] == (0, 1) for r in merge)
    assert all(r["subspace_overlap"] > 0.9999999 for r in merge)
    split, _, _ = advance(previous, 1j * seed[:, ::-1], [[0], [1]], sectors, 0.5, counter, 1)
    assert [r["mode_id"] for r in split] == [1, 0]
    np.testing.assert_allclose([r["tracking_phase"] for r in split], -1j)
    collapsed = seed[:, [0, 0]]
    assert compare(seed, collapsed) == (0.0, None)
    rows, _, _ = advance(start, collapsed, [[0, 1]], sectors, 0.5, counter, 0)
    assert all(r["tracking_status"] == "rank_deficient" and r["mode_id"] is None for r in rows)


def test_gap_chaining_assignment_and_missing_branch():
    assert clusters([0.5, 0.50009, 0.50018], 1e-4) == [[0, 1], [2]]
    assert assign(np.array([[0.8, 0.49], [0.49, 0.0]]), 0.5) == {0: 0}
    seed = np.eye(2, dtype=complex)
    _, previous, counter = advance(None, seed, [[0], [1]], ["TE", "TM"], 0.5, 0, None)
    _, previous, counter = advance(previous, seed[:, :1], [[0]], ["TE"], 0.5, counter, 0)
    rows, _, _ = advance(previous, seed, [[0], [1]], ["TE", "TE"], 0.5, counter, 1)
    assert [r["mode_id"] for r in rows] == [0, 2]


def _ids(sweep):
    return [[m.mode_id for m in case] for case in sweep]


@pytest.mark.gmsh
def test_sweep_tracks_modes_through_a_rank_swap_and_lazy_plot(tmp_path):
    c = fem.C_0
    solver = fem.ModeSolver2D(frequency=1.07 * c, x_range=1.0, y_range=0.8)
    solver.mesh(resolution=(8, 7), element_order=2)
    sweep = solver.sweep(
        frequencies=c * np.array([0.9, 1.0, 1.07]),
        num_modes=2,
        neff_guess=0.82,
        backend="cpu",
        max_refinements=0,
        tracking=True,
        dense_linearization_limit=4,
    )
    assert _ids(sweep) == [[0, 1], [1, 0], [1, 0]]
    assert all(m.metadata["tracking_overlap"] > 0.99 for m in sweep[1])
    sweep.save(tmp_path / "branches.h5")
    restored = fem.load(tmp_path / "branches.h5")
    assert _ids(restored) == _ids(sweep)
    source = _Source(restored)
    assert source.follow_mode(source.case(0), source.case(1), 0) == 1
    assert "Branch 0" in source.info(source.case(1), 1)
    viewer = restored.show(block=False)
    try:
        viewer._case.setCurrentIndex(1)
        assert viewer._mode.value() == 1 and "Branch 0" in viewer._info.text()
        assert not viewer._status.currentMessage()
        viewer._case.setCurrentIndex(0)
        assert viewer._mode.value() == 0
    finally:
        viewer._clear_body()
        viewer._window.close()
    axis = restored.plot_dispersion().axes[0]
    assert axis.lines[0].get_label() == "Branch 0"
    np.testing.assert_allclose(
        axis.lines[0].get_ydata(), [sweep[i][j].neff.real for i, j in enumerate((0, 1, 1))]
    )


@pytest.mark.gmsh
def test_bloch_crossing_recovers_ids_without_reordering_bands(tmp_path):
    solver = fem.EigenfrequencySolver2D(
        x_range=1, z_range=1, periodic_axes=("x", "z"), polarization="TE"
    )
    solver.mesh(max_element_size=0.115, element_order=2)
    sweep = solver.sweep(
        kpoints=[(k, 0.12) for k in (-0.02, 0, 0.02)], num_modes=5, backend="cpu", tracking=True
    )
    assert np.all(np.diff(sweep.frequencies.real, axis=1) >= 0)
    ids = _ids(sweep)
    assert ids[0][2:4] == [2, 3] and ids[2][2:4] == [3, 2]
    assert all(m.metadata["subspace_overlap"] > 0.99 for m in list(sweep[1])[2:4])
    sweep.save(tmp_path / "bands.h5")
    restored = fem.load(tmp_path / "bands.h5")
    assert _ids(restored) == ids
    assert restored.sampled_gaps() == sweep.sampled_gaps()
    middle = restored[1]
    if middle[2].mode_id is None:
        assert middle.branch_fields(2).metadata["transported"]
        assert restored.branch(2)[1] is None
    restarted = solver.solve(kpoint=(0.02, 0.12), num_modes=5, backend="cpu", reference=middle)
    assert [m.mode_id for m in restarted] == ids[-1]
    source = _Source(restored)
    rank = source.follow_mode(source.case(0), source.case(1), 2)
    assert source.follow_mode(source.case(1), source.case(2), rank) == 3
    displayed = source.selected_mode(source.case(2), 3)
    original = source.case(2)[3]
    assert displayed.fields.metadata["field_representation"] == "physical"
    np.testing.assert_allclose(
        displayed.fields.values["Ey"],
        original.fields.values["Ey"] * original.metadata["tracking_phase"],
    )
    axis = restored.plot_dispersion().axes[0]
    line = next(l for l in axis.lines if l.get_label() == "Branch 2")
    assert line.get_ydata()[-1] == sweep.frequencies.real[2, 3]
    if ids[1][2] is None:
        assert np.ma.is_masked(line.get_ydata()[1])
        assert any(points.get_label() == "Unresolved" for points in axis.collections)


@pytest.mark.gmsh
@pytest.mark.parametrize(
    "factory, geom, mesh",
    [
        (fem.ModeSolver1D, {}, dict(resolution=22)),
        (fem.PeriodicModeSolver2D, dict(z_range=0.2), dict(resolution=(14, 3))),
        (
            fem.PeriodicModeSolver3D,
            dict(z_range=0.2, y_range=1.0),
            dict(max_element_size=0.22, element_order=1),
        ),
    ],
)
def test_other_guided_sweeps(factory, geom, mesh, tmp_path):
    solver = factory(frequency=fem.C_0, x_range=1.0, **geom)
    solver.mesh(**mesh)
    sweep = solver.sweep(
        frequencies=np.array([0.98, 1.0]) * fem.C_0,
        num_modes=2,
        neff_guess=0.86,
        max_refinements=0,
        backend="cpu",
        tracking=True,
    )
    assert len(set(_ids(sweep)[0]).intersection(_ids(sweep)[1])) >= 1
    sweep.save(tmp_path / "guided.h5")
    restored = fem.load(tmp_path / "guided.h5")
    assert _ids(restored) == _ids(sweep)
    assert restored.plot_dispersion().axes[0].lines


@pytest.mark.gmsh
def test_3d_bloch_sweep_is_indexed_by_branch(tmp_path):
    solver = fem.EigenfrequencySolver3D(
        x_range=1.0, y_range=1.0, z_range=1.0, periodic_axes=("x", "y", "z")
    )
    solver.mesh(max_element_size=0.41, element_order=1)
    sweep = solver.sweep(
        kpoints=[(0.0, 0.0, 0.0), (0.015, 0.0, 0.0)], num_modes=2, backend="cpu", tracking=True
    )
    assert all("mode_tracking" in case for case in sweep.solve_info)
    sweep.save(tmp_path / "cell.h5")
    assert _ids(fem.load(tmp_path / "cell.h5")) == _ids(sweep)


@pytest.mark.gmsh
@pytest.mark.parametrize("periodic", [True, False])
def test_cutoff_continuation_and_explicit_reference(tmp_path, periodic):
    f = fem.C_0
    if periodic:
        solver = fem.PeriodicModeSolver2D(
            frequency=0.51 * f, x_range=1.0, z_range=0.2, polarization="TE"
        )
        resolution = (12, 3)
    else:
        solver = fem.ModeSolver2D(frequency=0.51 * f, x_range=1.0, y_range=0.55)
        resolution = (9, 6)
    solver.mesh(resolution=resolution, element_order=2)
    options = dict(
        num_modes=1,
        neff_guess=0.1 - 0.1j,
        max_refinements=0,
        backend="cpu",
        dense_linearization_limit=4,
    )
    config = fem.ModeTracking()
    plain = solver.solve(frequency=0.49 * f, **options)
    continued = solver.solve(reference=plain, **options)
    assert continued.by_id(0).tracking.status == "matched"
    first = solver.solve(frequency=0.49 * f, tracking=config, **options)
    assert first[0].direction == "right-decaying"
    assert solver.frequency == 0.51 * f
    first.save(tmp_path / "below.h5")
    ref = fem.load(tmp_path / "below.h5")
    solver.refine(1.25)
    second = solver.solve(reference=ref, **options)
    assert second.by_id(0).direction == "forward"
    assert second[0].tracking.overlap > 0.88
    swept = solver.sweep(frequencies=np.array([0.49, 0.51]) * f, reference=ref, **options)
    assert [m.mode_id for m in swept.branch(0)] == [0, 0]
    assert all(m is None for m in swept.branch(800))
    with pytest.raises(KeyError):
        second.by_id(800)
    all_modes = solver.solve(
        selection=fem.ModeSelection(direction="all", propagating_only=True),
        tracking=fem.ModeTracking(phase_alignment=False),
        reference=ref,
        **options,
    )
    assert all_modes[0].classification == "propagating"
    assert all_modes[0].tracking.phase == 1


@pytest.mark.gmsh
def test_periodic_search_folds_target_and_preserves_physical_field():
    solver = fem.PeriodicModeSolver2D(
        frequency=fem.C_0, x_range=1.0, z_range=0.4, polarization="TE"
    )
    solver.mesh(resolution=(10, 12), element_order=2)
    opts = dict(num_modes=1, neff_guess=0.86 + 2.5, max_refinements=0, backend="cpu")
    first = solver.solve(tracking=True, **opts)
    extended = solver.solve(
        reference=first, selection=fem.ModeSelection(brillouin_zone="extended"), **opts
    )
    a, b = first[0], extended[0]
    assert -np.pi <= a.beta.real * a.period < np.pi < b.beta.real * b.period
    assert b.tracking.overlap > 0.99 and b.mode_id == a.mode_id
    assert a.neff == pytest.approx(b.folded_neff, abs=0.001)
    z = b.fields.z - b.fields.mesh_points[:, -1].min()
    np.testing.assert_allclose(
        b.folded_fields.values["Ey"] * np.exp(-1j * b.folded_beta * z),
        b.fields.values["Ey"] * np.exp(-1j * b.beta * z),
        atol=1e-12,
    )


@pytest.mark.gmsh
def test_exact_zone_boundary_retains_the_tem_wave_and_native_pencil(tmp_path):
    solver = fem.PeriodicModeSolver2D(
        frequency=fem.C_0, x_range=1.0, z_range=(0.13, 0.63), polarization="TM"
    )
    solver.mesh(resolution=(8, 10), element_order=2)
    options = dict(
        num_modes=2,
        max_refinements=0,
        backend="cpu",
        selection=fem.ModeSelection(propagating_only=True),
    )
    result = solver.solve(neff_guess=1.0, tracking=True, **options)
    result.save(tmp_path / "edge.h5")
    restored = fem.load(tmp_path / "edge.h5")
    other = solver.solve(neff_guess=-1.0, reference=restored, **options)
    for case in (result, restored, other):
        mode, higher = case
        assert mode.direction == "forward" and mode.mode_id == 0
        assert mode.beta.real * mode.period == pytest.approx(-np.pi)
        assert mode.native_neff == pytest.approx(1.0)
        assert higher.neff.real == pytest.approx(np.sqrt(0.75), abs=1e-4)
        assert abs(mode.bloch_multiplier + 1) < 1e-9
        z = mode.fields.z - 0.13
        np.testing.assert_allclose(
            mode.fields.values["Hy"] * np.exp(-1j * mode.beta * z),
            mode.native_fields.values["Hy"] * np.exp(-1j * mode.k0 * mode.native_neff * z),
            atol=1e-10,
        )
    assert other[0].tracking.overlap > 0.999
    np.testing.assert_allclose(solver.neff, other.neff)
    # The two gauges must also agree inside a transported linear combination.
    from dataclasses import replace
    from fem.tracking.api import combine_fields

    mode = restored[0]
    native = replace(mode, neff=mode.native_neff, fields=mode.native_fields)
    combined = combine_fields([mode, native], [0.5, 0.5], 0)
    np.testing.assert_allclose(combined.values["Hy"], mode.fields.values["Hy"], atol=1e-10)
    assert clusters([-1.0, 0.999999], 1e-5, period=2.0) == [[0, 1]]
    assert clusters([-1.0, 0.999999 + 0.1j], 1e-5, period=2.0) == [[0], [1]]


@pytest.mark.gmsh
def test_periodic_forward_wave_wraps_across_zone_edge(tmp_path):
    solver = fem.PeriodicModeSolver2D(
        frequency=fem.C_0, x_range=1.0, z_range=0.58, polarization="TE"
    )
    solver.mesh(resolution=(10, 15), element_order=2)
    sweep = solver.sweep(
        frequencies=fem.C_0 * np.array([0.98, 1.02]),
        num_modes=1,
        neff_guess=0.866,
        max_refinements=0,
        tracking=True,
        backend="cpu",
    )
    first, second = sweep.branch(0)
    assert first.direction == second.direction == "forward"
    assert first.neff.real > 0 > second.neff.real and second.tracking.overlap > 0.99
    sweep.save(tmp_path / "seam.h5")
    for result in (sweep, fem.load(tmp_path / "seam.h5")):
        real, imag = result.plot_dispersion().axes
        np.testing.assert_allclose(
            real.lines[0].get_ydata(), [first.neff.real, np.nan, second.neff.real]
        )
        assert len(imag.lines[0].get_ydata()) == 2


def test_direction_cutoff_and_pml_controls():
    from fem.tracking.selection import direction_codes, accept_direction, accept_pml

    powers = np.array([1.0, -1.0, 0.0, 0.0, 0.0], complex)
    roots = np.array([-1.0, 1.0, -0.1j, 0.1j, 0.0])
    codes = direction_codes(powers, roots, 1e-3)
    np.testing.assert_array_equal(codes, [1, -1, 2, -2, 0])
    np.testing.assert_array_equal(
        accept_direction(codes, fem.ModeSelection()), [True, False, True, False, False]
    )
    np.testing.assert_array_equal(
        accept_direction(codes, fem.ModeSelection(direction="backward")),
        [False, True, False, True, False],
    )
    np.testing.assert_array_equal(
        accept_pml(np.array([0.1, 0.9, 0.1]), np.array([0.7, 0.5, 1.2]), fem.ModeSelection()),
        [True, False, False],
    )
    assert accept_pml(0.9, 1.2, fem.ModeSelection(max_pml_fraction=None, max_pml_growth=None))
    with pytest.raises(fem.ConfigurationError):
        fem.ModeSelection(max_pml_growth=-1.0)
