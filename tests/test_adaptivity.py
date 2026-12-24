"""Adaptive API contracts and coarse-start integration for every FEM backend."""
from fem.common import materials, shapes

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.constants import c

from fem.adaptivity import run_adaptive, validate_controls
from fem.waveguide import ModeSolver1D, ModeSolver2D
from fem.periodic import PeriodicModeSolver2D, PeriodicModeSolver3D
from fem.common.errors import ConfigurationError as WaveConfigurationError


def modal_case(kind):
    if kind == "scalar":
        return ModeSolver1D(frequency=c, x_range=1.0), {"num_modes": 3, "neff_guess": .85}
    if kind == "vector":
        return ModeSolver2D(frequency=c, x_range=1.0, y_range=0.5), {"num_modes": 1, "neff_guess": .85}
    if kind == "periodic":
        return PeriodicModeSolver2D(frequency=c, x_range=1.0, z_range=0.25, polarization='TE'), {"num_modes": 1, "neff_guess": .85}


def diagnostics(result):
    return result.metadata if hasattr(result, "metadata") else result.solve_info


@pytest.mark.parametrize("kind", ["scalar", "periodic"])
@pytest.mark.parametrize("count", [1, 3])
def test_modal_sweep_archive_dispersion_and_field_view(kind, count, tmp_path):
    import fem

    solver, options = modal_case(kind)
    frequencies = c * np.linspace(.98, 1., count)
    sweep = solver.sweep(frequencies=frequencies, max_refinements=0, backend="cpu",
                         direction="forward", **options)
    assert solver.result is sweep
    loaded = fem.load(sweep.save(tmp_path / "sweep.h5"))
    np.testing.assert_array_equal(loaded.frequencies, frequencies)
    assert type(sweep) is type(loaded)
    for original, saved in zip(sweep, loaded, strict=True):
        np.testing.assert_allclose(saved.neff, original.neff)
    viewer = loaded.show(block=False)
    try:
        if kind == "periodic":
            assert [viewer._component.itemText(i) for i in range(viewer._component.count())] == [
                "E", "H", "Ex", "Ey", "Ez", "Hx", "Hy", "Hz", "Dispersion"
            ]
            assert viewer._component.currentText() == "E" and viewer._plotter is not None
            viewer._component.setCurrentText("Dispersion")
            axes = viewer._canvas.figure.axes
        else:
            assert viewer._component.currentText() == "E"
            assert viewer._mesh.isChecked() and viewer._material.isChecked()
            viewer._component.setCurrentText("Dispersion")
            axes = viewer._canvas.figure.axes
        expected = np.asarray([case.neff[0] for case in sweep])
        for axis, values in zip(axes, (expected.real, expected.imag), strict=True):
            if kind == "periodic":
                shown = axis.collections[0].get_offsets()
                np.testing.assert_allclose(shown[:, 0], frequencies / 1e9)
                np.testing.assert_allclose(shown[:, 1], values)
            else:
                np.testing.assert_allclose(axis.lines[0].get_ydata(), values)
        viewer._case.setCurrentIndex(count - 1)
        viewer._component.setCurrentText("E")
        assert not viewer._status.currentMessage()
        assert viewer._current_case().frequency == frequencies[-1]
    finally:
        viewer._clear_body()
        viewer._window.close()


@pytest.mark.parametrize("refinement", ["manual", "adaptive"])
def test_higher_frequency_sweep_keeps_accepted_intervals(refinement):
    solver, options = modal_case("scalar")
    solver.mesh("Fine")
    if refinement == "manual":
        solver.refine(4)
    else:
        solver.solve(backend="cpu", max_refinements=1, adaptive_tolerance=1e-12, **options)
    nodes = solver.mesh_data.nodes.copy()
    low, high = solver.sweep(frequencies=[c, 1.01*c], max_refinements=0, backend="cpu", **options)
    for result in (low, high):
        np.testing.assert_array_equal(result.mesh_data.coordinates.ravel(), nodes)
    resized = solver._frequency_case(20*c).mesh_data
    assert np.isin(nodes, resized.nodes).all()
    assert np.diff(resized.nodes).max() <= 1.000001 / 200


def test_sweep_samples_resonance_on_shared_final_mesh():
    solver, options = modal_case("scalar")
    frequencies = c * np.array([.92, .95, 1., 1.02])
    results = list(solver.sweep(frequencies=frequencies, adaptation_frequencies=frequencies[1:2],
                                max_refinements=2, adaptive_tolerance=1e-12, backend="cpu", **options))
    for result in results:
        np.testing.assert_array_equal(result.solve_info["mesh_adaptation_frequencies"], frequencies[[1, -1]])
        np.testing.assert_array_equal(result.mesh_data.coordinates, results[-1].mesh_data.coordinates)
    assert results[-1].solve_info["max_refinements"] == 1


def test_component_goal_tolerances_and_consecutive_passes():
    solver, _ = modal_case("scalar")
    solver.configure_goal_convergence(lambda r: r, relative_tolerance=[.01, 0], absolute_tolerance=[0, .001],
                                      minimum_passes=4, consecutive_checks=2)
    history = []
    for step, (small, passed) in enumerate([(0, False), (.0005, False), (.005, False), (.0054, False), (.0057, True)]):
        record = {}
        assert solver._goal_check([1000 + step, small], history, record) == passed
        history.append(record)
    assert record["goal_physical_passes"] == 5 and record["goal_successful_checks"] == 2


def test_driven_curvature_and_bulk_loss_size_the_material_boundary():
    from fem import Material, ScatteringSolver2D
    solver = ScatteringSolver2D(frequency=c, x_range=(-1., 1.), y_range=(-1., 1.), polarization="TM")
    solver.add_geometry(shape=shapes.Circle(center=(0., 0.), radius=.14), material=Material(epsilon=2-20j))
    counts = []
    for settings in ({}, {"geometry_tolerance": .0003}, {"resolve_skin_depth": True}):
        mesh = solver.mesh(max_element_size=.14, **settings)
        counts.append(np.count_nonzero(np.isclose(np.linalg.norm(mesh.coordinates, axis=1), .14)))
    assert counts[1] > counts[0] and counts[2] > counts[0]


def test_normal_antenna_mesh_resolves_the_port_aperture():
    from benchmarks.amr_observables.amr_observables import two_port_guide
    solver = two_port_guide()
    counts = []
    for settings in ({"max_element_size": .2}, {"preset": "Normal"}):
        mesh = solver.mesh(**settings)
        x, y, z = mesh.coordinates.T
        counts.append(np.count_nonzero(np.isclose(z, .275) & (abs(x) <= .36 + 1e-10) & (abs(y) <= .15 + 1e-10)))
    assert counts[1] > counts[0]


def test_cylinder_growth_feedback_retries_before_assembly():
    from benchmarks.amr_observables.amr_observables import inclusion
    result, _, measured, exact = inclusion(None, dict(backend="cpu", max_refinements=2,
                                                     max_pml_refinements=0, adaptive_tolerance=1e-9))
    first, middle, last = result.solve_info["adaptive_history"]
    assert first["growth_retries"] >= 1
    for start, end in ((first, middle), (middle, last)):
        assert start["achieved_growth"] == pytest.approx(end["elements"] / start["elements"])
        assert 1 < start["achieved_growth"] < 2.
    assert np.linalg.norm(measured - exact) / np.linalg.norm(exact) < .01


def test_marking_weights_change_local_ranking_without_changing_residual():
    from skfem import Basis, MeshTet
    from fem.adaptivity.driven import driven_residual
    from fem.common.tet_hcurl import tetrahedral_element

    mesh = MeshTet().refined()
    basis = Basis(mesh, tetrahedral_element(1), intorder=5, elements=np.arange(mesh.nelements))
    coeff = np.random.default_rng(137).normal(size=basis.N)
    eps = 1. + mesh.p[:, mesh.t].mean(axis=1)[0]
    args = (basis, coeff, eps, np.ones(mesh.nelements), 3., 5)
    terms = {}
    base, residual, components = driven_residual(*args, component_indicators=terms)
    weighted, physical, report = driven_residual(*args, marking_weights={"interface": 4.})
    np.testing.assert_allclose(base, sum(terms.values()))
    np.testing.assert_allclose(weighted, base + 3.*terms["interface"])
    assert physical == residual and report == components
    assert not np.array_equal(weighted.argsort(), base.argsort())


def test_periodic_tm_measures_electric_flux_jump():
    solver = PeriodicModeSolver2D(frequency=c, x_range=1., z_range=.25, polarization="TM",
                                  boundary=materials.PMC)
    solver.mesh(max_element_size=.2)
    result = solver.solve(backend="cpu", num_modes=1, neff_guess=.85,
                          max_refinements=1, adaptive_tolerance=1e-8)
    first, last = result.metadata["adaptive_history"]
    assert first["residual"] > 1e-4
    assert last["elements"] > first["elements"]
    assert last["residual"] < first["residual"]


@pytest.mark.gmsh
@pytest.mark.parametrize("kind", ["scalar", "vector", "periodic", "periodic3d"])
def test_modal_sweep_reuses_high_frequency_mesh(kind, capsys):
    if kind == "periodic3d":
        solver = PeriodicModeSolver3D(frequency=c, x_range=1., y_range=.5, z_range=.25)
        options = {"num_modes": 1, "neff_guess": .85}
    else:
        solver, options = modal_case(kind)
    low, high = solver.sweep(frequencies=[.95 * c, 1.05 * c], max_refinements=1,
                             adaptive_tolerance=1e-9, backend="cpu", **options)
    assert solver.frequency == c
    assert high.solve_info["max_refinements"] == 1
    assert low.solve_info["max_refinements"] == 0
    assert low.solve_info["mesh_adaptation_frequency"] == high.frequency
    np.testing.assert_array_equal(low.mesh_data.elements, high.mesh_data.elements)
    np.testing.assert_array_equal(low.mesh_data.coordinates, high.mesh_data.coordinates)
    assert low[0].beta != high[0].beta
    output = capsys.readouterr().err
    assert "Frequency sweep" in output and "2/2" in output
    assert "elements=" in output and "residual=" in output and "tolerance=" in output


@pytest.mark.gmsh
@pytest.mark.parametrize("kind", ["scalar", "vector", "periodic"])
def test_default_budget_refines_coarse_modes_and_reduces_residual(kind):
    solver, options = modal_case(kind)
    coarse = solver.solve(max_refinements=0, adaptive_tolerance=1e-5, **options)
    before = diagnostics(coarse)
    assert len(before["adaptive_history"]) == 1
    assert not before["adaptive_converged"]
    result = solver.solve(adaptive_tolerance=1e-5, **options)
    info = diagnostics(result)
    history = info["adaptive_history"]
    expected_backend = {"scalar": "native", "vector": "mmg2d", "periodic": "gmsh"}[kind]
    assert all(row["refinement_backend"] == expected_backend for row in history[:-1])
    assert info["max_refinements"] == 2
    assert len(history) == 3
    assert history[-1]["status"] == "refinement_limit"
    assert history[-1]["elements"] > history[0]["elements"]
    assert info["adaptive_residual"] < before["adaptive_residual"]
    assert abs(result[0].neff - np.sqrt(.75)) < 3e-3
    if kind == "periodic":
        mesh = solver.mesh_data
        np.testing.assert_allclose(mesh.nodes[mesh.slave_nodes, 0], mesh.nodes[mesh.master_nodes, 0])
    stopped = solver.solve(adaptive_tolerance=100., **options)
    assert len(diagnostics(stopped)["adaptive_history"]) == 1
    assert diagnostics(stopped)["adaptive_converged"]


@pytest.mark.gmsh
def test_3d_periodic_coarse_start_regenerates_valid_constraints():
    solver = PeriodicModeSolver3D(frequency=10000000000.0, x_range=0.02, y_range=0.01, z_range=0.005, background_material=materials.Material(epsilon=2.25, mu=1.0))
    result = solver.solve(adaptive_tolerance=1e-05, num_modes=1, neff_guess=1.3)
    history = result.metadata["adaptive_history"]
    assert len(history) == 3
    assert history[-1]["status"] == "refinement_limit"
    assert all(row["refinement_backend"] == "gmsh" for row in history[:-1])
    assert result[0].residual < 1e-8
    expected = np.sqrt(2.25 - (np.pi / (.02 * solver.k0))**2)
    assert abs(result[0].neff - expected) < .01
    pairs = solver.mesh_data.periodic_node_pairs
    nodes = solver.mesh_data.nodes
    np.testing.assert_allclose(nodes[pairs[:, 0], :2], nodes[pairs[:, 1], :2], atol=1e-12)


@pytest.mark.parametrize("value", [-1, 1.5, np.nan, np.inf, True, np.bool_(True), "2", [], 1j])
def test_invalid_refinement_budget(value):
    with pytest.raises(ValueError, match="max_refinements"):
        validate_controls(value, .05)


@pytest.mark.parametrize("value", [0, -1, np.nan, np.inf, True, np.bool_(True), "0.05", [], 1j, np.complex128(.05)])
def test_invalid_residual_threshold(value):
    with pytest.raises(ValueError, match="adaptive_tolerance"):
        validate_controls(2, value)


def test_manual_refinement_after_adaptation_retains_fine_intervals():
    solver, options = modal_case("scalar")
    solver.solve(max_refinements=3, adaptive_tolerance=1e-5, **options)
    previous_minimum = np.diff(solver.mesh_data.nodes).min()
    refined = solver.refine()
    assert np.diff(refined.nodes).max() <= previous_minimum / 2 * (1 + 1e-12)


@pytest.mark.parametrize("kind", ["scalar", "vector", "periodic"])
def test_public_controls_are_validated_before_solving(kind):
    solver, options = modal_case(kind)
    with pytest.raises((ValueError, WaveConfigurationError), match="max_refinements"):
        solver.solve(max_refinements=-1, **options)


def test_failed_solve_consumes_budget_and_remesh_failure_restores_state():
    @dataclass
    class Result:
        metadata: dict

    owner = SimpleNamespace(mesh="coarse", solution=None)
    def solve():
        if owner.mesh == "coarse":
            raise RuntimeError("coarse eigensolve failed")
        owner.solution = Result({})
        return owner.solution

    def refine(indicators):
        owner.mesh = "fine"

    result = run_adaptive(owner, solve, lambda result: (np.ones(2), .1), refine,
                          max_refinements=1, adaptive_tolerance=.1, retry_errors=(RuntimeError,))
    assert result is owner.solution
    assert [step["status"] for step in result.metadata["adaptive_history"]] == ["solve_failed", "tolerance"]
    def fail(indicators):
        owner.mesh = "broken"
        raise RuntimeError("remeshing failed")

    with pytest.raises(RuntimeError, match="remeshing failed"):
        run_adaptive(owner, lambda: result, lambda result: (np.ones(2), 1.), fail,
                     max_refinements=1, adaptive_tolerance=.1)
    assert owner.mesh == "fine"


@pytest.mark.parametrize("order", [1, 2])
def test_dielectric_edge_between_fixed_exterior_vertices_stays_active(order):
    from fem import ElectrostaticSolver, Material
    solver = ElectrostaticSolver(dim=2, x_range=1., y_range=1.)
    solver.add_geometry(shape=shapes.Rectangle(bounds=((.5, 1.), (0., 1.))), material=Material(epsilon=4))
    solver.set_potential(geometry="right", potential=1.)
    mesh = solver.mesh(max_element_size=2., element_order=order, material_aware=False,
                       interface_refinement=None, boundary_refinement=None)
    result = solver.solve(max_refinements=0, backend="cpu")
    interface = np.flatnonzero(np.all(np.isclose(mesh.nodes[mesh.mesh.facets, 0], .5), axis=0))
    assert len(interface) == 1 and solver.fixed_mask[mesh.mesh.facets[:, interface]].all()
    assert not solver._prescribed_facets[interface].any()
    if order == 2:
        _, _, basis = solver._assemble()
        fixed, *_ = solver._dirichlet_data(basis)
        assert not fixed[basis.facet_dofs[:, interface]].any()
    assert result.adaptive_residual > .05
    assert len(solver.solve(max_refinements=1, backend="cpu").elements) > len(mesh.elements)


def test_thin_periodic_pml_is_sampled_and_changes_the_pencil():
    from fem.periodic.assembly_2d import assemble_periodic_system_2d
    solver = PeriodicModeSolver2D(frequency=c, x_range=1., z_range=1., polarization="TE")
    solver.add_pml(thickness=.001, direction="x")
    mesh = solver.mesh()
    x = solver.system.basis.global_coordinates()[0] / solver.k0
    for a, b in zip(np.linspace(0, .001, 4)[:-1], np.linspace(0, .001, 4)[1:], strict=True):
        assert ((a < x) & (x < b)).all(axis=1).any()
        assert ((1-b < x) & (x < 1-a)).all(axis=1).any()
    vacuum = assemble_periodic_system_2d(mesh, polarization="TE", frequency=c, k0=solver.k0,
                                         material_at=solver.geometry.material_at)
    assert np.linalg.norm((solver.system.A0 - vacuum.A0).data) > 0.


def test_curved_interface_trace_uses_the_adjacent_cell_tag():
    from skfem import InteriorFacetBasis
    from fem import Material
    solver = ModeSolver2D(frequency=c, x_range=1., y_range=1.)
    solver.add_geometry(shape=shapes.Circle(center=(.5, .5), radius=.2), material=Material(epsilon=4))
    mesh = solver.mesh(max_element_size=.1)
    first, second = mesh.mesh.f2t
    ids = np.flatnonzero((second >= 0) & (mesh.element_tags[first] != mesh.element_tags[second]))
    assert len(ids)
    for side in (0, 1):
        space = InteriorFacetBasis(solver.system.basis.mesh, solver.system.basis.elem, facets=ids, side=side)
        eps, _ = solver.system.material_at.on_cells(*(space.global_coordinates()/solver.k0), cells=space.tind)
        expected = np.where(mesh.element_tags[space.tind] == 2, 4., 1.)
        assert np.all(eps == expected[None, :, None])


def test_refined_interval_tags_survive_archive(tmp_path):
    from fem import Material, load
    solver, options = modal_case("scalar")
    solver.add_geometry(shape=shapes.Interval(bounds=(.55, .8)), material=Material(epsilon=4))
    solver.mesh(max_element_size=.1)
    result = solver.solve(**options, backend="cpu", max_refinements=1, adaptive_tolerance=1e-8)
    path = tmp_path / "guide.h5"
    result.save(path)
    for mesh in (result.mesh_data, load(path).mesh_data):
        center = mesh.coordinates[mesh.elements].mean(axis=1)[:, 0]
        np.testing.assert_array_equal(mesh.metadata["element_tags"], 1 + ((center > .55) & (center < .8)))


@pytest.mark.parametrize("limit,status", [("max_elements", "element_limit"), ("max_dofs", "dof_limit")])
def test_modal_budget_retains_last_mesh_and_reports_quality(limit, status):
    solver, options = modal_case("vector")
    mesh = solver.mesh(max_element_size=.25)
    result = solver.solve(**options, backend="cpu", adaptive_tolerance=1e-7,
                          **{limit: len(mesh.elements) if limit == "max_elements" else solver.system.basis.N})
    final, = result.solve_info["adaptive_history"]
    assert final["status"] == status and solver.mesh_data is mesh
    assert 0 < final["minimum_quality"] <= final["quality_p05"] <= 1
    assert np.linalg.norm(list(final["residual_components"].values())) == pytest.approx(final["residual"])


def test_anisotropic_background_uses_cross_component_wavelength():
    from fem import Material
    solver = PeriodicModeSolver2D(frequency=c, x_range=.012, z_range=.012, polarization="TE",
                                  background_material=Material(epsilon=(1, 100, 1), mu=(1, 1, 100)))
    assert solver.mesh().info.requested_maximum_edge == pytest.approx(.01 / 8)


def test_chord_tolerance_reduces_linear_geometry_area_and_capacitance_error():
    from fem import ElectrostaticSolver, EPSILON_0
    exact = 2 * np.pi * EPSILON_0 / np.log(.4 / .16)
    errors = []
    for tolerance in (.01, .0002):
        solver = ElectrostaticSolver(dim=2, x_range=1., y_range=1.)
        disk = shapes.Circle(center=(.5, .5), radius=.16)
        ground = shapes.Difference(shape=shapes.Rectangle(bounds=((0., 1.), (0., 1.))),
                                   tool=shapes.Circle(center=(.5, .5), radius=.4))
        solver.set_potential(geometry=disk, potential=1., name="core")
        solver.set_potential(geometry=ground, potential=0.)
        mesh = solver.mesh(max_element_size=.15, interface_refinement=None, boundary_refinement=None,
                           geometry_order=1, geometry_tolerance=tolerance)
        result = solver.solve(max_refinements=0, backend="cpu")
        owned = mesh.potential_cells[solver.geometry.potentials[0].id]
        vertices = mesh.nodes[mesh.elements[owned]]
        area = .5 * abs(np.linalg.det(vertices[:, 1:] - vertices[:, :1])).sum()
        errors.append([abs(area / (np.pi * .16**2) - 1), abs(2 * result.energy / exact - 1)])
    assert np.all(np.array(errors[1]) < errors[0])


def test_pml_layer_convergence_against_stretched_guide():
    solver = PeriodicModeSolver2D(frequency=c, x_range=1., z_range=.15, polarization="TE")
    thickness, sigma, order = .1, 3., 3
    solver.add_pml(thickness=thickness, direction="x", sigma_max=sigma, order=order)
    # The two polynomial stretches give this exact complex plate separation.
    separation = 1 - 2j * thickness * sigma / (order + 1)
    exact = np.sqrt(1 - (.5 / separation)**2)
    errors = []
    for n in (1, 4):
        solver.mesh(max_element_size=.14, pml_layers=n)
        result = solver.solve(num_modes=1, neff_guess=exact, backend="cpu", max_refinements=0)
        errors.append(abs(result[0].neff - exact))
        step = result.solve_info["adaptive_history"][0]
        assert 0 < step["max_mode_pml_fraction"] < 1
        assert np.hypot(step["physical_residual"], step["pml_residual"]) == pytest.approx(step["residual"])
    assert errors[1] < .1 * errors[0]


def test_smooth_field_with_no_jumps_has_nonzero_volume_residuals():
    from skfem import MeshTri, Basis, ElementTriP2
    from fem.adaptivity.policy import maxwell_residual
    basis = Basis(MeshTri().refined(), ElementTriP2(), intorder=5)
    def fields(space, coefficient):
        x, y = space.global_coordinates()
        electric = np.stack((x, y, 0*x)).astype(complex)
        return electric, np.zeros_like(electric)
    def material(cells, x, y):
        unit = np.ones((3, *x.shape))
        return unit, unit
    _, residual, parts = maxwell_residual(basis, fields, material, axes=(0, 1), neff=0)
    assert parts["interface"] < 1e-12
    assert parts["element_pde"] > 0 and parts["divergence"] > 0
    assert residual == pytest.approx(np.linalg.norm(list(parts.values())))


def test_manual_refinement_preserves_coax_field_accuracy():
    from benchmarks.coaxial_waveguide_adaptivity.coaxial_waveguide_adaptivity import make_solver, field_errors, INNER_RADIUS
    solver = make_solver()
    options = dict(num_modes=1, backend="cpu", dense_linearization_limit=4, adaptive_tolerance=1e-10)
    before = solver.solve(max_refinements=3, **options)
    before_error = field_errors(before[0], solver.system.basis.dx / solver.k0**2)
    after_mesh = solver.refine(1.5)
    after = solver.solve(max_refinements=0, **options)

    def near_conductor(mesh):
        vertices = mesh.coordinates[mesh.elements]
        near = np.linalg.norm(vertices.mean(axis=1), axis=1) < 1.5 * INNER_RADIUS
        return np.median(np.linalg.norm(vertices[near, 1] - vertices[near, 0], axis=1))

    assert after_mesh.info.elements > len(before.mesh_data.elements)
    assert near_conductor(after.mesh_data) < near_conductor(before.mesh_data)
    after_error = field_errors(after[0], solver.system.basis.dx / solver.k0**2)
    assert after_error["electric_relative_l2_error"] < before_error["electric_relative_l2_error"]


def test_failed_periodic_solve_refines_the_accepted_local_mesh(monkeypatch):
    from fem.periodic.exceptions import SolverError
    solver, options = modal_case("periodic")
    previous = solver.solve(**options, backend="cpu", max_refinements=3, adaptive_tolerance=1e-8)
    native_solve = solver._solve_once
    def fail_once(*args, **kwargs):
        monkeypatch.setattr(solver, "_solve_once", native_solve)
        raise SolverError("retry on a finer mesh")
    monkeypatch.setattr(solver, "_solve_once", fail_once)
    result = solver.solve(**options, backend="cpu", max_refinements=1, adaptive_tolerance=1e-8)
    assert result.solve_info["adaptive_history"][0]["status"] == "solve_failed"
    assert len(result.mesh_data.elements) > len(previous.mesh_data.elements)
    assert result.solve_info["adaptive_residual"] < previous.solve_info["adaptive_residual"]


@pytest.mark.parametrize("shape, exact", [
    (shapes.Sphere(center=(.5, .5, .5), radius=.1), 4 * np.pi * .1**3 / 3),
    (shapes.Cylinder(center=(.5, .5), radius=.1, z_range=(.2, .8)), .6 * np.pi * .1**2),
])
def test_periodic_3d_curvature_controls_material_volume(shape, exact):
    solver = PeriodicModeSolver3D(frequency=c, x_range=1., y_range=1., z_range=1.)
    solver.add_geometry(shape=shape, material=materials.Material(epsilon=2))
    errors = []
    for tolerance in (None, .00035):
        mesh = solver.mesh(geometry_tolerance=tolerance, element_order=1)
        assert mesh.info.geometry_order == 2
        volume = solver.system.basis.dx[mesh.element_tags == 2].sum() / solver.k0**3
        errors.append(abs(volume / exact - 1))
        slave, master = mesh.periodic_node_pairs.T
        np.testing.assert_allclose(mesh.nodes[slave, :2], mesh.nodes[master, :2], atol=1e-12)
    assert errors[1] < errors[0] < .001
    assert solver._discretize_options["geometry_tolerance"] == tolerance


def test_linear_interval_estimator_integrates_odd_primary_field():
    from fem.waveguide.adaptive import estimate_1d
    def material(x):
        return (np.ones((3, *x.shape)),) * 2
    mesh = SimpleNamespace(nodes=np.array([0., 1.]), info=SimpleNamespace(element_order=1), element_tags=None)
    solver = SimpleNamespace(mesh_data=mesh, geometry=SimpleNamespace(
        transformed_material_at=material, pmls=[], outer_boundary="pec"),
        k0=1., _quadrature_order=2, _refinement_weights=lambda count: (1.,) * count,
        _boundary_masks=lambda x: (np.zeros(len(x)-1, bool), *np.zeros((2, len(x)), bool)))
    mode = SimpleNamespace(polarization="TE", neff=0., metadata={"nodal_primary": [-1., 1.],
        "midpoint_primary": [0.]}, fields=SimpleNamespace(metadata={"active_elements": [True]}))
    _, residual, components, _ = estimate_1d(solver, [mode])
    assert components["element_pde"] == pytest.approx(1/np.sqrt(13))
    assert residual == pytest.approx(components["element_pde"])


@pytest.mark.parametrize("policy, status", [({"max_growth": 1.01}, "growth_limit"),
                                           ({"minimum_quality": .99}, "quality_limit")])
def test_bad_candidate_restores_periodic_mesh(policy, status):
    solver, options = modal_case("periodic")
    mesh = solver.mesh()
    solver.configure_adaptivity(**policy)
    result = solver.solve(**options, backend="cpu", max_refinements=2, adaptive_tolerance=1e-10)
    assert solver.mesh_data is mesh
    assert result.solve_info["adaptive_history"][-1]["status"] == status
    assert not result.solve_info["adaptive_converged"]


def test_stagnation_retains_solution_and_names_dominant_component():
    @dataclass
    class Result:
        metadata: dict

    owner = SimpleNamespace(mesh=1)
    def refine(_):
        owner.mesh += 1
    result = run_adaptive(owner, lambda: Result({}), lambda r: (np.ones(1), 1., {"interface": 1.}),
                          refine, max_refinements=6, adaptive_tolerance=.1)
    final = result.metadata["adaptive_history"][-1]
    assert (owner.mesh, final["status"], final["dominant_component"]) == (4, "stagnation", "interface")
    assert final["stagnating_components"] == ["interface"]


def test_default_periodic_3d_curvature_resolves_a_subcell_inclusion():
    radius = .008
    solver = PeriodicModeSolver3D(frequency=c, x_range=1., y_range=1., z_range=1.)
    solver.add_geometry(shape=shapes.Sphere(center=(.5, .5, .5), radius=radius),
                        material=materials.Material(epsilon=2))
    mesh = solver.mesh(element_order=1)
    volume = solver.system.basis.dx[mesh.element_tags == 2].sum() / solver.k0**3
    assert volume == pytest.approx(4*np.pi*radius**3 / 3, rel=.001)


def test_periodic_3d_refinement_preserves_narrow_gap():
    solver = PeriodicModeSolver3D(frequency=c, x_range=1., y_range=1., z_range=1.)
    for interval in ((0., .49), (.51, 1.)):
        solver.add_geometry(shape=shapes.Box(bounds=(interval, (0., 1.), (0., 1.))),
                            material=materials.Material(epsilon=2))
    mesh = solver.mesh(element_order=1, geometry_tolerance=.002, max_element_size=.3)
    for generation in range(2):
        if generation:
            mesh = solver.refine(1.2)
        vertices = mesh.nodes[mesh.elements[mesh.element_tags == 1]]
        volume = abs(np.linalg.det(vertices[:, 1:] - vertices[:, :1])).sum() / 6
        assert volume == pytest.approx(.02)
        assert vertices[..., 0].min() == pytest.approx(.49)
        assert vertices[..., 0].max() == pytest.approx(.51)
        slave, master = mesh.periodic_node_pairs.T
        np.testing.assert_allclose(mesh.nodes[slave, :2], mesh.nodes[master, :2], atol=1e-12)
        assert solver._discretize_options["geometry_tolerance"] == .002


@pytest.mark.parametrize("dim", [2, 3])
def test_mmg_directional_adaptation_preserves_charge_and_tags(dim):
    import fem
    from fem import EPSILON_0
    shape = shapes.Rectangle if dim == 2 else shapes.Box
    solver = fem.ElectrostaticSolver(dim=dim)
    slab = shape(bounds=((.4, .6),) + ((0., 1.),)*(dim-1))
    solver.add_geometry(shape=slab, material=fem.Material(epsilon=2.), name="charged slab")
    solver.add_charge_density(geometry=slab, density=EPSILON_0)
    solver.mesh(max_element_size=.31, element_order=1, boundary_refinement=None)
    solver.configure_adaptivity(anisotropic=True)
    result = solver.solve(max_refinements=1, adaptive_tolerance=1e-8, backend="cpu")
    first, last = result.adaptive_history
    assert first["refinement_backend"] == f"mmg{dim}d" and "fallback_reason" not in first
    assert last["elements"] > first["elements"]
    centers = result.coordinates[result.elements].mean(axis=1)
    inside = (centers[:, 0] > .4) & (centers[:, 0] < .6)
    slab_tag = next(k for k, name in result.mesh.physical_names.items() if name == "charged slab")
    np.testing.assert_array_equal(result.mesh.element_tags == slab_tag, inside)
    np.testing.assert_allclose(result.mesh.charge_density / EPSILON_0, inside)
    assert abs(sum(result.conductor_charges.values()) / EPSILON_0 + .2) < 1e-9


def test_mmg_metric_refines_across_residual_gradient():
    from fem.adaptivity.remeshing import _directional_metric, _relative_gradients
    centers = np.stack(np.meshgrid(np.arange(3.), np.arange(3.)), axis=-1).reshape(-1, 2)
    _, gradient = _relative_gradients(centers, centers[:, 0]+1.)
    metric, = _directional_metric(gradient[4:5], np.ones(1))
    assert metric[0, 0] > metric[1, 1] > 0.
    assert abs(metric[0, 1]) < 1e-12


def test_mmg_failure_retries_gmsh_with_diagnostic(monkeypatch):
    import fem
    import fem.adaptivity.remeshing as remeshing
    adapt_region = remeshing._adapt_region
    def shifted_candidate(*args):
        vertices, cells = adapt_region(*args)
        return vertices + .001, cells
    monkeypatch.setattr(remeshing, "_adapt_region", shifted_candidate)
    solver = fem.ElectrostaticSolver(dim=2)
    solver.add_charge_density(geometry=shapes.Rectangle(bounds=((0., 1.),)*2), density=1e-11)
    solver.mesh(max_element_size=.3, element_order=1)
    result = solver.solve(backend="cpu", adaptive_tolerance=1e-8, max_refinements=1)
    first, last = result.adaptive_history
    assert first["refinement_backend"] == "gmsh" and "protected vertex" in first["fallback_reason"]
    assert last["elements"] > first["elements"]

@pytest.mark.parametrize("label,density", [
    ("Extremely fine", 20), ("Extra fine", 16), ("Finer", 12), ("Fine", 10),
    ("Normal", 8), ("Coarse", 7), ("Coarser", 6), ("Extra coarse", 5), ("Extremely coarse", 4),
])
def test_initial_mesh_accepts_menu_labels(label, density):
    solver = ModeSolver1D(frequency=c, x_range=24.)
    mesh = solver.mesh(label)
    assert mesh.info.requested_maximum_edge == pytest.approx(1 / density)
    assert mesh.info.elements == 24 * density
    assert solver.mesh(preset=label, element_order=1).info.requested_maximum_edge == pytest.approx(.5 / density)


@pytest.mark.parametrize("solver,normal_edge", [
    (lambda: ModeSolver2D(frequency=c, x_range=.4, y_range=.4), .1),
    (lambda: PeriodicModeSolver2D(frequency=c, x_range=.5, z_range=.4), .125),
    (lambda: PeriodicModeSolver3D(frequency=c, x_range=.4, y_range=.3, z_range=.25), .1),
])
def test_modal_preset_generates_finer_initial_mesh(solver, normal_edge):
    model = solver()
    coarse = model.mesh("Coarse")
    fine = model.mesh(preset="Fine")
    assert coarse.info.requested_maximum_edge == pytest.approx(normal_edge * 8/7)
    assert fine.info.requested_maximum_edge == pytest.approx(normal_edge * .8)
    assert fine.info.elements > coarse.info.elements
    for bad in ({"preset": "Super fine"}, {"preset": "Fine", "wavelength_elements": 4},
                {"preset": "Fine", "max_element_size": 1.}):
        with pytest.raises(WaveConfigurationError, match="preset"):
            model.mesh(**bad)
    assert model.mesh_data is fine


@pytest.mark.parametrize("strategy,options,expected", [
    ("growth", {"target_growth": 1.7}, [2, 0, 1]),
    ("fraction_of_elements", {"marking_fraction": .2}, [2, 0]),
    ("fraction_of_worst_error", {"marking_fraction": .6}, [0, 2]),
    ("bulk", {"marking_fraction": .5}, [2]),
])
def test_rf_marking_strategies(strategy, options, expected):
    solver, _ = modal_case("periodic")
    solver.configure_adaptivity(marking_strategy=strategy, **options)
    weights = np.array([49., 9., 100., 4., 3., 3., 2., 1., 1., 0.])
    np.testing.assert_array_equal(solver._mark_cells(weights, 2), expected)


def test_modal_sweep_rebuilds_preset_for_shorter_wavelength():
    solver = ModeSolver1D(frequency=c, x_range=4.)
    initial = solver.mesh("Fine")
    low, high = solver.sweep(frequencies=[c, 2*c], num_modes=1, neff_guess=.9,
                             max_refinements=0, backend="cpu")
    assert len(high.mesh_data.elements) == 2 * initial.info.elements
    np.testing.assert_array_equal(low.mesh_data.coordinates, high.mesh_data.coordinates)
    assert high.solve_info["adaptive_history"][0]["mesh_preset"] == "fine"
    assert solver.mesh_data is initial


def test_goal_compares_each_component_and_separates_shell_updates():
    from fem.adaptivity.goals import GoalConvergence
    from fem.common.errors import SolverError

    check = GoalConvergence(lambda r: r, .01, .001)
    history = []
    for values, passed in [([1000., 0.], False), ([1001., .01j], False), ([1000., .0105j], True)]:
        record = {"status": "refine"}
        assert check(values, history, record) == passed
        history.append(record)
    history[-1]["status"] = "pml_refine"
    shell = {}
    assert check(None, history, shell)
    np.testing.assert_array_equal(shell["goal_values"], history[-1]["goal_values"])
    with pytest.raises(SolverError, match="shape"):
        check(1., history[:1], {})


def test_electrode_charge_goal_needs_two_meshes_and_survives_archive(tmp_path):
    from fem import ElectrostaticSolver, load
    solver = ElectrostaticSolver(dim=1, x_range=1., outer_potential=None)
    solver.set_potential(geometry="left", potential=0., name="ground")
    solver.set_potential(geometry="right", potential=1., name="drive")
    solver.mesh(max_element_size=.1)
    solver.configure_goal_convergence(lambda r: r.conductor_charge("drive"))
    first = solver.solve(backend="cpu", max_refinements=0)
    assert not first.adaptive_converged
    result = solver.solve(backend="cpu", max_refinements=1)
    assert result.adaptive_converged
    result.save(tmp_path / "electrode.h5")
    initial, refined = load(tmp_path / "electrode.h5").solve_info["adaptive_history"]
    assert not initial["goal_converged"] and refined["goal_converged"]
    assert refined["elements"] > initial["elements"]
    assert refined["goal_values"] == pytest.approx(result.conductor_charge("drive"))


def test_modal_weights_select_local_error_and_keep_requested_spectrum():
    from fem.waveguide.adaptive import estimate_1d

    solver, opts = modal_case("scalar")
    solver.mesh(max_element_size=.15, element_order=1)
    modes = solver.solve(**opts, max_refinements=0, backend="cpu")
    by_mode = []
    for i in range(3):
        solver.configure_mode_refinement(np.eye(3)[i])
        by_mode.append(estimate_1d(solver, modes))
    solver.configure_mode_refinement([2, 1, 0])
    combined, maximum, *_ = estimate_1d(solver, modes)
    np.testing.assert_allclose(combined, by_mode[0][0] + .5 * by_mode[1][0])
    assert maximum == max(by_mode[0][1], by_mode[1][1])
    again = solver.solve(**opts, max_refinements=1, adaptive_tolerance=1e-12, backend="cpu")
    assert len(again) == 3
    assert again.solve_info["adaptive_history"][0]["mode_refinement_weights"] == (1., .5, 0.)
    for weights in ([0, 0], [-1, 2], [np.nan]):
        with pytest.raises(WaveConfigurationError, match="weights"):
            solver.configure_mode_refinement(weights)


def test_driven_refinement_marks_only_physical_cells_in_selected_region(monkeypatch):
    from fem import ScatteringSolver2D
    from fem.mesh import radiation as meshing

    solver = ScatteringSolver2D(frequency=c, x_range=(-1., 1.), y_range=(-1., 1.))
    mesh = solver.mesh("Coarse")
    region = shapes.Rectangle(bounds=((-1., 0.), (-1., 1.)))
    solver.configure_adaptivity(refinement_region=region, marking_strategy="fraction_of_elements",
                                marking_fraction=1.)
    centers = mesh.coordinates[mesh.elements].mean(axis=1)
    expected = np.flatnonzero(region.contains(*centers.T))
    actual = []
    def capture(points, cells, marked, *args, **kwargs):
        actual.extend(marked)
        return object()
    monkeypatch.setattr(meshing, "nodal_size_targets", capture)
    monkeypatch.setattr(solver, "mesh", lambda **kwargs: None)
    solver._refine_driven(np.ones(len(centers)))
    assert 0 < len(expected) < len(centers)
    np.testing.assert_array_equal(actual, expected)
