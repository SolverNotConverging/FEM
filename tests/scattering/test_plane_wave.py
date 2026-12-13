"""Physical normalization, field phasing, persistence and visualization regressions."""
import numpy as np
import pytest
from scipy.special import hankel2, h2vp, jv, jvp

import fem
from fem.common.constants import ETA_0


@pytest.mark.parametrize("solver_type", [fem.ScatteringSolver2D, fem.ScatteringSolver3D, fem.AntennaSolver3D])
def test_vacuum_monitor_placement_and_reconfiguration(solver_type):
    dim = 2 if solver_type is fem.ScatteringSolver2D else 3
    shape = fem.shapes.Rectangle if dim == 2 else fem.shapes.Box
    extent = (-1/3, 2 + 1/3)
    settings = dict(frequency=fem.C_0, x_range=extent, y_range=extent, pml_layers=3)
    if dim == 3:
        settings["z_range"] = extent
    solver = solver_type(**settings)
    target = shape(bounds=[(.4, 1.)] * dim)
    solver.add_geometry(shape=target, material=fem.Material(epsilon=2.))
    # The implicit absorber uses the same automatic thickness as add_pml().
    solver.add_nf2ff("auto")
    mesh = solver.mesh()
    assert mesh.info["size"] == pytest.approx(solver.wavelength / (8 if dim == 2 else 5))
    np.testing.assert_allclose(np.reshape(mesh.info["nf2ff_bounds"], (-1, 2)), [[.2, 1.7]] * dim)
    with pytest.raises(fem.GeometryError, match="vacuum"):
        solver.add_nf2ff(distance=.4)
    with pytest.raises(fem.GeometryError, match="PML"):
        solver.add_pml(thickness=.8)
    solver.add_nf2ff(distance=.1)
    assert solver.mesh_data is None
    with pytest.raises(fem.GeometryError, match="vacuum"):
        solver.add_geometry(shape=shape(bounds=[(.05, .11)] * dim), material=fem.materials.PEC)
    solver.add_pml(thickness=.24)
    mesh = solver.mesh(max_element_size=.35)
    assert mesh.info["size"] == pytest.approx(.35)
    np.testing.assert_allclose(np.reshape(mesh.info["nf2ff_bounds"], (-1, 2)),
                               [[extent[0] + .34, extent[1] - .34]] * dim)
    np.testing.assert_allclose(solver._mesh.p.min(axis=1), extent[0])
    assert mesh.info["pml_layers"] == 3


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("round_region", [True, False])
def test_local_refinement_concentrates_cells_and_preserves_material_tags(dim, round_region):
    center = np.array([1.4, -0.5, 2.0][:dim])
    options = dict(frequency=fem.C_0, x_range=(.9-1/3, 1.9+1/3), y_range=(-1.-1/3, 1/3))
    if dim == 2:
        solver = fem.ScatteringSolver2D(**options)
    else:
        solver = fem.ScatteringSolver3D(**options, z_range=(1.5-1/3, 2.5+1/3))
    if round_region:
        region = (fem.shapes.Circle if dim == 2 else fem.shapes.Sphere)(center=center, radius=.22)
    else:
        region = (fem.shapes.Rectangle if dim == 2 else fem.shapes.Box)(
            bounds=[(x-.22, x+.22) for x in center])
    solver.mesh(max_element_size=.16)
    solver.add_mesh_refinement(shape=region, max_element_size=.05)
    assert solver.mesh_data is None
    mesh = solver.mesh(max_element_size=.16)
    vertices = mesh.coordinates[mesh.elements]
    distances = np.linalg.norm(vertices.mean(axis=1) - center, axis=1)
    sizes = np.linalg.norm(vertices[:, 1] - vertices[:, 0], axis=1)
    assert np.median(sizes[distances < .17]) < .65 * np.median(sizes[distances > .45])
    assert np.all(mesh.metadata["element_tags"] == 0)


def cylinder(polarization, material=None):
    solver = fem.ScatteringSolver2D(frequency=fem.C_0, x_range=(-1.2, 1.2), y_range=(-1.2, 1.2),
                                    polarization=polarization)
    if material is not None:
        solver.add_geometry(shape=fem.shapes.Circle(center=(0, 0), radius=.18), material=material)
    solver.mesh(max_element_size=.035 if material is not None else .2)
    # Keep the analytical RCS regression at its benchmark discretization budget.
    return solver.solve(backend="cpu", max_refinements=2, adaptive_tolerance=.05)


@pytest.mark.parametrize("polarization", ["TM", "TE"])
@pytest.mark.parametrize("target", ["dielectric", "PEC", "impedance"])
def test_cylinder_rcs_against_partial_wave_series(polarization, target):
    k = 2*np.pi
    x = k * .18
    n = np.arange(-14, 15)
    z = .55 + .2j
    if target == "dielectric":
        material = fem.Material(epsilon=2.25)
        q = 1.5 if polarization == "TM" else 1/1.5
        alpha = q * jvp(n, 1.5*x) / jv(n, 1.5*x)
        coef = -(jvp(n, x) - alpha*jv(n, x)) / (h2vp(n, x) - alpha*hankel2(n, x))
    elif target == "PEC":
        material = fem.materials.PEC
        coef = -jv(n,x)/hankel2(n,x) if polarization == "TM" else -jvp(n,x)/h2vp(n,x)
    else:
        material = fem.SurfaceImpedance(impedance=z * ETA_0)
        alpha = 1j * (z if polarization == "TE" else 1/z)
        coef = -(jvp(n, x) - alpha*jv(n, x)) / (h2vp(n, x) - alpha*hankel2(n, x))
    r = cylinder(polarization, material)
    theta = np.linspace(0, np.pi, 19)
    exact = 4/k * abs(np.exp(1j*theta[:,None]*n) @ coef)**2
    numerical = r.radar_cross_section(np.column_stack((np.cos(theta), np.sin(theta))))
    assert np.linalg.norm(numerical-exact) / np.linalg.norm(exact) < .12


@pytest.mark.parametrize("dim", [2, 3])
def test_vacuum_plane_wave(dim):
    direction = np.ones(dim)/np.sqrt(dim)
    outer = (-1/3, 1 + 1/3)
    options = dict(frequency=fem.C_0, x_range=outer, y_range=outer, direction=direction)
    if dim == 2:
        solver = fem.ScatteringSolver2D(**options)
    else:
        solver = fem.ScatteringSolver3D(**options, z_range=outer, electric_vector=(1,-1,0))
    solver.mesh(max_element_size=.4)
    assert solver.mesh_data.info["pml_layers"] == 5
    assert solver.mesh_data.info["element_order"] == 2
    assert solver.mesh_data.info["pml_thickness"] == pytest.approx(1/3)
    np.testing.assert_allclose(solver._mesh.p.min(axis=1), -1/3)
    np.testing.assert_allclose(solver._mesh.p.max(axis=1), 1 + 1/3)
    r = solver.solve(backend="cpu")
    assert r.solve_info["adaptive_history"][0]["status"] == "tolerance"
    assert len(r.solve_info["adaptive_history"]) == 1
    points = r.mesh_data.coordinates
    if dim == 3:
        points = points[r.mesh_data.elements].mean(axis=1)
    wave = np.exp(-2j*np.pi*(points @ direction))
    expected = wave if dim == 2 else wave[:,None] * solver.electric_vector
    np.testing.assert_allclose(r.total, expected)
    if dim == 3:
        expected_h = np.cross(direction, expected) / ETA_0
        np.testing.assert_allclose(r.incident_h, expected_h)
        np.testing.assert_allclose(r.total_h, expected_h)
        np.testing.assert_array_equal(r.scattered_h, 0)
    np.testing.assert_array_equal(r.scattered, 0)
    np.testing.assert_array_equal(r.radar_cross_section(-direction), 0)


def test_adaptive_dielectric_mesh_budget_and_orders():
    solver = fem.ScatteringSolver2D(frequency=fem.C_0, x_range=(-1, 1), y_range=(-1, 1))
    solver.add_geometry(shape=fem.shapes.Circle(center=(0, 0), radius=.18),
                        material=fem.Material(epsilon=2.25))
    solver.mesh(max_element_size=.15, element_order=1, quadrature_order=6)
    result = solver.solve(backend="cpu", max_refinements=2, adaptive_tolerance=1e-8)
    history = result.solve_info["adaptive_history"]
    assert [step["status"] for step in history] == ["refine", "refine", "refinement_limit"]
    assert all(row["refinement_backend"] == "mmg2d" for row in history[:-1])
    assert history[-1]["elements"] > history[0]["elements"]
    assert history[-1]["residual"] < history[0]["residual"]
    assert result.mesh_data.info["quadrature_order"] == 6
    assert result.mesh_data.info["element_order"] == 1


def test_magnetic_field_matches_conductor_current_inside_magnetic_material():
    outer = (-.62, .62)
    solver = fem.ScatteringSolver3D(frequency=fem.C_0, x_range=outer, y_range=outer,
                                    z_range=outer, pml_layers=2)
    mu = 1.7 - .06j
    solver.add_geometry(shape=fem.shapes.Box(bounds=((-0.15, 0.15),)*3),
                        material=fem.Material(mu=mu))
    solver.add_geometry(shape=fem.shapes.Box(bounds=((-0.06, 0.06),)*3), material=fem.materials.PEC)
    solver.mesh(max_element_size=.18, element_order=1)
    result = solver.solve(backend="cpu", max_refinements=0)
    mesh = solver._mesh
    facets = solver._faces[2]
    owners = mesh.f2t[0, facets]
    corners = mesh.p[:, mesh.facets[:, facets]].transpose(2, 1, 0)
    centers = mesh.p[:, mesh.t[:, owners]].mean(axis=1).T
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normal *= np.sign(np.sum(normal * (centers - corners[:, 0]), axis=1))[:, None]
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    # At order one curl(E_scat) is constant in each tetrahedron. Only the
    # analytical incident contribution changes from the centroid to a corner.
    phase_shift = np.exp(-2j*np.pi*((corners - centers[:, None]) @ result.direction))
    delta_h = (phase_shift - 1)[:, :, None] * result.incident_h[owners, None] / mu
    wall_h = result.total_h[owners, None] + delta_h
    np.testing.assert_allclose(np.cross(normal[:, None], wall_h), result.surface_current_vertices,
                               rtol=1e-10, atol=1e-13)


def test_scalar_plot_and_roundtrip(tmp_path):
    import matplotlib.pyplot as plt
    r = cylinder("TE", fem.materials.copper)
    path = r.save(tmp_path / "cylinder.h5")
    loaded = fem.load(path)
    np.testing.assert_array_equal(loaded.total, r.total)
    np.testing.assert_array_equal(loaded.total_transverse, r.total_transverse)
    np.testing.assert_array_equal(loaded.radar_cross_section([1,0]), r.radar_cross_section([1,0]))
    figure = loaded.plot(quantity="imag")
    assert len(figure.axes) == 7
    plt.close(figure)


@pytest.mark.parametrize("polarization", ["TE", "TM"])
def test_plane_wave_transverse_field(polarization):
    direction = np.array([.6, .8])
    solver = fem.ScatteringSolver2D(frequency=fem.C_0, polarization=polarization,
                                    x_range=(-1, 1), y_range=(-1, 1), direction=direction)
    case = solver.solve(backend="cpu", max_refinements=0)
    centers = case.mesh_data.coordinates[case.mesh_data.elements].mean(axis=1)
    vector = np.array([-direction[1], direction[0]])
    vector *= ETA_0 if polarization == "TE" else -1 / ETA_0
    expected = np.exp(-2j * np.pi * (centers @ direction))[:, None] * vector
    np.testing.assert_allclose(case.incident_transverse, expected)
    np.testing.assert_allclose(case.total_transverse, expected)
    np.testing.assert_array_equal(case.scattered_transverse, 0)


@pytest.mark.parametrize("polarization", ["TE", "TM"])
def test_transverse_total_uses_local_material(polarization):
    solver = fem.ScatteringSolver2D(frequency=fem.C_0, polarization=polarization,
                                    x_range=(-1, 1), y_range=(-1, 1))
    material = fem.Material(epsilon=2.25, mu=1.4)
    solver.add_geometry(shape=fem.shapes.Rectangle(bounds=((-0.2, 0.2), (-0.1, 0.1))),
                        material=material)
    solver.mesh(max_element_size=.13, element_order=1)
    case = solver.solve(backend="cpu", max_refinements=0)
    mesh = case.mesh_data
    inside = mesh.metadata["element_tags"] == 1
    triangles = mesh.elements[inside]
    delta = mesh.coordinates[triangles[:, 1:]] - mesh.coordinates[triangles[:, :1]]
    differences = case.scattered[triangles[:, 1:]] - case.scattered[triangles[:, :1]]
    gradient = np.linalg.solve(delta, differences[..., None])[..., 0]
    rotation = np.column_stack((gradient[:, 1], -gradient[:, 0]))
    factor, relative = (-1j * ETA_0, 2.25) if polarization == "TE" else (1j / ETA_0, 1.4)
    expected = (case.incident_transverse[inside] + factor / (2*np.pi) * rotation) / relative
    np.testing.assert_allclose(case.total_transverse[inside], expected)


@pytest.mark.slow
def test_dielectric_sphere_rayleigh_rcs_and_vtk(tmp_path):
    import pyvista as pv
    k, radius, eps = 2*np.pi, .035, 2.
    extent = (-.28-1/3, .28+1/3)
    solver = fem.ScatteringSolver3D(frequency=fem.C_0, x_range=extent, y_range=extent,
                                    z_range=extent)
    solver.add_geometry(shape=fem.shapes.Sphere(center=(0,0,0), radius=radius),
                        material=fem.Material(epsilon=eps))
    solver.mesh(max_element_size=.12, element_order=1)
    r = solver.solve(backend="cpu", max_refinements=2, adaptive_tolerance=.05)
    expected = 4*np.pi*k**4*radius**6*((eps-1)/(eps+2))**2
    back, null = r.radar_cross_section([[-1,0,0], [0,1,0]])
    assert back == pytest.approx(expected, rel=.12)
    assert null < back * .002
    path = fem.load(r.save(tmp_path/"sphere.h5")).export_vtk(tmp_path/"sphere.vtm")
    dataset = pv.read(path)
    assert dataset.keys() == ["fields", "rcs"]
    for name in ("incident", "total", "scattered"):
        vector = dataset["fields"].cell_data[name+"_real"] + 1j*dataset["fields"].cell_data[name+"_imag"]
        np.testing.assert_allclose(vector, getattr(r, name))
    sphere = dataset["rcs"]
    np.testing.assert_allclose(sphere["RCS_m2"], r.radar_cross_section(sphere["direction"]))
    np.testing.assert_allclose(sphere.points, sphere["direction"] * sphere["RCS_m2"][:, None])


def _check_rcs_controls(viewer, dim):
    assert viewer._structure.isVisible() and viewer._structure.isChecked()
    assert viewer._incident.isVisible() and viewer._incident.isChecked()
    assert "(+X)" in viewer._incident.text()
    assert not viewer._material.isVisible() and not viewer._play.isVisible()
    samples = viewer._angular_data
    original = samples.copy()
    if dim == 3:
        viewer._plotter.camera.azimuth += 17
        viewer._plotter.camera.zoom(1.1)
        pose = viewer._plotter.camera_position
        angle = viewer._plotter.camera.view_angle
    else:
        limits = viewer._canvas.figure.axes[0].get_ylim()

    for structure, incident in ((True, True), (False, True), (False, False), (True, False), (True, True)):
        viewer._structure.setChecked(structure)
        viewer._incident.setChecked(incident)
        assert viewer._angular_data is samples
        assert viewer._material.isChecked() and viewer._mesh.isChecked()
        assert ("Structure scaled" in viewer._info.text()) == structure
        if dim == 3:
            actors = viewer._plotter.actors
            assert ("boundary_sibc" in actors) == structure
            assert ("pattern_grid" in actors) == structure
            assert ("rcs_incident" in actors) == incident
            assert (actors["pattern"].prop.opacity < 1) == structure
            data = actors["pattern"].mapper.dataset
            assert data.active_scalars_name == "RCS_m2"
            np.testing.assert_array_equal(data["RCS_m2"], original)
            np.testing.assert_allclose(data.points, data["direction"] * original[:, None])
            np.testing.assert_allclose(list(viewer._plotter.camera_position), list(pose))
            assert viewer._plotter.camera.view_angle == pytest.approx(angle)
        else:
            ax = viewer._canvas.figure.axes[0]
            gids = {artist.get_gid() for artist in ax.get_children()}
            assert ("rcs_structure" in gids) == structure
            assert ("rcs_incident" in gids) == incident
            np.testing.assert_array_equal(ax.lines[0].get_ydata(), original)
            np.testing.assert_allclose(ax.get_ylim(), limits)


@pytest.mark.parametrize(("dim", "polarization"), [(2, "TE"), (2, "TM"), (3, None)])
def test_shared_viewer_switches_fields_and_rcs(dim, polarization, tmp_path, drag_to_rotate):
    outer = (-1/3, 1 + 1/3)
    options = dict(frequency=fem.C_0, x_range=outer, y_range=outer)
    if dim == 3:
        solver = fem.ScatteringSolver3D(**options, z_range=outer, pml_layers=2)
        target = fem.shapes.Box(bounds=((.35, .65),)*3)
    else:
        solver = fem.ScatteringSolver2D(**options, polarization=polarization)
        target = fem.shapes.Rectangle(bounds=((.35, .65),)*2)
    solver.add_geometry(shape=target, material=fem.materials.copper)
    solver.mesh(max_element_size=.23, element_order=1)
    result = solver.solve(backend="cpu", max_refinements=0)
    viewer = fem.show(result.save(tmp_path/"case.h5"), block=False)
    try:
        symbols = ("E", "H")
        assert viewer._component.currentText() == f"Total {symbols[0]}"
        assert viewer._material.isChecked() and viewer._mesh.isChecked()
        if dim == 2:
            np.testing.assert_allclose(viewer._plotter.camera.direction, (0., 0., -1.))
            np.testing.assert_allclose(viewer._plotter.camera.up, (0., 1., 0.))
            rotated = drag_to_rotate(viewer)
            conductor = viewer._plotter.actors["boundary_sibc"]
            viewer._component.setCurrentText("Scattered H")
            np.testing.assert_allclose(viewer._plotter.camera.direction, rotated)
            assert viewer._plotter.actors["boundary_sibc"] is conductor
            viewer._material.setChecked(False)
            assert "boundary_sibc" not in viewer._plotter.actors
            viewer._material.setChecked(True)
        rotated = drag_to_rotate(viewer)
        camera = viewer._plotter.renderer.camera
        camera.Dolly(1.4)
        camera.Zoom(1.3)
        pose = (camera.position, camera.focal_point, camera.up)
        lens = (camera.view_angle, camera.parallel_scale, *camera.clipping_range)
        viewer._component.setCurrentText("Incident H")
        viewer._play.click()
        viewer._advance_phase()
        viewer._play.click()
        np.testing.assert_allclose(camera.direction, rotated)
        np.testing.assert_allclose((camera.position, camera.focal_point, camera.up), pose)
        np.testing.assert_allclose((camera.view_angle, camera.parallel_scale, *camera.clipping_range), lens)
        fields = [f"{name} {symbol}" for name in ("Incident", "Total", "Scattered")
                  for symbol in symbols] + ["RCS"]
        if dim == 3:
            import pyvista as pv
            fields.append("Surface current")
            datasets = pv.read(fem.load(tmp_path/"case.h5").export_vtk(tmp_path/"case.vtm"))
            assert np.linalg.norm(result.scattered_h) > 0
            for name in ("incident_h", "scattered_h", "total_h"):
                cells = datasets["fields"].cell_data
                np.testing.assert_allclose(cells[name+"_real"] + 1j*cells[name+"_imag"], getattr(result, name))
                np.testing.assert_allclose(cells[name+"_magnitude"], np.linalg.norm(getattr(result, name), axis=1))
            skin = datasets["surface_current"]
            np.testing.assert_allclose(skin["Js_real"] + 1j * skin["Js_imag"],
                                       result.surface_current_vertices.reshape(-1, 3))
        assert fields == [viewer._component.itemText(i) for i in range(viewer._component.count())]
        for component in fields:
            viewer._component.setCurrentText(component)
            if component == "RCS":
                from PySide6.QtTest import QTest
                for _ in range(1000):
                    if not viewer._pattern_poll.isActive():
                        break
                    QTest.qWait(10)
                assert not viewer._pattern_poll.isActive()
            assert viewer._status.currentMessage() == ""
            if component == "RCS":
                assert not viewer._quantity.isEnabled() and not viewer._mesh.isEnabled()
                _check_rcs_controls(viewer, dim)
            else:
                assert not viewer._incident.isVisible() and not viewer._structure.isVisible()
                viewer._quantity.setCurrentText("imag")
                assert viewer._quantity.isEnabled() and viewer._mesh.isEnabled()
            if dim == 3:
                datasets = [actor.mapper.dataset for actor in viewer._plotter.actors.values()
                            if hasattr(getattr(actor, "mapper", None), "dataset")]
                if component == "RCS":
                    assert any("RCS_m2" in data.point_data for data in datasets)
                else:
                    assert "boundary_sibc" in viewer._plotter.actors
                    label = "|Js| (A/m)" if component == "Surface current" else "|E| (V/m)"
                    if component.endswith(" H"):
                        label = "|H| (A/m)"
                    assert any(label in data.point_data for data in datasets), (
                        component, label, [data.array_names for data in datasets]
                    )
            elif component == "RCS":
                assert viewer._canvas.figure.axes[0].name == "polar"
            else:
                assert viewer._canvas is None and viewer._plotter is not None
                label = "|H| (A/m)" if component.endswith(" H") else "|E| (V/m)"
                assert label in viewer._plotter.scalar_bars
                assert "boundary_sibc" in viewer._plotter.actors

        if dim == 2:
            longitudinal = "H" if polarization == "TE" else "E"
            viewer._component.setCurrentText(f"Total {longitudinal}")
            viewer._quantity.setCurrentText("real")
            viewer._play.click()
            assert viewer._timer.isActive()
            viewer._phase.setValue(90)
            import pyvista as pv
            source = viewer._plotter.actors["scattering_vectors"].mapper.GetInputConnection(0, 0).GetProducer()
            while not source.IsA("vtkGlyph3D"):
                source = source.GetInputConnection(0, 0).GetProducer()
            vectors = pv.wrap(source.GetInput())["vectors"]
            stride = max(1, int(np.ceil(len(result.total)/600)))
            np.testing.assert_allclose(vectors[:, 2], -result.total[::stride].imag, atol=1e-12)
            np.testing.assert_array_equal(vectors[:, :2], 0.)
            vector_views = ["Scattered E", "Scattered H"]
        else:
            vector_views = ["Incident E", "Total H", "Surface current"]
        for component in vector_views:
            import pyvista as pv

            viewer._component.setCurrentText(component)
            viewer._quantity.setCurrentText("real")
            viewer._phase.setValue(10)
            actor = viewer._plotter.actors["scattering_vectors"]
            first = pv.wrap(actor.mapper.GetInput()).points.copy()
            viewer._phase.setValue(190)
            assert viewer._plotter.actors["scattering_vectors"] is actor
            assert not np.allclose(pv.wrap(actor.mapper.GetInput()).points, first)
            assert not viewer._status.currentMessage()
        viewer._play.setChecked(True)
        viewer._component.setCurrentText("RCS")
        assert not viewer._timer.isActive() and not viewer._phase.isEnabled()
    finally:
        viewer._clear_body()
        viewer._window.close()


def test_shell_convergence_against_cylinder_rcs(tmp_path):
    solver = fem.ScatteringSolver2D(frequency=fem.C_0, x_range=(-1, 1), y_range=(-1, 1), pml_layers=1)
    solver.add_geometry(shape=fem.shapes.Circle(center=(0, 0), radius=.18), material=fem.Material(epsilon=2.25))
    solver.mesh(max_element_size=.08)
    angles = np.linspace(0., np.pi, 19)
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    def observable(result):
        return result.radar_cross_section(directions)
    result = solver.solve(backend="cpu", adaptive_tolerance=.015, pml_tolerance=.005,
                          pml_observable=observable, max_refinements=7)
    history = result.solve_info["adaptive_history"]
    first = next(i for i, row in enumerate(history) if row["physical_converged"])
    comparisons = history[first:]
    assert len(comparisons) >= 3
    assert len({r["elements"] for r in comparisons}) == 1
    assert [r["pml_layers"] for r in comparisons] == [2**i for i in range(len(comparisons))]
    assert comparisons[0]["status"] == "pml_refine"
    assert comparisons[-1]["pml_status"] == "tolerance"
    assert all(r["pml_interface_residual"] > 0 and r["pml_residual"] > 0 for r in comparisons)
    k, n = 2*np.pi, np.arange(-14, 15)
    x = k * .18
    alpha = 1.5 * jvp(n, 1.5*x) / jv(n, 1.5*x)
    coefficients = -(jvp(n, x) - alpha*jv(n, x)) / (h2vp(n, x) - alpha*hankel2(n, x))
    exact = 4/k * abs(np.exp(1j*angles[:, None]*n) @ coefficients)**2
    errors = [np.linalg.norm(r["observable_values"] - exact) / np.linalg.norm(exact) for r in comparisons]
    assert errors[-1] < .01 and errors[-1] < errors[0] / 3
    loaded = fem.load(result.save(tmp_path / "pml.h5"))
    np.testing.assert_allclose(loaded.solve_info["adaptive_history"][-1]["observable_values"], observable(result))


def test_shell_budget_returns_the_usable_physical_solution():
    solver = fem.ScatteringSolver2D(frequency=fem.C_0, x_range=(-1, 1), y_range=(-1, 1), pml_layers=1)
    solver.add_geometry(shape=fem.shapes.Circle(center=(0, 0), radius=.18), material=fem.Material(epsilon=2.25))
    solver.mesh(max_element_size=.16)
    original = solver._mesh
    for options, reason in ((dict(max_pml_refinements=0), "pml_limit"),
                            (dict(max_elements=original.nelements), "element_limit")):
        result = solver.solve(backend="cpu", adaptive_tolerance=1., max_refinements=2, **options)
        record = result.solve_info["adaptive_history"][-1]
        assert record["status"] == reason and record["physical_converged"]
        assert not result.solve_info["adaptive_converged"]
        assert solver._mesh is original and solver._pml_layers == 1
        assert result is solver.result
