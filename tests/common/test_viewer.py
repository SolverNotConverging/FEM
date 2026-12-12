"""The shared viewer shows mesh, material and E/H views for every family."""
import numpy as np
import pytest

import fem
from fem.common.viewer import ResultViewer, cell_materials


@pytest.mark.parametrize("material", [False, True])
def test_3d_material_toggle_includes_boundary_surfaces(material):
    from types import SimpleNamespace
    from fem.common.contracts import MeshSnapshot
    from fem.common.viewer import populate_3d

    import pyvista as pv
    points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    mesh = MeshSnapshot(points, np.array([[0, 1, 2, 3]]), ("x", "y", "z"), {}, {
        "element_tags": np.array([1]), "physical_names": {1: "background"},
        "boundary_facets": {
            "pec": np.array([[0, 1, 2]]), "outer_pec": np.array([[0, 1, 3]]),
            "sibc": np.array([[0, 2, 3]]), "periodic_master": np.array([[1, 2, 3]]),
        },
    })
    fields = SimpleNamespace(coordinates=points, quantity=lambda *_: np.ones(4))
    plotter = pv.Plotter(off_screen=True)
    try:
        assert populate_3d(plotter, SimpleNamespace(fields=fields), mesh, "Ex", "real",
                           material=material) == ""
        assert ("boundary_pec" in plotter.actors) == material
        assert ("boundary_sibc" in plotter.actors) == material
        if material:
            assert plotter.actors["boundary_pec"].mapper.dataset.n_cells == 2
            assert plotter.actors["boundary_sibc"].mapper.dataset.n_cells == 1
            labels = [plotter.legend.GetEntryString(i)
                      for i in range(plotter.legend.GetNumberOfEntries())]
            assert labels == ["background", "PEC", "SIBC"]
    finally:
        plotter.close()


def test_3d_mesh_snapshot_records_boundary_triangles():
    from types import SimpleNamespace
    from skfem import MeshTet
    from fem.common.contracts import mesh_snapshot

    native = MeshTet()
    indices = native.boundary_facets()
    snapshot = mesh_snapshot(SimpleNamespace(mesh=native, boundary_facets={"pec": indices}))
    np.testing.assert_array_equal(snapshot.metadata["boundary_facets"]["pec"],
                                  native.facets[:, indices].T)


@pytest.fixture(scope="module")
def slab_modes():
    solver = fem.ModeSolver1D(frequency=200e12, x_range=(-1e-6, 1e-6),
                              background_material=fem.Material(name="cladding", epsilon=2.0))
    solver.add_layer(x_range=(-2.5e-7, 2.5e-7), name="core", material=fem.Material(name="core", epsilon=12.0))
    solver.mesh(max_element_size=1e-7)
    return solver.solve(num_modes=1, max_refinements=0, backend="cpu")


@pytest.fixture(scope="module")
def capacitor():
    solver = fem.ElectrostaticSolver(dim=1, x_range=(0.0, 1.0), outer_potential=None)
    solver.add_layer(x_range=(0.5, 1.0), name="dielectric", material=fem.Material(name="dielectric", epsilon=4.0))
    solver.set_potential(geometry="left", potential=0.0)
    solver.set_potential(geometry="right", potential=1.0)
    solver.mesh(max_element_size=0.1)
    return solver.solve(max_refinements=0)


def _views(viewer):
    """Visit every component with each mesh/material combination; return status messages."""
    messages = []
    for index in range(viewer._component.count()):
        viewer._component.setCurrentIndex(index)
        for mesh, material in ((False, False), (True, False), (False, True), (True, True)):
            viewer._mesh.setChecked(mesh)
            viewer._material.setChecked(material)
            messages.append(viewer._status.currentMessage())
    return messages


def test_cell_materials_follow_region_names_and_permittivity(slab_modes):
    index, labels = cell_materials(slab_modes.mesh_data)
    assert len(index) == len(slab_modes.mesh_data.elements)
    assert any(label.startswith("core (εr=12") for label in labels)
    assert any(label.startswith("background (εr=2") for label in labels)


def test_mode_viewer_shows_e_and_h_with_mesh_and_material(slab_modes):
    viewer = ResultViewer(slab_modes)
    assert viewer._component.currentText() == "E" and viewer._mesh.isChecked() and viewer._material.isChecked()
    components = [viewer._component.itemText(i) for i in range(viewer._component.count())]
    assert components == ["E", "H", "Ex", "Ey", "Ez", "Hx", "Hy", "Hz"]
    for name in ("E", "H"):
        viewer._component.setCurrentText(name)
        assert viewer._plotter is not None and viewer._plotter.camera.parallel_projection
        np.testing.assert_allclose(viewer._plotter.camera.direction, (0., 0., -1.))
        np.testing.assert_allclose(viewer._plotter.camera.up, (0., 1., 0.))
        actors = viewer._plotter.actors
        bands = actors["line_material"].mapper.dataset
        grid = actors["line_mesh"].mapper.dataset
        x = slab_modes.mesh_data.coordinates[:, 0]
        np.testing.assert_allclose(bands.points[bands.regular_faces[:, :2], 0], x[slab_modes.mesh_data.elements])
        np.testing.assert_allclose(grid.points[grid.lines.reshape(-1, 3)[:, 1:], 0], np.column_stack((x, x)))
        assert bands.bounds.y_min < 0 < bands.bounds.y_max and bands.bounds.z_max < 0
        viewer._phase.setValue(90)
        assert "line_material" in viewer._plotter.actors and not viewer._status.currentMessage()
        viewer._mesh.setChecked(False)
        assert "line_mesh" not in viewer._plotter.actors and "line_material" in viewer._plotter.actors
        viewer._material.setChecked(False)
        assert "line_material" not in viewer._plotter.actors and "line_baseline" in viewer._plotter.actors
        viewer._material.setChecked(True)
        viewer._mesh.setChecked(True)
    assert not any(_views(viewer))


def test_electrostatic_viewer_selects_vectors_and_potential_with_overlays(capacitor):
    from matplotlib.quiver import Quiver

    viewer = capacitor.show(block=False)
    assert viewer._mesh.isChecked() and viewer._material.isChecked()
    components = [viewer._component.itemText(i) for i in range(viewer._component.count())]
    assert components == ["E", "D", "potential"] and not hasattr(viewer, "_play")
    viewer._canvas.figure.axes[0].set_xlim((.23, .64))
    for selection in ("D", "potential", "E"):
        viewer._component.setCurrentText(selection)
        np.testing.assert_allclose(viewer._canvas.figure.axes[0].get_xlim(), (.23, .64))
    for component, field in (("E", capacitor.element_electric_field), ("D", capacitor.element_displacement_field)):
        viewer._component.setCurrentText(component)
        assert viewer._status.currentMessage() == ""
        arrows = next(a for a in viewer._canvas.figure.axes[0].collections if isinstance(a, Quiver))
        np.testing.assert_allclose(arrows.U, field[:, 0], atol=0)
    assert not any(_views(viewer))
    ax = viewer._canvas.figure.axes[0]
    x, voltage = ax.lines[0].get_data()
    np.testing.assert_allclose(voltage, np.interp(x, capacitor.coordinates[:, 0], capacitor.potential), atol=1e-12)
    assert ax.get_ylim()[1] >= voltage.max() and ax.get_ylabel() == "V"
    assert "dielectric (εr=4)" in [t.get_text() for t in ax.get_legend().get_texts()]
    assert "(right) = 1 V" in ax.get_legend().get_title().get_text()


def test_arrows_follow_the_selected_phasor_part():
    import pyvista as pv
    from fem.common.viewer import add_arrows

    points = np.random.default_rng(0).random((50, 3))
    field = [np.full(50, 1.0 + 2.0j), np.zeros(50), np.zeros(50)]
    plotter = pv.Plotter(off_screen=True)
    real = add_arrows(plotter, points, field, "real", label="|E|")
    imag = add_arrows(plotter, points, field, "imag", label="|E|")
    real_arrows, imag_arrows = real, imag
    assert real_arrows.n_points and imag_arrows.n_points
    # Arrows lie along x; the imaginary part is twice as long, so both normalize to 8% of the span.
    np.testing.assert_allclose(np.ptp(real_arrows.points[:, 0]), np.ptp(imag_arrows.points[:, 0]), rtol=0.05)
    np.testing.assert_allclose(real_arrows["|E|"].max(), np.sqrt(5.0))
    plotter.close()


def test_saved_results_keep_mesh_and_material_for_the_viewer(slab_modes, capacitor, tmp_path):
    for name, result in (("modes", slab_modes), ("capacitor", capacitor)):
        loaded = fem.load(result.save(tmp_path / f"{name}.h5"))
        regions = cell_materials(loaded.mesh_data)
        assert regions is not None
        assert regions[1] == cell_materials(result.mesh_data)[1]


def _ring_modes():
    from fem.waveguide import SampledFields
    from fem.common import MeshSnapshot

    points = np.array([[-2., -2.], [2., -2.], [2., 2.], [-2., 2.],
                       [-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]])
    cells = np.array([[0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                      [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
    samples = points[cells].mean(axis=1)
    fields = SampledFields(samples, {name: np.full(8, value) for name, value in
        dict(Ex=1+2j, Ey=-2+3j, Ez=1e6, Hx=4+5j, Hy=6-7j, Hz=2e6).items()},
        dimension=2, mesh_points=points, mesh_cells=cells,
        metadata={'sample_element_indices': np.arange(8)})
    result = fem.ModeSet([fem.Mode(neff=1., beta=2., fields=fields)], frequency=1e9)
    object.__setattr__(result, '_mesh_snapshot', MeshSnapshot(points, cells, ('x', 'y'), {},
        {'element_tags': np.ones(8, int), 'physical_names': {1: 'background'}}))
    return result


@pytest.mark.parametrize("component", ["Ex", "Ey", "Ez", "Hx", "Hy", "Hz"])
def test_planar_component_preserves_mesh_holes_and_signed_field(component):
    viewer = ResultViewer(_ring_modes())
    try:
        viewer._component.setCurrentText(component)
        plane = viewer._plane
        np.testing.assert_array_equal(plane.grid.regular_faces, plane.mode.fields.mesh_cells)
        for quantity in ("real", "imag", "magnitude"):
            viewer._quantity.setCurrentText(quantity)
            expected = plane.mode.fields.quantity(component, quantity)
            np.testing.assert_allclose(plane.scalars, expected)
            assert viewer._status.currentMessage() == ""
    finally:
        viewer._clear_body()
        viewer._window.close()


def test_waveguide_phase_scrubs_signed_components_and_plays_vectors(tmp_path):
    import pyvista as pv

    result = fem.load(_ring_modes().save(tmp_path / "phase.h5"))
    view = ResultViewer(result).show(block=False)
    try:
        view._component.setCurrentText("Ex")
        view._phase.setValue(90)
        scalar = view._plotter.actors["modal_plane"]
        np.testing.assert_allclose(scalar.mapper.dataset["Field"], -2.)
        limits = scalar.mapper.scalar_range
        view._phase.setValue(180)
        assert view._plotter.actors["modal_plane"] is scalar and scalar.mapper.scalar_range == limits
        np.testing.assert_allclose(scalar.mapper.dataset["Field"], -1.)
        view._component.setCurrentText("E")
        view._phase.setValue(90)
        view._play.click()
        assert view._timer.isActive()
        view._advance_phase()
        assert view._phase.value() == 100
        view._quantity.setCurrentText("magnitude")
        assert not view._timer.isActive() and not view._play.isEnabled()
        view._quantity.setCurrentText("real")
        view._component.setCurrentText("E")
        actor = view._plotter.actors["modal_vectors"]
        initial = pv.wrap(actor.mapper.GetInput()).points.copy()
        view._phase.setValue(280)
        assert view._plotter.actors["modal_vectors"] is actor
        assert not np.allclose(pv.wrap(actor.mapper.GetInput()).points, initial)
        assert not view._status.currentMessage()
    finally:
        view._clear_body()
        view._window.close()


@pytest.mark.parametrize("explicit_ground", [True, False])
def test_saved_microstrip_shows_vector_and_scalar_fields(tmp_path, explicit_ground):
    solver = fem.ModeSolver2D(frequency=10e9, x_range=(-.006, .006),
                              y_range=(-.0001 if explicit_ground else 0., .005))
    solver.add_rectangle(name="dielectric", material=fem.Material(epsilon=3.55),
                         x_range=solver.x_range, y_range=(0., .0015))
    if explicit_ground:
        solver.add_rectangle(name="reference", material=fem.materials.copper,
                             x_range=solver.x_range, y_range=(-.0001, 0.))
    solver.add_rectangle(name="signal", material=fem.materials.copper,
                         x_range=(-.001, .001), y_range=(.0015, .0016))
    solver.mesh(max_element_size=.002)
    modes = solver.solve(num_modes=1, max_refinements=0, backend="cpu")
    loaded = fem.load(modes.save(tmp_path / "microstrip.h5"))
    view = ResultViewer(loaded)
    try:
        fields = ["E", "H", "Ex", "Ey", "Ez", "Hx", "Hy", "Hz"]
        assert [view._component.itemText(i) for i in range(view._component.count())] == fields
        for name in fields:
            view._component.setCurrentText(name)
            view._phase.setValue(90)
            assert view._plotter is not None and view._canvas is None and not view._status.currentMessage()
            assert ("modal_vectors" if name in ("E", "H") else "modal_plane") in view._plotter.actors
    finally:
        view._clear_body()
        view._window.close()


@pytest.mark.parametrize("dimension", [1, 2])
def test_missing_component_displays_zero_for_the_selected_mode(tmp_path, dimension):
    from fem.waveguide import SampledFields

    axes = (np.arange(4.),) if dimension == 1 else (np.arange(4.), np.arange(3.))
    shape = tuple(len(axis) for axis in reversed(axes))
    modes = [fem.Mode(neff=1., beta=2., index=i, fields=SampledFields(axes, values))
             for i, values in enumerate([{"Ey": np.ones(shape)}, {"Ez": np.full(shape, 3. + 2.j)}])]
    result = fem.ModeSet(modes, frequency=1e9)
    viewer = ResultViewer(fem.load(result.save(tmp_path / "partial.h5")))
    # This synthetic archive records field samples only.
    viewer._mesh.setChecked(False)
    viewer._material.setChecked(False)

    def displayed():
        return viewer._plotter.actors["line_profile"].mapper.dataset["Ez"] if dimension == 1 else viewer._plane.scalars

    try:
        viewer._component.setCurrentText("Ez")
        assert viewer._component.currentText() == "Ez"
        for quantity in ("phase", "magnitude", "imag", "real"):
            viewer._quantity.setCurrentText(quantity)
            assert not viewer._status.currentMessage()
            np.testing.assert_array_equal(displayed(), np.zeros(np.prod(shape)))
        viewer._phase.setValue(90)
        np.testing.assert_allclose(displayed(), 0.)
        viewer._mode.setValue(1)
        np.testing.assert_allclose(displayed(), -2.)
        viewer._mode.setValue(0)
        np.testing.assert_allclose(displayed(), 0.)
    finally:
        viewer._clear_body()
        viewer._window.close()


def test_line_vector_and_scalar_share_screen_coordinates(slab_modes):
    view = ResultViewer(slab_modes).show(block=False)
    try:
        view._app.processEvents()
        plotter = view._plotter
        plotter.camera.zoom(1.6)
        plotter.camera.position = np.array(plotter.camera.position) + [2e-7, 0., 0.]
        plotter.camera.focal_point = np.array(plotter.camera.focal_point) + [2e-7, 0., 0.]

        def screen_corners():
            grid = plotter.actors["line_material"].mapper.dataset
            xmin, xmax, ymin, ymax, z, _ = grid.bounds
            pixels = []
            for x, y in ((xmin, ymin), (xmax, ymax)):
                plotter.renderer.SetWorldPoint(x, y, z, 1.)
                plotter.renderer.WorldToDisplay()
                pixels.append(plotter.renderer.GetDisplayPoint()[:2])
            return pixels

        expected = screen_corners()
        view._play.click()
        view._advance_phase()
        np.testing.assert_allclose(screen_corners(), expected, atol=.1)
        for name in ("Ex", "H", "Hz", "E"):
            view._component.setCurrentText(name)
            view._app.processEvents()
            assert view._plotter is plotter and not view._status.currentMessage()
            np.testing.assert_allclose(screen_corners(), expected, atol=.1)
    finally:
        view._clear_body()
        view._window.close()


def test_line_mode_animation_preserves_field_and_vertical_scale(slab_modes):
    mode = slab_modes[0]
    name = max(mode.fields.components, key=lambda n: np.max(abs(mode.component(n))))
    original = mode.component(name).copy()
    view = ResultViewer(slab_modes)
    try:
        view._component.setCurrentText(name)
        view._phase.setValue(90)
        curve = view._plotter.actors["line_profile"].mapper.dataset
        peak = np.max(abs(original))
        height = .2 * np.ptp(slab_modes.mesh_data.coordinates[:, 0])
        for angle in (90, 180):
            view._phase.setValue(angle)
            expected = (original * np.exp(1j * np.deg2rad(angle))).real
            np.testing.assert_allclose(curve[name], expected, atol=1e-10)
            np.testing.assert_allclose(curve.points[:, 1], expected * height / peak, atol=1e-18)
        np.testing.assert_array_equal(mode.component(name), original)
    finally:
        view._clear_body()
        view._window.close()


@pytest.mark.parametrize("dimension", [2, 3])
def test_periodic_playback_restores_complex_bloch_factor_in_the_viewer(tmp_path, dimension, drag_to_rotate):
    options = dict(frequency=fem.C_0, x_range=1., z_range=(2., 2.5),
                   background_material=fem.Material(epsilon=2.25-.1j))
    if dimension == 2:
        solver = fem.PeriodicModeSolver2D(**options, polarization="TM")
        solver.mesh(max_element_size=.3, element_order=1)
        guess = 1.45
    else:
        solver = fem.PeriodicModeSolver3D(frequency=10e9, x_range=.02, y_range=.01, z_range=(.02, .025),
                                          background_material=fem.Material(epsilon=2.25))
        solver.mesh(max_element_size=.006, wavelength_elements=8)
        guess = 1.3
    result = solver.solve(neff_guess=guess, num_modes=1, direction="forward", max_refinements=0, backend="cpu")
    loaded = fem.load(result.save(tmp_path / "bloch.h5"))
    mode = loaded[0]
    name = max(("Ex", "Ey", "Ez"), key=lambda n: abs(mode.component(n)).max())
    envelope = mode.component(name).copy()
    phasor = envelope*np.exp(-1j*mode.beta*(mode.fields.z-solver.z_span[0]))
    view = ResultViewer(loaded).show(block=False)
    try:
        assert view._mesh.isChecked() and view._material.isChecked()
        if dimension == 2:
            assert view._plotter.camera.parallel_projection
            np.testing.assert_allclose(view._plotter.camera.direction, (0., -1., 0.))
            np.testing.assert_allclose(view._plotter.camera.up, (1., 0., 0.))
        import pyvista as pv
        assert [view._component.itemText(i) for i in range(view._component.count())] == [
            "E", "H", "Ex", "Ey", "Ez", "Hx", "Hy", "Hz"
        ]
        view._component.setCurrentText("E")
        view._app.processEvents()
        plotter = view._plotter
        camera = plotter.renderer.camera
        camera.Zoom(1.6)
        drag_to_rotate(view)
        shift = .02 * camera.distance * np.asarray(camera.up)
        camera.SetPosition(np.asarray(camera.position) + shift)
        camera.SetFocalPoint(np.asarray(camera.focal_point) + shift)

        def camera_state():
            return (*camera.position, *camera.focal_point, *camera.up, *camera.clipping_range,
                    camera.parallel_projection, camera.parallel_scale, camera.view_angle, *plotter.window_size)

        before = camera_state()
        for field in ("H", "E"):
            view._component.setCurrentText(field)
            view._app.processEvents()
            np.testing.assert_allclose(camera_state(), before, rtol=1e-12, atol=1e-12)
        legend = plotter.legend
        view._play.click()
        view._app.processEvents()
        assert view._plotter is plotter and plotter.legend is legend
        np.testing.assert_allclose(camera_state(), before, rtol=1e-12, atol=1e-12)
        glyphs = view._plotter.actors["modal_vectors"].mapper.GetInputConnection(0, 0).GetProducer()
        while not glyphs.IsA("vtkGlyph3D"):
            glyphs = glyphs.GetInputConnection(0, 0).GetProducer()
        cloud = pv.wrap(glyphs.GetInputDataObject(0, 0))
        for angle in (0, 90, 180):
            view._phase.setValue(angle)
            displayed = cloud["vectors"][:, "xyz".index(name[1].lower())]
            np.testing.assert_allclose(displayed, (phasor*np.exp(1j*np.deg2rad(angle))).real)
        assert "Physical Bloch field" in view._info.text()
        view._play.click()
        np.testing.assert_array_equal(mode.component(name), envelope)
    finally:
        view._clear_body()
        view._window.close()


@pytest.mark.parametrize("symbol", ["E", "H"])
def test_full_vector_plot_includes_longitudinal_field(tmp_path, symbol):
    result = fem.load(_ring_modes().save(tmp_path / "full.h5"))
    expected = np.linalg.norm([result[0].fields.component(symbol + axis)[0] for axis in "xyz"])
    plotter = result.plot(component=f"{symbol} vector", quantity="magnitude")
    try:
        label = "|E| (V/m)" if symbol == "E" else "|H| (A/m)"
        glyphs = next(actor.mapper.dataset for actor in plotter.actors.values()
                      if hasattr(getattr(actor, "mapper", None), "dataset")
                      and label in actor.mapper.dataset.point_data)
        np.testing.assert_allclose(glyphs[label], expected)
        assert np.ptp(glyphs.points[:, 2]) > .01
    finally:
        plotter.close()


@pytest.mark.parametrize("component, expected", [("Et", (1., -2.)), ("Ht", (-3., 4.))])
def test_periodic_2d_plot_projects_onto_xz_and_viewer_keeps_all_components(component, expected, monkeypatch):
    from matplotlib.quiver import Quiver
    from fem.periodic import PeriodicMode, PeriodicModeSet, PeriodicSampledFields
    from fem.common import MeshSnapshot

    points = np.array([[0., 0.], [1., 0.], [0., 1.]])
    fields = PeriodicSampledFields([[.25, .35]], dict(Ex=[1j], Ey=[200j], Ez=[-2j],
        Hx=[-3j], Hy=[400j], Hz=[4j]), dimension=2,
        mesh_points=points, mesh_cells=[[0, 1, 2]], sample_element_indices=[0])
    mode = PeriodicMode(neff=1., k0=2., period=1., fields=fields, coefficients=[1.])
    result = PeriodicModeSet([mode], frequency=1e9, period=1., dimension=2)
    object.__setattr__(result, '_mesh_snapshot', MeshSnapshot(points, [[0, 1, 2]], ('x', 'z'), {},
        {'element_tags': [1], 'physical_names': {1: 'background'}}))
    from fem.common import _view_scene as viewer_module
    draw = viewer_module.add_arrows
    captured = {}

    def record_arrows(plotter, points, components, quantity, **kwargs):
        captured["points"], captured["vectors"] = points, np.asarray(components).T
        return draw(plotter, points, components, quantity, **kwargs)

    monkeypatch.setattr(viewer_module, "add_arrows", record_arrows)
    viewer = ResultViewer(result)
    viewer._component.setCurrentText(component[0])
    viewer._quantity.setCurrentText('imag')
    assert viewer._status.currentMessage() == ''
    ax = result.plot(component=component, quantity="imag").axes[0]
    assert ax.name == "rectilinear" and ax.get_ylabel() == "z (m)"
    arrows = next(item for item in ax.collections if isinstance(item, Quiver))
    np.testing.assert_allclose(arrows.get_offsets(), [[.25, .35]])
    np.testing.assert_allclose([arrows.U[0], arrows.V[0]], expected)
    np.testing.assert_allclose(arrows.get_array(), np.linalg.norm(expected))
    np.testing.assert_allclose(captured["points"], [[.25, 0., .35]])
    normal = 200 if component == "Et" else 400
    np.testing.assert_allclose(captured["vectors"].imag, [[expected[0], normal, expected[1]]])
    assert viewer._plotter is not None and viewer._canvas is None
    viewer._mesh.setChecked(True)
    viewer._material.setChecked(True)
    viewer._plotter.render()
    assert viewer._status.currentMessage() == ''
    viewer._clear_body()
    viewer._window.close()


@pytest.mark.parametrize('component', ['Et', 'Ht'])
def test_periodic_3d_transverse_arrows_zero_z(monkeypatch, component):
    from types import SimpleNamespace
    from fem.common import _view_scene as module
    from fem.periodic import PeriodicSampledFields

    fields = PeriodicSampledFields([[.2, .2, .2]],
        {name: [value] for name, value in dict(Ex=1+2j, Ey=3-4j, Ez=1e6,
                                              Hx=5+6j, Hy=7-8j, Hz=2e6).items()},
        dimension=3, mesh_points=[[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
        mesh_cells=[[0, 1, 2, 3]], sample_element_indices=[0])
    captured = []
    monkeypatch.setattr(module, 'add_arrows', lambda *args, **kwargs: captured.append((args, kwargs)))
    plotter = SimpleNamespace(add_axes=lambda: None)
    assert module.populate_3d(plotter, SimpleNamespace(fields=fields), None, component, 'real') == ''
    components = captured[0][0][2]
    np.testing.assert_allclose(components[0], fields.component(f'{component[0]}x'))
    np.testing.assert_allclose(components[1], fields.component(f'{component[0]}y'))
    np.testing.assert_array_equal(components[2], 0)
    assert captured[0][1]['label'] == f'|{component}|'


@pytest.mark.parametrize("component", ["Ex", "E"])
def test_mesh_and_material_preserve_view(component, drag_to_rotate):
    viewer = ResultViewer(_ring_modes())
    try:
        viewer._component.setCurrentText(component)
        viewer.show(block=False)
        viewer._app.processEvents()
        plotter = viewer._plotter
        camera = plotter.camera
        assert camera.parallel_projection
        np.testing.assert_allclose(camera.direction, [0., 0., -1.])
        camera.position = (.3, -.4, 5.)
        camera.focal_point = (.3, -.4, 0.)
        camera.up = (0., 1., 0.)
        camera.parallel_projection = True
        camera.parallel_scale = .56
        camera.view_angle = 22.
        camera.clipping_range = (.1, 40.)
        drag_to_rotate(viewer)

        def camera_state():
            cam = plotter.camera
            return (*cam.position, *cam.focal_point, *cam.up, cam.parallel_projection,
                    cam.parallel_scale, cam.view_angle, *cam.clipping_range)

        initial = camera_state()
        replacement = "Hx" if component == "Ex" else "H"
        for action in (viewer._play.click, viewer._advance_phase, viewer._play.click,
                       lambda: viewer._component.setCurrentText(replacement),
                       lambda: viewer._quantity.setCurrentText("imag"),
                       viewer._mesh.click, viewer._material.click, viewer._mesh.click,
                       viewer._material.click):
            action()
            viewer._app.processEvents()
            assert viewer._status.currentMessage() == ""
            assert viewer._plotter is plotter
            np.testing.assert_allclose(camera_state(), initial)
        viewer._component.setCurrentText("E" if component == "Ex" else "Ex")
        np.testing.assert_allclose(camera_state(), initial)
        viewer._component.setCurrentText(replacement)
        np.testing.assert_allclose(camera_state(), initial)
        viewer._reset_view.click()
        viewer._app.processEvents()
        assert viewer._component.currentText() == replacement
        np.testing.assert_allclose(viewer._plotter.camera.direction, [0., 0., -1.])
        assert not np.allclose(viewer._plotter.camera.focal_point, initial[3:6])
    finally:
        viewer._clear_body()
        viewer._window.close()


def test_planar_scalar_material_toggle_reuses_field_actor_and_zoom():
    viewer = ResultViewer(_ring_modes())
    try:
        viewer._component.setCurrentText("Ex")
        viewer.show(block=False)
        plane, camera = viewer._plane, viewer._plotter.camera
        camera.parallel_scale = .52
        for selected in (False, True):
            viewer._material.click()
            viewer._app.processEvents()
            assert viewer._plane is plane and viewer._plotter.actors["modal_plane"] is plane.scalar
            assert plane.material.visibility == selected
            assert plane.scalar.visibility and plane.bar.GetVisibility()
            assert viewer._plotter.camera.parallel_scale == .52
    finally:
        viewer._clear_body()
        viewer._window.close()


def test_planar_vtk_switches_modes_without_reusing_incompatible_sampling():
    from fem.waveguide import SampledFields

    x, y = np.arange(3.), np.arange(2.)
    values = np.arange(6.).reshape(2, 3)
    first = SampledFields((x, y), {"Ex": values})
    second = SampledFields((x, y), {"Ex": -values})
    points = np.array([[0., 0.], [1., 0.], [0., 1.]])
    nodal = SampledFields(points, {"Ex": [3., 2., 1.]}, mesh_points=points, mesh_cells=[[0, 1, 2]])
    modes = [fem.Mode(neff=1., beta=1., fields=f) for f in (first, second, nodal)]
    view = ResultViewer(fem.ModeSet(modes, frequency=1e9))
    view._material.setChecked(False)
    try:
        view._component.setCurrentText("Ex")
        plane = view._plane
        np.testing.assert_array_equal(plane.grid.regular_faces, [[0, 1, 4, 3], [1, 2, 5, 4]])
        np.testing.assert_array_equal(plane.grid.point_data["Field"], values.ravel())
        view._mode.setValue(1)
        assert view._plane is plane
        np.testing.assert_array_equal(plane.grid.point_data["Field"], -values.ravel())
        view._mode.setValue(2)
        assert view._plane is not plane and not view._status.currentMessage()
        np.testing.assert_array_equal(view._plane.grid.point_data["Field"], [3., 2., 1.])
    finally:
        view._clear_body()
        view._window.close()
