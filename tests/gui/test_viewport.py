"""Exercise actual OCC surfaces, VTK selection and mesh data without a desktop."""

from dataclasses import replace
from itertools import product

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

from fem import GeometryError, shapes
from fem.gui.project import Boundary, Feature, Port, Project, antenna_project, validate
from fem.gui.viewport import Viewport, _model_surfaces, _surface
from tests.gui.models import insert_project


@pytest.fixture
def viewport():
    app = QApplication.instance() or QApplication([])
    widget = Viewport()
    widget.resize(800, 600)
    project = insert_project()
    widget.set_model(project, validate(project))
    try:
        yield widget
    finally:
        widget.close()
        app.processEvents()


@pytest.fixture
def pointer(viewport):
    plot = viewport.plotter
    # An offscreen Qt interactor may start with a zero-sized VTK framebuffer.
    plot.interactor.resize(800, 600)
    ratio = plot.interactor.devicePixelRatioF()
    plot.render_window.SetSize(round(800 * ratio), round(600 * ratio))

    def send(x, y=300, dx=0, *, move=False, snap=False):
        actions = (
            [(QEvent.MouseMove, x)]
            if move
            else [(QEvent.MouseButtonPress, x), (QEvent.MouseButtonRelease, x + dx)]
        )
        for kind, pixel in actions:
            pos = QPointF(pixel, y)
            button = Qt.NoButton if move else Qt.LeftButton
            modifier = Qt.ShiftModifier if snap else Qt.NoModifier
            viewport.eventFilter(
                plot.interactor, QMouseEvent(kind, pos, pos, button, button, modifier)
            )

    return send


def test_pick_through_hole_and_hide(viewport, pointer):
    viewport.orient("z")
    plot = viewport.plotter
    picked = []
    viewport.picked.connect(picked.append)
    click = pointer

    click(400)  # A ray through the actual Boolean cut misses the solid.
    click(460, dx=20)  # Rotating the camera must not select.
    click(460)
    assert picked == ["", "Insert"]
    viewport.set_visible("Insert", False)
    click(460)
    assert picked[-1] == ""
    assert not plot.actors["edges:Insert"].visibility
    viewport.reset_visibility()
    assert plot.actors["solid:Insert"].visibility


def _antenna_layers(*features):
    return replace(antenna_project(), features=features, ports=())


def _slab(name, low, high):
    bounds = (str(low), str(high), "-5", "5", "-5", "5")
    return Feature(name, "Brick", bounds, "Dielectric")


def test_last_antenna_solid_owns_intersections_including_disconnected_remainders(viewport):
    left, right, insert = _slab("Left", -5, 5), _slab("Right", 0, 10), _slab("Insert", 2, 7)
    project = _antenna_layers(left, right, insert)
    model = validate(project)
    viewport.set_model(project, model)
    actors = viewport.plotter.actors
    np.testing.assert_allclose(actors["solid:Left"].bounds, (-5, 0, -5, 5, -5, 5))
    for name in ("Left", "Right", "Insert"):
        assert actors[f"solid:{name}"].mapper.dataset.volume == pytest.approx(500)
    # The insert splits Right into a 2 mm section and a 3 mm section.
    pieces = actors["solid:Right"].mapper.dataset.clean().split_bodies()
    assert sorted(tuple(piece.bounds[:2]) for piece in pieces) == [(0, 2), (7, 10)]
    assert model.shapes["Left"].bounds[1] == pytest.approx(0.005)

    reversed_project = _antenna_layers(right, left)
    viewport.set_model(reversed_project, validate(reversed_project))
    actors = viewport.plotter.actors
    assert actors["solid:Left"].mapper.dataset.volume == pytest.approx(1000)
    np.testing.assert_allclose(actors["solid:Right"].bounds, (5, 10, -5, 5, -5, 5))


def test_overwritten_final_solid_does_not_reappear_as_an_operand(viewport):
    project = _antenna_layers(_slab("Covered", -3, 3), _slab("Cover", -4, 4))
    viewport.set_model(project, validate(project))
    viewport.select("Covered")
    viewport.set_visible("Cover", False)
    actors = viewport.plotter.actors
    assert "solid:Covered" not in actors and "operand" not in actors
    assert not actors["solid:Cover"].visibility
    viewport.preview_feature("Covered")
    assert "operand" not in viewport.plotter.actors
    # Removing the later feature, unlike hiding it, restores the original solid.
    restored = _antenna_layers(project.features[0])
    viewport.set_model(restored, validate(restored))
    assert viewport.plotter.actors["solid:Covered"].mapper.dataset.volume == pytest.approx(600)


def test_hidden_vacuum_fill_leaves_a_pickable_pec_annulus(viewport, pointer):
    guide = _antenna_layers(
        Feature("Shell", "Cylinder", ("0", "0", "15", "-17", "17"), "PEC"),
        Feature("Fill", "Cylinder", ("0", "0", "11", "-17", "17"), "Vacuum"),
    )
    viewport.set_model(guide, validate(guide))
    viewport.orient("z")
    shell = viewport.plotter.actors["solid:Shell"].mapper.dataset
    assert shell.volume == pytest.approx(np.pi * (15**2 - 11**2) * 34, rel=0.005)
    picked = []
    viewport.picked.connect(picked.append)
    pointer(400)
    viewport.set_visible("Fill", False)
    pointer(400)
    pointer(530)
    assert picked == ["Fill", "", "Shell"]
    viewport.set_visible("Fill", True)
    pointer(400)
    assert picked[-1] == "Fill"


def test_touching_layers_reuse_uncut_surfaces_and_cuts_are_cached():
    project = _antenna_layers(_slab("A", -10, 0), _slab("B", 0, 5), _slab("C", 6, 8))
    model = validate(project)
    surfaces = _model_surfaces(model)
    for name, surface in surfaces.items():
        assert surface is _surface(model.shapes[name])
    overlap = _antenna_layers(*project.features, _slab("D", -2, 1))
    model = validate(overlap)
    cut = _model_surfaces(model)
    assert cut["C"] is surfaces["C"]
    assert cut["A"] is not surfaces["A"] and cut["B"] is not surfaces["B"]
    misses = _surface.cache_info().misses
    _model_surfaces(model)
    assert _surface.cache_info().misses == misses


def test_failed_overwrite_restores_callers_occ_options(monkeypatch):
    import gmsh

    from fem.mesh.gmsh_session import gmsh_session

    def fail(*args):
        raise RuntimeError("Cut failed")

    model = validate(_antenna_layers(_slab("Base", -7, 7), _slab("Tool", 2, 11)))
    with gmsh_session(gmsh):
        key = "Geometry.OCCBooleanPreserveNumbering"
        before = gmsh.option.getNumber(key)
        monkeypatch.setattr(gmsh.model.occ, "cut", fail)
        with pytest.raises(GeometryError, match="Cannot preview Base.*Cut failed"):
            _model_surfaces(model)
        assert gmsh.option.getNumber(key) == before


def test_face_picker_preserves_cuts_and_distinguishes_curved_walls(viewport, pointer):
    plot = viewport.plotter
    picked, solids = [], []
    viewport.face_picked.connect(lambda name, face: picked.append((name, face)))
    viewport.picked.connect(solids.append)
    viewport.set_face_mode(True)
    viewport.orient("z")
    pointer(400)  # Through hole.
    pointer(460, dx=20)  # Drag.
    pointer(460)
    assert picked == [("Insert", "z+")] and not solids
    mapper = plot.actors["solid:Insert"].mapper
    mesh = mapper.dataset
    top = np.all(np.isclose(mesh.points[mesh.regular_faces][:, :, 2], 20), axis=1)
    colours = mesh.cell_data["face_colour"]
    assert np.all(top == (colours == colours[top][0]).all(axis=1))
    plot.view_xy(negative=True)
    pointer(460)
    assert picked[-1] == ("Insert", "z-")
    viewport.set_face_mode(False)
    assert not mapper.scalar_visibility
    pointer(460)
    assert solids == ["Insert"]

    project = insert_project()
    cylinder = replace(project, features=(project.features[1],))
    viewport.set_model(cylinder, validate(cylinder))
    viewport.set_face_mode(True)
    viewport.orient("x")
    pointer(400, 355)
    assert picked[-1] == ("Bore", "surface")
    viewport.begin_pick("Brick")
    pointer(420, 310)
    assert viewport._anchor is not None and len(picked) == 3
    viewport.abort_pick()


def test_boundary_colours_and_lumped_port_survive_selection(viewport):
    base = antenna_project()
    plate = replace(base.features[0], name="Plate")
    port = Port("gap", "x", kind="Lumped", gap=("12", "15", "-2", "2", "-1", "1"))
    project = replace(
        base,
        features=(plate,),
        ports=(*base.ports, port),
        boundaries=(Boundary("Top", "Plate", "z+", "Copper"),),
    )
    viewport.set_model(project, validate(project))
    plot = viewport.plotter
    plate_mapper = plot.actors["solid:Plate"].mapper
    base_colours = plate_mapper.dataset.cell_data["face_colour"].copy()
    assert len(np.unique(base_colours, axis=0)) == 2
    viewport.highlight_face("Plate", "x-")
    assert len(np.unique(plate_mapper.dataset.cell_data["face_colour"], axis=0)) == 3
    viewport.highlight_face(None, None)
    np.testing.assert_array_equal(plate_mapper.dataset.cell_data["face_colour"], base_colours)
    assert "port:input" in plot.actors and "port:gap" in plot.actors
    gap = plot.actors["gap:gap"]
    assert 0 < gap.prop.opacity < 1
    np.testing.assert_allclose(gap.mapper.dataset.bounds, (12, 15, -2, 2, -1, 1))
    viewport.set_visible("Plate", False)
    assert not plot.actors["solid:Plate"].visibility


@pytest.mark.parametrize("first_port", (True, False))
def test_waveguide_pick_passes_through_metal_only_in_port_mode(viewport, pointer, first_port):
    project = antenna_project()
    if first_port:
        project = replace(project, ports=())
    viewport.set_model(project, validate(project))
    viewport.orient("z")
    plot = viewport.plotter
    shell = plot.actors["solid:Shell"]
    normal = shell.prop.opacity
    faces = []
    viewport.face_picked.connect(lambda name, face: faces.append((name, face)))
    viewport.set_port_pick(True)
    assert shell.prop.opacity < normal and not shell.pickable
    pointer(400)
    plot.view_xy(negative=True)
    pointer(400)
    assert faces == [("Fill", "z+"), ("Fill", "z-")]
    viewport.set_visible("Fill", False)
    pointer(400)
    assert len(faces) == 2
    viewport.set_face_mode(True)
    assert shell.pickable and shell.prop.opacity == normal
    pointer(400)
    assert faces[-1] == ("Shell", "z-")
    viewport.set_port_pick(False)
    pointer(400)
    assert len(faces) == 3


def test_port_inspection_shows_aperture_and_unsigned_axis(viewport):
    project = antenna_project()
    viewport.set_model(project, validate(project))
    plot = viewport.plotter
    base_colour = plot.actors["port:input"].prop.color
    viewport.show_port("input")
    assert plot.actors["solid:Fill"].prop.opacity < 0.5
    assert plot.actors["solid:Shell"].prop.opacity < 0.4
    assert not plot.actors["port_face"].pickable and not plot.actors["port_axis"].pickable
    np.testing.assert_allclose(
        plot.actors["port_face"].mapper.dataset.bounds, (-10, 10, -4, 4, -15, -15)
    )
    axis = plot.actors["port_axis"].mapper.dataset
    np.testing.assert_allclose(axis.center, (0, 0, -15))
    assert axis.n_lines == 1 and axis.bounds[4] < axis.bounds[5]
    assert "Z axis" in viewport.port_key.text()
    viewport.show_port("output")
    assert plot.actors["port:input"].prop.color == base_colour
    np.testing.assert_allclose(plot.actors["port_face"].mapper.dataset.center, (0, 0, 15))
    viewport.clear_port()
    assert not {"port_face", "port_axis"}.intersection(plot.actors)
    assert viewport.port_key.isHidden()
    assert plot.actors["solid:Fill"].prop.opacity == 1
    assert plot.actors["solid:Shell"].prop.opacity == 0.4


def test_nested_vacuum_cylinder_caps_can_be_picked_through_pec(viewport, pointer):
    guide = replace(
        antenna_project(),
        features=(
            Feature(
                "Cylinder1", "Cylinder", ("15", "34", "0", "0", "-17"), "PEC", placement="Base"
            ),
            Feature(
                "Cylinder2", "Cylinder", ("11", "30", "0", "0", "-15"), "Vacuum", placement="Base"
            ),
        ),
        ports=(),
    )
    viewport.set_model(guide, validate(guide))
    viewport.orient("z")
    plot = viewport.plotter
    housing = plot.actors["solid:Cylinder1"]
    bore = plot.actors["solid:Cylinder2"]
    assert 0 < housing.prop.opacity < 1 and 0 < bore.prop.opacity < 1
    assert plot.actors["edges:Cylinder2"].visibility
    picked = []
    viewport.face_picked.connect(lambda name, face: picked.append((name, face)))
    viewport.set_port_pick(True)
    pointer(400)
    plot.view_xy(negative=True)
    pointer(400)
    assert picked == [("Cylinder2", "z+"), ("Cylinder2", "z-")]
    viewport.set_face_mode(True)
    pointer(400)
    assert picked[-1] == ("Cylinder1", "z-")  # No cut into the outer PEC.
    viewport.set_face_mode(False)

    guide = replace(
        guide,
        ports=(
            Port("input", "z", solid="Cylinder2", face="z-", shape="Circle"),
            Port("output", "z", solid="Cylinder2", face="z+", shape="Circle", amplitude="0"),
        ),
    )
    viewport.set_model(guide, validate(guide))
    for name, z in (("input", -15), ("output", 15)):
        viewport.show_port(name)
        disc = plot.actors["port_face"].mapper.dataset
        np.testing.assert_allclose(disc.center, (0, 0, z), atol=1e-8)
        assert disc.area == pytest.approx(np.pi * 11**2, rel=0.001)
        assert "Radius 11 mm" in viewport.port_key.text()
    viewport.clear_port()
    assert "port_face" not in plot.actors and viewport.port_key.isHidden()
    assert plot.actors["port:input"].visibility and plot.actors["port:output"].visibility


@pytest.mark.parametrize("axis", ("x", "y", "z"))
def test_circular_port_keeps_local_centre_and_radius_on_each_axis(viewport, axis):
    port = Port("aperture", axis, "5", ("-2", "4", "3.5"), shape="Circle")
    project = replace(antenna_project(), ports=(port,))
    viewport.set_model(project, validate(project))
    plot = viewport.plotter
    ring = plot.actors["port:aperture"].mapper.dataset
    index = "xyz".index(axis)
    np.testing.assert_allclose(ring.points[:, index], 5)
    uv = np.delete(ring.points, index, axis=1)
    np.testing.assert_allclose(np.linalg.norm(uv - [-2, 4], axis=1), 3.5)
    viewport.show_port("aperture")
    disc = plot.actors["port_face"].mapper.dataset
    np.testing.assert_allclose(disc.points, ring.points)
    assert disc.area == pytest.approx(np.pi * 3.5**2, rel=0.001)
    np.testing.assert_allclose(plot.actors["port_axis"].mapper.dataset.center, ring.center)


def test_lumped_port_inspection_shows_both_terminals_and_ends_on_mesh_view(viewport):
    from fem.gui.patch import lumped_patch_project

    project = lumped_patch_project()
    viewport.set_model(project, validate(project))
    plot = viewport.plotter
    viewport.show_port("Feed")
    contacts = plot.actors["port_face"].mapper.dataset
    heights = contacts.points[contacts.regular_faces, 2]
    np.testing.assert_allclose(np.sort(heights.mean(axis=1)), (0, 2.4))
    assert np.all(np.ptp(heights, axis=1) == 0)
    assert "Z axis" in viewport.port_key.text()
    assert plot.actors["solid:Patch"].prop.opacity < 0.5
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]) * 1e-3
    viewport.set_mesh(points, np.array([[0, 1, 2, 3]]))
    viewport.show_mesh()
    assert not {"port_face", "port_axis"}.intersection(plot.actors)
    assert viewport.port_key.isHidden() and not plot.actors["gap:Feed"].visibility
    viewport.show_port("Feed")
    assert "mesh" not in plot.actors and plot.actors["port_face"].visibility
    viewport.set_face_mode(True)
    assert plot.actors["solid:Patch"].prop.opacity == 1
    assert viewport.port_key.isHidden()


def test_frame_visible_layers_and_return_to_domain(viewport):
    from fem.gui.patch import lumped_patch_project

    project = lumped_patch_project()
    viewport.set_model(project, validate(project))
    camera = viewport.plotter.camera
    initial = camera.parallel_scale
    viewport.fit()
    full = camera.parallel_scale
    viewport.fit_solids()
    stack = camera.parallel_scale
    assert stack < full
    assert initial == pytest.approx(stack)
    viewport.set_visible("Ground", False)
    viewport.set_visible("Laminate", False)
    viewport.fit_solids()
    assert camera.parallel_scale < stack
    assert camera.focal_point[2] == pytest.approx(2.55)
    viewport.set_visible("Patch", False)
    viewport.fit_solids()
    assert camera.parallel_scale == pytest.approx(full)


def test_antenna_domain_uses_solver_bounds_and_restores_camera(viewport, pointer):
    guide = antenna_project()
    guide = replace(guide, settings=replace(guide.settings, pml_thickness="5", pml_distance="12"))
    resolved = validate(guide)
    viewport.set_model(guide, resolved)
    plot = viewport.plotter
    for name, limits in (
        ("domain", resolved.domain),
        ("pml_interface", resolved.physical_domain),
        ("nf2ff", resolved.monitor),
    ):
        actor = plot.actors[name]
        assert not actor.pickable
        np.testing.assert_allclose(actor.mapper.dataset.bounds, np.asarray(limits) * 1000)
    assert len({plot.actors[k].prop.color.hex_rgb for k in viewport._outlines}) == 3

    viewport.orient("x")
    plot.camera.Zoom(1.4)
    eye, scale = plot.camera_position, plot.camera.parallel_scale
    viewport.show_domain()
    viewport.show_domain()  # A second inspection must not overwrite the return view.
    assert plot.camera.parallel_scale > scale
    assert not viewport.domain_key.isHidden()
    assert "5 mm thick" in viewport.domain_key.text() and "12 mm gap" in viewport.domain_key.text()
    assert not plot.actors["pml_shell"].pickable
    picks = []
    viewport.picked.connect(picks.append)
    pointer(400)
    assert picks == ["Shell"]
    viewport.clear_domain()
    assert "pml_shell" not in plot.actors and viewport.domain_key.isHidden()
    np.testing.assert_allclose(tuple(plot.camera_position), tuple(eye))
    assert plot.camera.parallel_scale == pytest.approx(scale)

    # Increasing air clearance alone should not change the geometry view.
    wider = replace(guide, settings=replace(guide.settings, pml_distance="25"))
    viewport.set_model(wider, validate(wider))
    np.testing.assert_allclose(tuple(plot.camera_position), tuple(eye))
    assert plot.camera.parallel_scale == pytest.approx(scale)
    assert "25 mm gap" in viewport.domain_key.text()


def test_domain_layers_follow_mesh_and_project_switches(viewport):
    guide = antenna_project()
    manual = replace(guide, settings=replace(guide.settings, auto_domain=False))
    viewport.set_model(manual, validate(manual))
    plot = viewport.plotter
    keys = ("domain", "pml_interface", "nf2ff")
    viewport.show_domain()
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]) * 1e-3
    viewport.set_mesh(points, np.array([[0, 1, 2, 3]]))
    viewport.show_mesh(section=True, normal="x")
    assert all(not plot.actors[name].visibility for name in keys)
    assert viewport.domain_key.isHidden() and "pml_shell" not in plot.actors
    viewport.show_domain()
    assert all(plot.actors[name].visibility for name in keys) and "mesh" not in plot.actors
    blank = Project()
    resolved = validate(blank)
    viewport.set_model(blank, resolved)
    assert not viewport._parts and not viewport.has_object_mesh
    assert viewport.domain_key.isHidden() and "pml_shell" not in plot.actors
    viewport.show_domain()
    assert all(plot.actors[name].visibility for name in keys)
    assert "pml_shell" in plot.actors and not viewport.domain_key.isHidden()
    np.testing.assert_allclose(plot.actors["nf2ff"].bounds, np.asarray(resolved.monitor) * 1000)


def test_profile_preview_maps_local_axes_and_preserves_cached_geometry(viewport):
    profile = shapes.Rectangle(bounds=(-0.005, 0.015, 0.004, 0.011))
    plot = viewport.plotter
    for axis, expected in (
        ("x", (7, 7, -5, 15, 4, 11)),
        ("y", (-5, 15, 7, 7, 4, 11)),
        ("z", (-5, 15, 4, 11, 7, 7)),
    ):
        viewport.show_profile(profile, axis, 0.007)
        np.testing.assert_allclose(plot.actors["profile"].mapper.dataset.bounds, expected)
        assert plot.actors["profile_edges"].mapper.dataset.n_lines == 4
    viewport.show_profile(None, "y", 0.002)
    xmin, xmax, _, _, zmin, zmax = plot.actors["domain"].bounds
    np.testing.assert_allclose(
        plot.actors["workplane"].mapper.dataset.bounds, (xmin, xmax, 2, 2, zmin, zmax)
    )
    assert "profile" not in plot.actors and "profile_edges" not in plot.actors
    viewport.clear_profile()
    assert plot.actors["solid:Insert"].prop.opacity == 1
    project = insert_project()
    viewport.set_model(project, validate(project))
    assert "workplane" not in plot.actors and "plane_frame" not in plot.actors
    assert plot.actors["solid:Insert"].prop.opacity == 1


def test_placement_temporarily_reveals_hidden_feature_and_marks_its_origin(viewport, pointer):
    plot = viewport.plotter
    body = plot.actors["solid:Insert"]
    colour = body.prop.color
    width = plot.actors["edges:Insert"].prop.line_width
    viewport.set_visible("Insert", False)
    viewport.preview_feature("Insert", position=(-0.024, -0.017, 0))
    assert body.visibility and body.prop.color != colour
    assert 0 < body.prop.opacity < 1
    assert plot.actors["edges:Insert"].prop.line_width > width
    marker = plot.actors["origin"].mapper.dataset
    assert marker.n_lines == 3
    np.testing.assert_allclose(marker.center, (-24, -17, 0))
    picked = []
    viewport.picked.connect(picked.append)
    pointer(100)
    assert not picked
    assert body.visibility

    project = insert_project()
    viewport.set_model(project, validate(project))
    assert "origin" not in plot.actors
    restored = plot.actors["solid:Insert"]
    assert not restored.visibility
    assert restored.prop.color == colour and restored.prop.opacity == 1
    assert plot.actors["edges:Insert"].prop.line_width == width


def test_preview_identifies_operand_inside_boolean_and_clears_between_previews(viewport):
    plot = viewport.plotter
    viewport.preview_feature("Bore", position=(0, 0, -0.001))
    assert "operand_edges" in plot.actors
    assert plot.actors["solid:Insert"].prop.opacity < plot.actors["operand"].prop.opacity
    viewport.preview_feature("Insert")
    assert not {"operand", "operand_edges", "origin"}.intersection(plot.actors)


def test_pick_brick_base_with_grid_snapping_and_cancel(viewport, pointer):
    shapes = []
    viewport.base_picked.connect(shapes.append)
    plot = viewport.plotter
    before = tuple(plot.camera_position)
    viewport.begin_pick("Brick")
    pointer(460, 218, snap=True)
    pointer(460, 380, snap=True)  # zero width
    assert not shapes
    pointer(340, 380, move=True, snap=True)
    outline = plot.actors["outline"].mapper.dataset.bounds
    grid = plot.actors["grid"].mapper.dataset.points
    for i, value in enumerate(outline):
        assert np.any(np.isclose(grid[:, i // 2], value))
    assert outline[0] < 0 < outline[1] and outline[2] < 0 < outline[3]
    pointer(340, 380, snap=True)
    assert len(shapes) == 1
    np.testing.assert_allclose(list(map(float, shapes[0])), outline[:4])
    assert "outline" not in plot.actors and "anchor" not in plot.actors
    np.testing.assert_allclose(tuple(plot.camera_position), before)
    assert plot.actors["solid:Insert"].prop.opacity == 1
    viewport.begin_pick("Brick")
    pointer(400)
    pointer(420, 330, move=True)
    viewport.abort_pick()
    assert "outline" not in plot.actors and len(shapes) == 1


def test_pick_cylinder_uses_radius_after_two_distinct_points(viewport, pointer):
    shapes = []
    viewport.base_picked.connect(shapes.append)
    viewport.begin_pick("Cylinder")
    viewport.orient("x")
    pointer(400)  # parallel to the workplane
    assert "anchor" not in viewport.plotter.actors
    viewport.orient("z")
    pointer(400, 299)
    pointer(400, 299)
    assert not shapes
    pointer(420, 299, move=True)
    pointer(460, 299, move=True)
    expected_radius = viewport.plotter.camera.parallel_scale / 5
    np.testing.assert_allclose(
        viewport.plotter.actors["outline"].mapper.dataset.bounds[:2],
        (-expected_radius, expected_radius),
    )
    pointer(460, 299)
    np.testing.assert_allclose(list(map(float, shapes[0])), (0, 0, expected_radius))


def test_history_operands_ports_and_failed_edit(viewport):
    plot = viewport.plotter
    viewport.select("Bore")
    assert 0 < plot.actors["operand"].prop.opacity < 1
    viewport.select(None)
    assert "operand" not in plot.actors
    old = plot.actors["solid:Insert"]
    project = insert_project()
    parameters = (*project.parameters[:-1], replace(project.parameters[-1], expression="40"))
    bad = replace(project, parameters=parameters)
    with pytest.raises(GeometryError, match="Cannot preview Insert"):
        viewport.set_model(bad, validate(bad))
    assert plot.actors["solid:Insert"] is old
    guide = antenna_project()
    viewport.set_model(guide, validate(guide))
    assert "solid:Insert" not in plot.actors
    for name, z in (("input", -15), ("output", 15)):
        bounds = plot.actors[f"port:{name}"].mapper.dataset.bounds
        np.testing.assert_allclose(bounds, (-10, 10, -4, 4, z, z))


def test_3d_mesh_uses_physical_triangles_including_metal_and_remembers_camera(viewport):
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -30]]) * 1e-3
    tetrahedra = np.array([[0, 1, 2, 3], [0, 2, 1, 4]])
    metal = np.array([[2, 1, 0]])
    viewport.set_mesh(points, tetrahedra, tags=[4, 0], background=0, metal=metal)
    viewport.show_mesh()
    plot = viewport.plotter
    surface = plot.actors["mesh"].mapper.dataset
    assert surface.n_cells == 4  # No double surface where the conductor touches the dielectric.
    assert set(surface.cell_data["region"]) == {1, 2}
    assert surface.bounds[4:] == pytest.approx((0, 1))
    plot.camera.Zoom(2)
    scale = plot.camera.parallel_scale
    viewport.show_mesh(full_domain=True)
    assert plot.actors["mesh"].mapper.dataset.bounds[4] == pytest.approx(-30)
    viewport.show_mesh()
    assert plot.camera.parallel_scale == pytest.approx(scale)
    # With PEC and vacuum alone, the conductor has no volume cells.
    viewport.set_mesh(points, tetrahedra, tags=[0, 0], background=0, metal=metal)
    viewport.show_mesh()
    assert plot.actors["mesh"].mapper.dataset.n_cells == 1
    viewport.set_mesh(points, tetrahedra, tags=[0, 0], background=0)
    viewport.show_mesh()
    assert not viewport.has_object_mesh
    assert plot.actors["mesh"].mapper.dataset.n_cells == 2


@pytest.mark.parametrize("order", [2, 3])
def test_curved_object_domain_and_section_share_the_coordinate_map(viewport, order):
    from fem.common._mesh_display import face_points

    first = np.vstack((np.zeros(3), np.eye(3)))
    points = np.vstack((first, first + [3, 0, 0])) * 1e-3
    tetrahedra = np.arange(8).reshape(2, 4)
    metal = np.array([[0, 1, 3]])
    if order == 2:
        vertices, dy = [[0, 1]], [-0.1]
    else:
        # Include a cubic face node which affects the cut but no original edge.
        vertices, dy = [[0, 0, 1], [0, 1, 1], [0, 1, 3]], [-0.08, -0.07, -0.09]
    offsets = np.zeros((len(vertices), 3))
    offsets[:, 1] = dy
    geometry = dict(vertices=np.asarray(vertices), offsets=offsets * 1e-3)
    viewport.set_mesh(points, tetrahedra, tags=[0, 1], metal=metal, geometry=geometry)
    plot = viewport.plotter
    viewport.show_mesh()
    surface = plot.actors["mesh"].mapper.dataset
    edges = plot.actors["mesh_edges"].mapper.dataset
    assert surface.n_cells > 1 and edges.n_lines == 3
    assert set(surface.cell_data["region"]) == {2}
    assert surface.bounds[1] == edges.bounds[1] == pytest.approx(1)
    assert surface.bounds[2] <= edges.bounds[2] < -0.07
    assert not plot.actors["mesh"].prop.show_edges

    viewport.show_mesh(full_domain=True)
    assert plot.actors["mesh_edges"].mapper.dataset.n_lines == 12
    assert plot.actors["mesh"].mapper.dataset.bounds[2] == pytest.approx(surface.bounds[2])
    assert set(plot.actors["mesh"].mapper.dataset.cell_data["region"]) == {0, 1}
    viewport.show_mesh(section=True, normal="z", fraction=0.5)
    section = plot.actors["mesh"].mapper.dataset
    assert set(section.cell_data["region"]) == {0, 1}
    np.testing.assert_allclose(section.points[:, 2], 0.5)
    mid = face_points(points, metal, geometry, np.array([[0.25, 0.25, 0.5]]))[0, 0] * 1e3
    assert np.min(np.linalg.norm(section.points - mid, axis=1)) < 1e-6
    wires = plot.actors["mesh_edges"].mapper.dataset
    ends = wires.points[wires.lines.reshape(-1, 3)[:, 1:]]
    assert np.min(np.linalg.norm(ends - mid, axis=2)) < 1e-6
    # Every segment of the straight tet's section lies on its perimeter.
    x, y, _ = ends.mean(axis=1).T
    assert not np.any((x > 3 + 1e-6) & (y > 1e-6) & (x + y < 3.5 - 1e-6))
    viewport.show_model()
    assert {"mesh", "mesh_edges"}.isdisjoint(plot.actors)


def test_sections_keep_model_camera_and_invalidate_after_edit(viewport):
    plot = viewport.plotter
    viewport.orient("x")
    plot.camera.Zoom(1.5)
    position, scale = plot.camera_position, plot.camera.parallel_scale
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1]]) * 1e-3
    tetrahedra = np.array([[0, 1, 2, 3], [0, 2, 1, 4]])
    viewport.set_mesh(points, tetrahedra, tags=[2, 7])
    viewport.show_mesh(section=True)
    section = plot.actors["mesh"].mapper.dataset
    assert set(section.cell_data["region"]) == {0, 1}
    np.testing.assert_allclose(section.points[:, 1], 0.5)
    assert not plot.actors["solid:Insert"].visibility
    viewport.show_mesh(section=False)
    assert plot.actors["mesh"].mapper.dataset.n_cells == 2
    viewport.show_model()
    assert "mesh" not in plot.actors
    assert plot.actors["solid:Insert"].visibility
    np.testing.assert_allclose(tuple(plot.camera_position), tuple(position))
    assert plot.camera.parallel_scale == pytest.approx(scale)
    viewport.show_mesh()
    project = insert_project()
    viewport.set_model(project, validate(project))
    assert "mesh" not in plot.actors
    np.testing.assert_allclose(tuple(plot.camera_position), tuple(position))
    with pytest.raises(ValueError, match="Generate a mesh"):
        viewport.show_mesh()


def test_sections_follow_mesh_bounds_and_remember_zoom_per_normal(viewport):
    plot = viewport.plotter
    points = np.array(list(product((2, 102), (-8, 10), (4, 7)))) * 1e-3
    cells = np.array(
        [[0, 1, 3, 7], [0, 1, 5, 7], [0, 2, 3, 7], [0, 2, 6, 7], [0, 4, 5, 7], [0, 4, 6, 7]]
    )
    viewport.set_mesh(points, cells, tags=[1, 1, 2, 2, 3, 3])
    for normal, fraction, coordinate, area, span in (
        ("x", 0, 2, 18 * 3, 18 / (800 / 600)),
        ("y", 0.25, -3.5, 100 * 3, 100 / (800 / 600)),
        ("z", 1, 7, 100 * 18, 100 / (800 / 600)),
    ):
        viewport.show_mesh(section=True, normal=normal, fraction=fraction)
        axis = "xyz".index(normal)
        dataset = plot.actors["mesh"].mapper.dataset
        assert dataset.area == pytest.approx(area)
        np.testing.assert_allclose(dataset.points[:, axis], coordinate)
        assert abs(plot.camera.direction[axis]) == pytest.approx(1)
        assert plot.camera.parallel_scale == pytest.approx(0.57 * span)
        if normal == "x":
            plot.camera.Zoom(1.75)
            scale = plot.camera.parallel_scale
            eye = plot.camera.position
    viewport.show_mesh(section=True, normal="x", fraction=0.9)
    np.testing.assert_allclose(plot.camera.position, np.add(eye, [90, 0, 0]))
    assert plot.camera.parallel_scale == pytest.approx(scale)
    np.testing.assert_allclose(plot.actors["mesh"].mapper.dataset.points[:, 0], 92)
    for normal, fraction in (("xy", 0.5), ("z", -0.1), ("y", 1.1), ("x", np.nan)):
        with pytest.raises(ValueError, match="normal"):
            viewport.show_mesh(section=True, normal=normal, fraction=fraction)
    np.testing.assert_allclose(plot.actors["mesh"].mapper.dataset.points[:, 0], 92)
