"""Topological and numerical checks for two-sided conducting sheets."""

import numpy as np
import pytest
from skfem import Basis, FacetBasis, MeshTri

import fem
from fem.common.tet_hcurl import tetrahedral_element
from fem.mesh.radiation import build_mesh


pytestmark = pytest.mark.gmsh
PEC = fem.materials.PEC
FILM = fem.materials.SurfaceImpedance(name="Film", impedance=2 + 3j)
BOARD = fem.Material(name="Board", epsilon=2.25)


def _sheet(x=(-0.4, 0.4), y=(-0.4, 0.4), *, axis="z", position=0):
    return fem.shapes.Sheet(shape=fem.shapes.Rectangle(bounds=(x, y)), axis=axis, position=position)


def _area(mesh, facets):
    xyz = mesh.p.T[mesh.facets[:, facets].T]
    cross = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    return np.linalg.norm(cross, axis=1).sum() / 2


def _mesh(regions):
    mesh, data, faces = build_mesh(np.array([[-1.0, 1.0]] * 3), regions, 0.29)
    np.testing.assert_array_equal(
        np.sort(np.concatenate(list(faces.values()))), mesh.boundary_facets()
    )
    # Any extra cracks would appear among the unassigned exterior faces.
    assert _area(mesh, faces[0]) == pytest.approx(24)
    xyz = mesh.p[:, mesh.facets[:, faces[0]]]
    assert np.all(np.any(np.all(np.isclose(abs(xyz), 1), axis=1), axis=0))
    # A rim-to-rim chord cannot leave one Nédélec edge shared by four triangles.
    _, counts = np.unique(mesh.f2e[:, mesh.boundary_facets()], return_counts=True)
    assert np.all(counts == 2)
    assert len(data.metadata["element_tags"]) == mesh.nelements
    return mesh, data, faces


@pytest.mark.parametrize("axis, order", [("x", 1), ("y", 2), ("z", 1)])
def test_sheet_has_independent_tangential_traces_but_a_connected_rim(axis, order):
    sheet = _sheet(axis=axis, position=0.13)
    mesh, data, faces = _mesh([(sheet, FILM)])
    assert set(data.metadata["boundary_facets"]) == {"sibc"}
    assert np.all(data.metadata["element_tags"] == 0)
    assert data.metadata["physical_names"][1] == "Film"
    assert np.all(mesh.f2t[1, faces[1]] == -1)
    d = "xyz".index(axis)
    adjacent = mesh.t[:, mesh.f2t[0, faces[1]]]
    above = mesh.p[d, adjacent].mean(axis=0) > sheet.position
    positive, negative = faces[1][above], faces[1][~above]
    assert _area(mesh, positive) == pytest.approx(0.64)
    assert _area(mesh, negative) == pytest.approx(0.64)
    basis = Basis(mesh, tetrahedral_element(order), intorder=2)
    a, b = (basis.get_dofs(facets=side).all() for side in (positive, negative))
    edges, counts = np.unique(mesh.f2e[:, positive], return_counts=True)
    rim = edges[counts == 1]
    shared = np.intersect1d(a, b)
    np.testing.assert_array_equal(shared, np.sort(basis.dofs.edge_dofs[:, rim].ravel()))
    assert len(shared) < len(a) == len(b)
    # A field on one interior DOF gives exactly zero trace on the opposite side.
    coeff = np.zeros(basis.N)
    coeff[np.setdiff1d(a, b)[0]] = 1

    def tangential_trace(facets):
        trace = FacetBasis(mesh, basis.elem, facets=facets, dofs=basis.dofs, intorder=3)
        return np.cross(trace.normals, trace.interpolate(coeff), axis=0)

    assert np.linalg.norm(tangential_trace(positive)) > 0
    np.testing.assert_allclose(tangential_trace(negative), 0, atol=1e-14)


def test_tiny_triangle_has_a_non_shared_interior_even_at_coarse_size():
    profile = fem.shapes.Polygon(points=((-0.005, -0.005), (0.005, -0.005), (0, 0.005)))
    mesh, data, faces = _mesh([(fem.shapes.Sheet(shape=profile), PEC)])
    assert len(faces[1]) >= 6
    assert _area(mesh, faces[1]) == pytest.approx(0.0001)
    xyz = data.coordinates[data.elements]
    volume = abs(np.linalg.det(xyz[:, 1:] - xyz[:, :1])) / 6
    assert volume.min() > 0
    assert volume.sum() == pytest.approx(8)


def test_overlapping_and_intersecting_sheets_keep_the_last_material_on_each_patch():
    overlay = _sheet((-0.2, 0.5), (-0.1, 0.1))
    across = _sheet((-0.15, 0.15), (-0.15, 0.15), axis="y")
    mesh, data, faces = _mesh([(_sheet(), FILM), (overlay, PEC), (across, fem.materials.copper)])
    assert _area(mesh, faces[1]) == pytest.approx(2 * (0.64 - 0.6 * 0.2))
    assert _area(mesh, faces[2]) == pytest.approx(2 * 0.7 * 0.2)
    assert _area(mesh, faces[3]) == pytest.approx(2 * 0.3**2)
    assert len(data.metadata["boundary_facets"]["pec"]) == len(faces[2])
    assert len(data.metadata["boundary_facets"]["sibc"]) == len(faces[1]) + len(faces[3])


def test_sheet_on_conductor_replaces_only_the_exposed_side():
    plate = fem.shapes.Box(bounds=((-0.6, 0.6), (-0.5, 0.5), (-0.1, 0)))
    mesh, _, faces = _mesh([(plate, PEC), (_sheet(), FILM)])
    total = 2 * (1.2 + 1.2 * 0.1 + 0.1)
    assert _area(mesh, faces[2]) == pytest.approx(0.64)
    assert _area(mesh, faces[1]) == pytest.approx(total - 0.64)
    mesh, _, faces = _mesh([(_sheet(), FILM), (plate, PEC)])
    assert set(faces) == {0, 2}
    assert _area(mesh, faces[2]) == pytest.approx(total)


@pytest.mark.parametrize("end, area", [(0, 1.28), (0.1, 1.04)])
def test_later_dielectric_only_replaces_sheet_in_its_interior(end, area):
    substrate = fem.shapes.Box(bounds=((-0.2, 0.5), (-0.1, 0.1), (-0.1, end)))
    mesh, data, faces = _mesh([(_sheet(), FILM), (substrate, BOARD)])
    assert _area(mesh, faces[1]) == pytest.approx(area)
    assert set(data.metadata["element_tags"]) == {0, 2}
    if end == 0:
        assert set(data.metadata["element_tags"][mesh.f2t[0, faces[1]]]) == {0, 2}
    mesh, _, faces = _mesh([(substrate, BOARD), (_sheet(), FILM)])
    assert _area(mesh, faces[2]) == pytest.approx(1.28)


def test_later_fill_can_cover_both_sides_of_a_preexisting_interface():
    substrate = fem.shapes.Box(bounds=((-0.5, 0.5), (-0.5, 0.5), (-0.1, 0)))
    fill = fem.shapes.Box(bounds=((-0.55, 0.55), (-0.55, 0.55), (-0.2, 0.2)))
    _, data, faces = _mesh([(substrate, BOARD), (_sheet(), PEC), (fill, fem.materials.vacuum)])
    assert set(faces) == {0}
    assert set(data.metadata["element_tags"]) == {0, 3}


@pytest.mark.parametrize("half_width", [0.25, 0.4])
def test_sheet_cutting_through_entire_later_volume_keeps_only_its_overhang(half_width):
    side = (-half_width, half_width)
    fill = fem.shapes.Box(bounds=(side, side, (-0.1, 0.1)))
    mesh, _, faces = _mesh([(_sheet(), FILM), (fill, BOARD)])
    if half_width == 0.4:
        assert set(faces) == {0}
    else:
        assert _area(mesh, faces[1]) == pytest.approx(2 * (0.8**2 - (2 * half_width) ** 2))
        centers = mesh.p[:, mesh.facets[:, faces[1]]].mean(axis=1)
        assert not fill.contains(*centers).any()
    # Reversing the history intentionally embeds the film through the full volume.
    mesh, _, faces = _mesh([(fill, BOARD), (_sheet(), FILM)])
    assert _area(mesh, faces[2]) == pytest.approx(2 * 0.8**2)


def test_distinct_substrates_do_not_erase_their_shared_sheet_even_with_the_same_material():
    side = (-0.4, 0.4)
    lower = fem.shapes.Box(bounds=(side, side, (-0.1, 0)))
    upper = fem.shapes.Box(bounds=(side, side, (0, 0.1)))
    mesh, data, faces = _mesh([(_sheet(), FILM), (lower, BOARD), (upper, BOARD)])
    assert _area(mesh, faces[1]) == pytest.approx(2 * 0.8**2)
    assert set(data.metadata["element_tags"][mesh.f2t[0, faces[1]]]) == {2, 3}


def _microstrip(solver, thickness=0):
    copper = fem.materials.copper
    board = fem.Material(name="FR-4", epsilon=4.4)
    x, y = (0, 0.02), (-0.015, 0.015)
    ground = fem.shapes.Box(bounds=(x, y, (-0.0002, 0)))
    substrate = fem.shapes.Box(bounds=(x, y, (0, 0.0016)))
    strip = _sheet((0, 0.012), (-0.0015, 0.0015), position=0.0016)
    if thickness:
        strip = fem.shapes.Extrusion(shape=strip.shape, z_range=(0.0016, 0.0016 + thickness))
    solver.add_geometry(shape=ground, material=copper)
    solver.add_geometry(shape=substrate, material=board)
    solver.add_geometry(shape=strip, material=copper)
    return fem.shapes.Rectangle(bounds=(-0.009, 0.009, 0, 0.008))


def test_single_edge_strip_on_port_backing_has_two_traces_in_the_mode_mesh():
    solver = fem.AntennaSolver3D(frequency=2.45e9, pml_layers=1, pml_distance=0.009)
    aperture = _microstrip(solver)
    # A short shield with a solid backing at x = 0.
    housing = fem.shapes.Box(bounds=(-0.0005, 0.002, -0.0095, 0.0095, -0.0002, 0.0085))
    bore = fem.shapes.Box(bounds=(0, 0.003, -0.009, 0.009, 0, 0.008))
    solver.add_geometry(
        shape=fem.shapes.Difference(shape=housing, tool=bore), material=fem.materials.copper
    )
    solver.add_waveguide_port(
        name="feed", axis="x", position=0, cross_section=aperture, num_modes=1
    )
    # The initial mesh spans the 3 mm strip in a single edge between free rims.
    solver.mesh(max_element_size=0.010, element_order=1)
    mesh = solver._mesh
    _, counts = np.unique(mesh.f2e[:, mesh.boundary_facets()], return_counts=True)
    assert np.all(counts == 2)

    modes = solver.solve_port_modes(port="feed", backend="scipy")
    section = MeshTri(modes.mesh_data.coordinates.T, modes.mesh_data.elements.T)
    edges = section.facets[:, section.boundary_facets()]
    trace = edges[:, np.all(np.isclose(section.p[1, edges], 0.0016), axis=0)]
    across = section.p[0, trace]
    assert np.abs(across[0] - across[1]).sum() == pytest.approx(2 * 0.003)
    assert len(np.unique(trace[np.isclose(across, 0)])) == 2
    assert modes[0].metadata["classification"] == "propagating"
    assert 1.5 < modes.neff[0].real < 2.1


@pytest.mark.parametrize("thickness", [0, 0.0002])
def test_unshielded_port_cut_separates_a_strip_from_the_rear_trace_on_remesh(thickness):
    solver = fem.AntennaSolver3D(frequency=2.45e9, pml_layers=1, pml_distance=0.009)
    aperture = _microstrip(solver, thickness)
    solver.add_waveguide_port(
        name="feed", axis="x", position=0, cross_section=aperture, microstrip=True
    )

    def check():
        mesh, data, faces = solver._physical_domain
        assert set(faces) == {-1, 0, 1, 3}
        boundaries = data.metadata["boundary_facets"]
        assert set(boundaries) == {"sibc"}
        assert len(boundaries["sibc"]) == len(faces[1]) + len(faces[3])
        _, counts = np.unique(mesh.f2e[:, mesh.boundary_facets()], return_counts=True)
        assert np.all(counts == 2)
        cells = mesh.f2t[0, faces[-1]]
        front = mesh.p[0, mesh.t[:, cells]].mean(axis=0) > 0
        assert set(data.metadata["element_tags"][cells[front]]) == {0, 2}
        assert set(data.metadata["element_tags"][cells[~front]]) == {0}
        for side, length in (
            (front, 0.003 if thickness else 0.006),
            (~front, 0.003 if thickness else 0),
        ):
            facets = faces[-1][side]
            assert _area(mesh, facets) == pytest.approx(0.018 * 0.008 - 0.003 * thickness)
            # Two strip traces on the board side, none in air. For solid
            # copper both sides have a hole bounded by the real strip end.
            edges, counts = np.unique(mesh.f2e[:, facets], return_counts=True)
            rim = mesh.edges[:, edges[counts == 1]]
            trace = rim[:, np.all(np.isclose(mesh.p[2, rim], 0.0016), axis=0)]
            assert np.abs(np.diff(mesh.p[1, trace], axis=0)).sum() == pytest.approx(length)
        end = faces[3][np.all(np.isclose(mesh.p[0, mesh.facets[:, faces[3]]], 0), axis=0)]
        assert _area(mesh, end) == pytest.approx(0.003 * thickness)
        assert np.all(mesh.p[0, mesh.t[:, mesh.f2t[0, end]]].mean(axis=0) < 0)
        assert _area(solver._mesh, solver._faces[-1]) == pytest.approx(_area(mesh, faces[-1]))
        assert not np.intersect1d(solver._faces[-1], solver._pml_wall).size
        assert not np.intersect1d(solver._faces[-1], solver._metal_faces()[1]).size
        return cells

    solver.mesh(max_element_size=0.010, element_order=1)
    indicators = np.zeros(len(solver.mesh_data.elements))
    indicators[check()] = 1
    solver.configure_adaptivity(refinement_backend="gmsh")
    solver._refine_driven(indicators)
    check()


def test_numerical_cuts_keep_input_indices_and_follow_the_final_materials():
    side = (-0.15, 0.15)
    cuts = tuple(_sheet(side, side, position=z) for z in (0, 0.5, 0.8))
    board = fem.shapes.Box(bounds=((-0.2, 0.2),) * 3)
    metal = fem.shapes.Box(bounds=((-0.2, 0.2), (-0.2, 0.2), (0.4, 0.6)))
    # A later dielectric overwrites the first physical sheet. Its numerical
    # cut remains. The second cut lies wholly inside a solid conductor.
    regions = [(cuts[0], FILM), (board, BOARD), (metal, PEC)]
    mesh, data, faces = build_mesh(np.array([[-1.0, 1.0]] * 3), regions, 0.4, port_cuts=cuts)
    assert set(faces) == {-3, -1, 0, 3}
    assert set(data.metadata["physical_names"]) == {0, 1, 2, 3}
    assert set(data.metadata["boundary_facets"]) == {"pec"}
    for key, tag in ((-1, 2), (-3, 0)):
        assert _area(mesh, faces[key]) == pytest.approx(2 * 0.3**2)
        assert set(data.metadata["element_tags"][mesh.f2t[0, faces[key]]]) == {tag}


def test_substrate_feed_pml_and_remeshing_preserve_both_sheet_sides(tmp_path):
    solver = fem.AntennaSolver3D(frequency=fem.C_0, pml_layers=1)
    solver.add_geometry(
        shape=fem.shapes.Box(bounds=((-0.28, 0.28), (-0.28, 0.28), (-0.04, 0.04))),
        material=BOARD,
    )
    ground, patch = (-0.2, 0.2), (-0.12, 0.12)
    solver.add_geometry(shape=_sheet(ground, ground, position=-0.04), material=PEC)
    solver.add_geometry(shape=_sheet(patch, patch, position=0.04), material=FILM)
    gap = fem.shapes.Box(bounds=((-0.025, 0.025), (-0.025, 0.025), (-0.04, 0.04)))
    solver.add_discrete_port(name="feed", axis="z", gap=gap)

    def check():
        data = solver.mesh_data
        cells = data.metadata["port_gap_cells"]["feed"]
        assert set(data.metadata["element_tags"][cells]) == {1}
        xyz = data.coordinates[data.elements[cells]]
        volume = abs(np.linalg.det(xyz[:, 1:] - xyz[:, :1])).sum() / 6
        assert volume == pytest.approx(0.05**2 * 0.08)
        assert _area(solver._mesh, solver._faces[2]) == pytest.approx(2 * 0.4**2)
        assert _area(solver._mesh, solver._faces[3]) == pytest.approx(2 * 0.24**2)
        assert not np.intersect1d(solver._faces[3], solver._pml_wall).size
        basis, free, sections, _ = solver._prepare(fem.C_0)
        assert sections["feed"].nnz > 0
        assert not np.intersect1d(free, basis.get_dofs(facets=solver._faces[2]).all()).size
        assert np.intersect1d(free, basis.get_dofs(facets=solver._faces[3]).all()).size

    solver.mesh(max_element_size=0.22, element_order=1)
    check()
    result = solver.solve(max_refinements=0, backend="scipy")
    assert 0 < result.accepted_power < 1
    assert np.linalg.norm(result.surface_current) > 0
    loaded = fem.load(result.save(tmp_path / "sheets.h5"))
    np.testing.assert_array_equal(loaded.current_facets, result.current_facets)
    solver._refine_absorber()
    check()
    solver.configure_adaptivity(refinement_backend="gmsh")
    solver._refine_driven(np.ones(len(solver.mesh_data.elements)))
    check()
