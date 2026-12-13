"""Parametric sheet placement and feeds in workbench projects and exported scripts."""

from dataclasses import replace
import runpy

import numpy as np
import pytest

import fem
from fem.gui import project as model
from fem.gui.editors import update_item
from fem.gui.project import (
    Feature,
    Material,
    Parameter,
    Port,
    Profile,
    Project,
    Settings,
    WorkPlane,
)


def _board(axis="z"):
    return Project(
        parameters=(Parameter("shift", "3"), Parameter("gap", "2")),
        materials=(Material("Core", "3"), Material("Film", kind="Impedance", resistance="0.4")),
        planes=(WorkPlane("Plane", axis, "shift - 1"),),
        profiles=(Profile("Outline", "Plane", "Rectangle", ("12", "8", "1", "2"), "Core"),),
        features=(
            Feature("Base", "Sheet", ("1",), "Copper", profile="Outline"),
            Feature("Board", "Extrude", ("1", "gap"), "Core", profile="Outline"),
            Feature("Top", "Sheet", ("0",), "Film", profile="Outline", support="Board"),
        ),
        ports=(
            Port(
                "Feed",
                axis,
                kind="Lumped",
                solid="Base",
                face=axis + "+",
                other="Top",
                aperture=("-1", "1", "0", "2"),
            ),
        ),
        domain=("-40", "40", "-40", "40", "-40", "40"),
        settings=Settings(family="Antenna", size="4"),
    )


def _replay(tmp_path, source):
    script = tmp_path / "board.py"
    script.write_text(source, encoding="utf-8")
    return runpy.run_path(str(script))


def _bounds(axis, transverse, lo, hi):
    i = 2 * "xyz".index(axis)
    return pytest.approx(np.array((*transverse[:i], lo, hi, *transverse[i:])) * 1e-3)


def _area(triangles):
    edges = triangles[:, 1:] - triangles[:, :1]
    return np.linalg.norm(np.cross(edges[:, 0], edges[:, 1]), axis=1).sum() / 2


@pytest.mark.parametrize("axis", "xyz")
def test_sheet_feed_tracks_work_plane_and_support(axis, tmp_path):
    project = _board(axis)
    path = tmp_path / "board.json"
    model.save_project(project, path)
    assert model.load_project(path) == project
    resolved = model.validate(project)
    assert resolved.roots == ("Base", "Board", "Top")
    for name, position in (("Base", 3), ("Top", 5)):
        sheet = resolved.shapes[name]
        assert isinstance(sheet, fem.shapes.Sheet)
        assert sheet.bounds == _bounds(axis, (-5, 7, -2, 6), position, position)
        assert model.port_box(sheet) and model.port_axes(sheet) == axis
        assert not model.boundary_faces(sheet)
    assert resolved.gaps["Feed"] == _bounds(axis, (-1, 1, 0, 2), 3, 5)
    source = model.python_source(project)
    replay = _replay(tmp_path, source)
    assert replay["solids"] == resolved.shapes
    solver = replay["solver"]
    assert [s for s, _ in solver._regions] == list(resolved.shapes.values())
    assert solver._regions[0][1] == fem.materials.copper
    assert solver._regions[2][1].impedance == pytest.approx(0.4)
    edited = source.replace("p_shift = 3.0", "p_shift = -2.0").replace("p_gap = 2.0", "p_gap = 4.0")
    gap = _replay(tmp_path, edited)["solver"]._ports["Feed"].gap
    assert gap.bounds == _bounds(axis, (-1, 1, 0, 2), -2, 2)


@pytest.mark.gmsh
@pytest.mark.parametrize("axis", "xyz")
def test_exported_mesh_preserves_dielectric_and_both_sides_of_each_sheet(axis, tmp_path):
    solver = _replay(tmp_path, model.python_source(_board(axis)))["solver"]
    solver.mesh(max_element_size=4e-3, element_order=1)
    mesh = solver.mesh_data
    tags = mesh.metadata["element_tags"]
    assert set(tags) == {0, 2}
    assert set(tags[mesh.metadata["port_gap_cells"]["Feed"]]) == {2}
    core = mesh.coordinates[mesh.elements[tags == 2]] * 1000
    volume = np.abs(np.linalg.det(core[:, 1:] - core[:, :1])).sum() / 6
    assert volume == pytest.approx(12 * 8 * 2)
    walls = mesh.coordinates[mesh.metadata["boundary_facets"]["sibc"]] * 1000
    for height in (3, 5):
        triangles = walls[np.all(np.isclose(walls[:, :, "xyz".index(axis)], height), axis=1)]
        assert _area(triangles) == pytest.approx(2 * 12 * 8)


@pytest.mark.gmsh
def test_reordering_coplanar_sheets_changes_only_the_overlapping_material(tmp_path):
    p = _board()
    copper = p.features[0]
    pec = Feature("Overlay", "Block", ("6", "8", "0", "1", "2", "shift"), "PEC", placement="Center")
    for features, expected in (
        ((copper, pec), {"sibc": 96, "pec": 96}),
        ((pec, copper), {"sibc": 192}),
    ):
        project = replace(p, features=features, ports=())
        replay = _replay(tmp_path, model.python_source(project))["solver"]
        replay.mesh(max_element_size=4e-3, element_order=1)
        for mesh in (model.build_solver(project).mesh_data, replay.mesh_data):
            areas = {
                key: _area(mesh.coordinates[faces] * 1000)
                for key, faces in mesh.metadata["boundary_facets"].items()
            }
            assert areas == pytest.approx(expected)


@pytest.mark.parametrize(
    "kind,values",
    [
        ("Circle", ("4", "1", "2")),
        ("Polygon", ("0", "0", "8", "0", "8", "3", "4", "3", "4", "5", "0", "5")),
    ],
)
def test_nonrectangular_sheets_use_actual_profile_and_reject_gap_links(kind, values, tmp_path):
    project = _board("y")
    outline = replace(project.profiles[0], kind=kind, values=values)
    project = replace(project, profiles=(outline,))
    with pytest.raises(ValueError, match="rectangular"):
        model.validate(project)
    project = replace(project, ports=(), features=(replace(project.features[0], material="PEC"),))
    resolved = model.validate(project)
    sheet = resolved.shapes["Base"]
    assert sheet.shape == resolved.profiles["Outline"]
    assert not model.port_axes(sheet) and model.port_circle(sheet) is None
    assert _replay(tmp_path, model.python_source(project))["solids"]["Base"] == sheet


@pytest.mark.parametrize("axis", "xyz")
@pytest.mark.parametrize("placement", ["Center", "Corner"])
def test_flat_conducting_block_and_positive_thickness_share_parameters(axis, placement, tmp_path):
    project = _board(axis)
    sizes = ["12", "8"]
    positions = ["1", "2"] if placement == "Center" else ["-5", "-2"]
    sizes.insert("xyz".index(axis), "t")
    positions.insert("xyz".index(axis), "shift-t/2" if placement == "Center" else "shift-t")
    block = Feature("Base", "Block", (*sizes, *positions), "PEC", placement=placement)
    project = replace(project, features=(block, *project.features[1:]))
    scripts = {}
    for value, expected in (("0", fem.shapes.Sheet), ("1", fem.shapes.Box)):
        p = replace(project, parameters=(*project.parameters, Parameter("t", value)))
        resolved = model.validate(p)
        base = resolved.shapes["Base"]
        assert isinstance(base, expected)
        assert base.bounds == _bounds(axis, (-5, 7, -2, 6), 3 - int(value), 3)
        scripts[value] = model.python_source(p)
        assert _replay(tmp_path, scripts[value])["solids"] == resolved.shapes
    assert scripts["0"].replace("p_t = 0.0", "p_t = 1.0") == scripts["1"]


def test_sheet_renames_keep_references_and_materials():
    project = _board()
    before = model.validate(project)
    for group, i in (
        ("planes", 0),
        ("profiles", 0),
        ("parameters", 0),
        ("materials", 1),
        ("features", 0),
        ("features", 1),
        ("features", 2),
    ):
        item = getattr(project, group)[i]
        project = update_item(project, group, i, replace(item, name=item.name + "2"))
    assert project.features[2].material == "Film2"
    assert project.features[2].support == "Board2"
    assert project.features[2].profile == "Outline2"
    after = model.validate(project)
    assert after.shapes["Top2"] == before.shapes["Top"]
    assert after.gaps == before.gaps


@pytest.mark.parametrize("kind", ["Translate", "Rotate", "Subtract", "Intersect", "Unite"])
def test_sheet_rejects_solid_operations(kind):
    project = _board()
    values = {"Translate": ("0", "0", "1"), "Rotate": ("30",)}.get(kind, ())
    inputs = ("Base",) if values else ("Board", "Base")
    operation = Feature("Invalid", kind, values, "PEC", inputs)
    with pytest.raises(ValueError, match="cannot use sheet"):
        model.validate(replace(project, features=(*project.features, operation)))


def test_invalid_materials_dimensions_ports_and_overrides():
    project = _board()
    base, board, top = project.features
    with pytest.raises(ValueError, match="PEC, Copper"):
        model.validate(replace(project, features=(replace(base, material="Core"), board, top)))
    assert isinstance(
        model.validate(replace(project, settings=Settings())).shapes["Base"], fem.shapes.Sheet
    )
    for material, sizes in (("Vacuum", ("1", "1", "0")), ("PEC", ("0", "0", "1"))):
        block = Feature("Flat", "Block", (*sizes, "0", "0", "0"), material, placement="Center")
        with pytest.raises(ValueError, match="positive"):
            model.validate(replace(project, features=(block,)))
    with pytest.raises(ValueError, match="normal"):
        model.validate(replace(project, ports=(replace(project.ports[0], axis="x", face="x+"),)))
    with pytest.raises(ValueError, match="lumped"):
        model.validate(replace(project, ports=(Port("Wrong", "z", solid="Base", face="z+"),)))
    with pytest.raises(ValueError, match="directly"):
        model.validate(replace(project, boundaries=(model.Boundary("Wall", "Base", "z+", "Film"),)))
