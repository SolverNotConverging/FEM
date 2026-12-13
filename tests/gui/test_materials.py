"""Workbench materials, solver capabilities and portable Python projects."""

from dataclasses import asdict, replace
import json
import runpy

import pytest

import fem
from fem.gui import project as model
from fem.gui.project import Boundary, Feature, Material, Parameter, Port, Profile, WorkPlane


def _board():
    return replace(
        model.antenna_project(),
        parameters=(Parameter("factor", "2"),),
        materials=(
            Material("Core", epsilon="2+factor", mu="factor/2", loss_tangent="0.04/factor"),
            Material("Alloy", kind="Conductor", conductivity="factor*1e6", mu="1+factor"),
        ),
        planes=(WorkPlane("Plane", "z", "0"),),
        profiles=(Profile("Pad", "Plane", "Rectangle", ("12", "8", "0", "0"), "Core"),),
        features=(
            Feature("Ground", "Sheet", ("0",), "Alloy", profile="Pad"),
            Feature("Board", "Extrude", ("0", "2"), "Core", profile="Pad"),
            Feature("Top", "Block", ("12", "8", "1", "-6", "-4", "2"), "Gold", placement="Corner"),
        ),
        boundaries=(
            Boundary("Finish", "Top", "z+", "Alloy"),
            Boundary("Edge", "Top", "y+", "Zinc"),
        ),
        ports=(
            Port(
                "Feed",
                "z",
                kind="Lumped",
                solid="Ground",
                face="z+",
                other="Top",
                aperture=("-1", "1", "-1", "1"),
            ),
        ),
    )


def _replay(tmp_path, source):
    script = tmp_path / "study.py"
    script.write_text(source, encoding="utf-8")
    return runpy.run_path(str(script))["solver"]


def test_metal_presets_use_public_fem_values_and_export_as_conductors(tmp_path):
    metals = {
        name.capitalize(): value
        for name in fem.materials.__all__
        if isinstance(value := getattr(fem.materials, name), fem.materials.GoodConductor)
    }
    p = model.Project()
    assert set(metals) == set(model.impedance_material_names(p))
    assert set(metals) <= set(model.material_names(p))
    assert all(model.material_preset(key) is value for key, value in metals.items())
    assert model.material_preset("My alloy") is None
    assert "PMC" not in model.material_names(p)
    blocks = tuple(
        Feature(name, "Block", ("4", "4", "0", str(i * 5), "0", "0"), name, placement="Center")
        for i, name in enumerate(metals)
    )
    solver = _replay(tmp_path, model.python_source(replace(p, features=blocks, ports=())))
    assert [material for _, material in solver._regions] == list(metals.values())
    assert all(isinstance(shape, fem.shapes.Sheet) for shape, _ in solver._regions)


@pytest.mark.gmsh
def test_material_expressions_replay_on_sheets_faces_and_bulk_media(tmp_path):
    p = _board()
    path = tmp_path / "materials.json"
    model.save_project(p, path)
    assert model.load_project(path) == p
    assert "Alloy" in model.impedance_material_names(p)
    source = model.python_source(p)
    direct = model.build_solver(p)
    replay = _replay(tmp_path, source)
    assert direct._regions == replay._regions
    assert direct._face_impedances == replay._face_impedances
    assert direct._ports["Feed"].gap.bounds[-2:] == (0, 0.002)
    for solver, factor in (
        (direct, 2),
        (_replay(tmp_path, source.replace("p_factor = 2.0", "p_factor = 4.0")), 4),
    ):
        sheet, core, metal = [material for _, material in solver._regions]
        assert metal is fem.materials.gold
        assert sheet == fem.materials.GoodConductor(
            name="Alloy", conductivity=factor * 1e6, mu=1 + factor
        )
        assert solver._face_impedances[3] == {"z+": sheet, "y+": fem.materials.zinc}
        assert sheet.at_frequency(frequency=4e9) == pytest.approx(
            2 * sheet.at_frequency(frequency=1e9)
        )
        assert core.epsilon == pytest.approx((2 + factor) * (1 - 1j * 0.04 / factor))
        assert core.is_passive and core.mu == factor / 2


@pytest.mark.parametrize("name", ["Gold", "Copper", "Alloy", "Film"])
def test_default_project_accepts_finite_conductors_on_solids(name):
    p = model.Project(
        materials=(Material("Alloy", kind="Conductor"), Material("Film", kind="Impedance")),
        features=(
            Feature("Plate", "Block", ("8", "5", "1", "0", "0", "0"), name, placement="Center"),
        ),
    )
    assert name in model.material_names(p)
    assert name in model.impedance_material_names(p)
    assert model.validate(p).roots == ("Plate",)


@pytest.mark.parametrize(
    "material, message",
    [
        (Material("Bad", loss_tangent="-1"), "loss tangent"),
        (Material("Bad", mu="0"), "permeability"),
        (Material("Bad", kind="Conductor", conductivity="0"), "conductivity"),
        (Material("Bad", kind="Conductor", mu="-0.1"), "permeability"),
        (Material("Gold", "2"), "reserved"),
    ],
)
def test_invalid_materials(material, message):
    p = model.antenna_project()
    with pytest.raises(ValueError, match=message):
        model.validate(replace(p, materials=(*p.materials, material)))


def test_legacy_custom_metal_names_remain_linked_and_distinct_from_presets(tmp_path):
    p = _board()
    ground, board, top = p.features
    legacy = replace(
        p,
        materials=(
            Material("Gold", "3.3"),
            Material("Gold (custom)", "5"),
            Material("Silver", kind="Impedance", resistance="0.75"),
        ),
        profiles=(replace(p.profiles[0], material="Gold"),),
        features=(
            replace(ground, material="Silver"),
            replace(board, material="Gold"),
            replace(top, material="PEC"),
        ),
        boundaries=(replace(p.boundaries[0], material="Silver"),),
    )
    data = {"schema": "fem-project-1", **asdict(legacy)}
    for row in data["materials"]:
        for key in ("conductivity", "mu", "loss_tangent"):
            del row[key]
    path = tmp_path / "old.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    loaded = model.load_project(path)
    assert loaded.profiles[0].material == loaded.features[1].material == "Gold (custom 2)"
    assert loaded.features[0].material == loaded.boundaries[0].material == "Silver (custom)"
    assert loaded.materials[1] == legacy.materials[1]
    assert loaded.features[1].material not in model.conductor_names(loaded)
    assert "Gold" in model.conductor_names(loaded)
    replay = _replay(tmp_path, model.python_source(loaded))
    assert replay._regions[0][1].impedance == 0.75
    assert replay._regions[1][1].epsilon == 3.3
    assert replay._face_impedances[3]["z+"].impedance == 0.75
    model.save_project(loaded, path)
    assert model.load_project(path) == loaded
