"""Automatic antenna clearance and PML placement, including translated structures."""

import numpy as np
import pytest

import fem


RANGES = dict(x_range=(-2, 1), y_range=(-1, 2), z_range=(-3, 3))


def _expand(bounds, margin):
    return tuple((np.asarray(bounds).reshape(3, 2) + [-margin, margin]).ravel())


def test_empty_and_translated_antenna_have_live_read_only_bounds():
    solver = fem.AntennaSolver3D(frequency=fem.C_0)
    assert solver.pml_distance == pytest.approx(0.25)
    assert solver.domain_bounds == pytest.approx((-7 / 12, 7 / 12) * 3)
    assert solver.physical_bounds == pytest.approx((-0.25, 0.25) * 3)
    assert solver.nf2ff_bounds == pytest.approx((-0.125, 0.125) * 3)

    box = fem.shapes.Box(bounds=(4, 5, -9, -8, 3, 4))
    solver.add_geometry(shape=box, material=fem.materials.PEC)
    assert solver.domain_bounds == pytest.approx(_expand(box.bounds, 7 / 12))
    assert solver.physical_bounds == pytest.approx(_expand(box.bounds, 0.25))
    assert solver.nf2ff_bounds == pytest.approx(_expand(box.bounds, 0.125))

    solver.add_geometry(shape=box.translated(offset=(1, 0, 0)), material=fem.materials.vacuum)
    solver.add_waveguide_port(
        name="plane",
        axis="x",
        position=7,
        cross_section=fem.shapes.Rectangle(bounds=(-9, -6, 3, 4)),
    )
    solver.add_discrete_port(name="gap", axis="z", gap=fem.shapes.Box(bounds=(5, 6, -8, -7, 4, 5)))
    envelope = (4, 7, -9, -6, 3, 5)
    assert solver.physical_bounds == pytest.approx(_expand(envelope, 0.25))
    assert solver.nf2ff_bounds == pytest.approx(_expand(envelope, 0.125))
    assert solver.mesh_data is None
    for name in ("domain_bounds", "physical_bounds", "nf2ff_bounds", "pml_distance"):
        with pytest.raises(AttributeError):
            setattr(solver, name, 0)


@pytest.mark.parametrize("before", [True, False])
@pytest.mark.parametrize("thickness, expected", [("auto", 1 / 3), (0.9, 0.9)])
def test_explicit_absorber_expands_outwards_in_either_order(before, thickness, expected):
    solver = fem.AntennaSolver3D(frequency=2 * fem.C_0, domain_frequency=fem.C_0)
    assert solver.wavelength == pytest.approx(0.5)
    assert solver.domain_bounds == pytest.approx((-7 / 12, 7 / 12) * 3)
    box = fem.shapes.Box(bounds=(3, 4, 6, 7, 12, 13))
    if before:
        solver.add_pml(thickness=thickness)
    solver.add_geometry(shape=box, material=fem.materials.PEC)
    if not before:
        solver.add_pml(thickness=thickness)
    solver.add_nf2ff(distance="auto")
    assert solver.domain_bounds == pytest.approx(_expand(box.bounds, 0.25 + expected))
    assert solver.physical_bounds == pytest.approx(_expand(box.bounds, 0.25))
    assert solver.nf2ff_bounds == pytest.approx(_expand(box.bounds, 0.125))
    with pytest.raises(fem.GeometryError, match="already covers"):
        solver.add_pml(thickness=0.05)


@pytest.mark.parametrize("distance", [0.002, 0.25, 2.0])
def test_user_clearance_surrounds_all_geometry_including_vacuum(distance):
    solver = fem.AntennaSolver3D(frequency=fem.C_0, pml_distance=distance, pml_thickness=0.15)
    box = fem.shapes.Box(bounds=(2, 3, 5, 6, 7, 8))
    solver.add_geometry(shape=box, material=fem.materials.vacuum)
    assert solver.pml_distance == distance
    assert solver.physical_bounds == pytest.approx(_expand(box.bounds, distance))
    assert solver.domain_bounds == pytest.approx(_expand(box.bounds, distance + 0.15))
    assert solver.nf2ff_bounds == pytest.approx(
        _expand(box.bounds, distance - min(0.3, distance / 2))
    )


def test_fixed_ranges_and_partial_pml_preserve_existing_behaviour():
    solver = fem.AntennaSolver3D(frequency=fem.C_0, **RANGES)
    assert solver.pml_distance is None
    outer = (-2, 1, -1, 2, -3, 3)
    assert solver.domain_bounds == outer
    assert solver.physical_bounds == pytest.approx(_expand(outer, -1 / 3))
    solver.add_pml(thickness=0.4, direction="x+")
    assert solver.domain_bounds == outer
    assert solver.physical_bounds == pytest.approx((-2, 0.6, -1, 2, -3, 3))
    with pytest.raises(fem.GeometryError, match="inside the box"):
        solver.add_geometry(
            shape=fem.shapes.Box(bounds=(0.4, 0.7, 0, 1, 0, 1)), material=fem.materials.PEC
        )


@pytest.mark.parametrize(
    "options",
    [
        {"x_range": 1},
        {"x_range": 1, "y_range": 1},
        {**RANGES, "domain_frequency": 1e9},
        {**RANGES, "pml_distance": 0.01},
        {"domain_frequency": 0},
        {"pml_distance": False},
        {"pml_distance": -1},
        {"pml_distance": float("inf")},
    ],
)
def test_invalid_domain_configuration(options):
    with pytest.raises(fem.ConfigurationError):
        fem.AntennaSolver3D(frequency=fem.C_0, **options)


def test_automatic_box_requires_all_sides_and_keeps_manually_positioned_monitor():
    solver = fem.AntennaSolver3D(frequency=fem.C_0)
    with pytest.raises(fem.ConfigurationError, match="all six sides"):
        solver.add_pml(direction="x")
    solver.add_nf2ff(x_range=(-0.2, 0.2), y_range=(-0.2, 0.2), z_range=(-0.2, 0.2))
    solver.add_geometry(shape=fem.shapes.Box(bounds=((-0.1, 0.1),) * 3), material=fem.materials.PEC)
    before = solver.domain_bounds
    with pytest.raises(fem.GeometryError, match="NF2FF"):
        solver.add_geometry(
            shape=fem.shapes.Box(bounds=((1.0, 1.1),) * 3), material=fem.materials.PEC
        )
    assert solver.domain_bounds == before
    assert solver.nf2ff_bounds == pytest.approx((-0.2, 0.2) * 3)
    solver.add_nf2ff(distance="auto")
    assert solver.nf2ff_bounds == pytest.approx((-0.225, 0.225) * 3)


@pytest.mark.gmsh
def test_meshed_bounds_and_far_field_on_an_auto_sized_guide(tmp_path):
    solver = fem.AntennaSolver3D(
        frequency=1.1 * fem.C_0, domain_frequency=fem.C_0, pml_distance=0.18, pml_layers=2
    )
    u, v = (-0.36, 0.36), (-0.15, 0.15)
    outer = fem.shapes.Box(bounds=((-0.45, 0.45), (-0.27, 0.27), (1.63, 2.37)))
    bore = fem.shapes.Box(bounds=(u, v, (1.725, 2.275)))
    solver.add_geometry(
        shape=fem.shapes.Difference(shape=outer, tool=bore), material=fem.materials.PEC
    )
    for name, z in (("in", 1.725), ("out", 2.275)):
        solver.add_waveguide_port(
            name=name,
            axis="z",
            position=z,
            cross_section=fem.shapes.Rectangle(bounds=(u, v)),
            amplitude=float(name == "in"),
        )
    mesh = solver.mesh(wavelength_elements=5, element_order=1)
    assert mesh.info["size"] == pytest.approx(solver.wavelength / 5)
    assert mesh.info["pml_thickness"] == pytest.approx(1 / 3)
    assert mesh.info["pml_distance"] == pytest.approx(0.18)
    assert len(mesh.info["pml_profiles"]) == 6
    for xyz, expected in (
        (mesh.nodes, solver.physical_bounds),
        (solver._mesh.p.T, solver.domain_bounds),
    ):
        measured = np.column_stack((xyz.min(axis=0), xyz.max(axis=0))).ravel()
        assert measured == pytest.approx(expected)
    result = solver.solve(backend="scipy", max_refinements=0)
    assert abs(result.s_parameters[1, 0]) > 0.95
    loaded = fem.load(result.save(tmp_path / "auto.h5"))
    for key in ("domain_bounds", "physical_bounds", "nf2ff_bounds"):
        assert loaded.mesh_data.info[key] == pytest.approx(getattr(solver, key))
    assert loaded.radiated_power == pytest.approx(0.0, abs=1e-10)
