"""Cross-family checks for the 1.0 material-first public contract."""

from __future__ import annotations

import inspect

import pytest

from fem.common import Material, SurfaceImpedance, materials, shapes
from fem.common.errors import BackendCapabilityError, ConfigurationError, GeometryError


def test_materials_are_named_reusable_values_with_exp_plus_iwt_loss_sign() -> None:
    dielectric = Material(name="lossy dielectric", epsilon=2.5 - 0.03j, mu=1.0)

    assert dielectric.is_passive
    assert not Material(name="active", epsilon=2.5 + 0.03j).is_passive
    assert materials.vacuum.name == "vacuum"
    assert materials.air.is_passive
    assert materials.copper.at_frequency(frequency=10e9).real > 0.0
    assert materials.copper.at_frequency(frequency=10e9).imag > 0.0
    assert SurfaceImpedance(impedance=1.0 + 1.0j).at_frequency(frequency=10e9) == 1.0 + 1.0j

    with pytest.raises(ConfigurationError):
        Material(name="", epsilon=1.0)
    with pytest.raises(BackendCapabilityError, match="off-diagonal"):
        materials.bulk_values(
            Material(name="tensor", epsilon=((2.0, 0.1), (0.1, 2.0))),
            dimension=2,
        )


def test_shared_shapes_support_boolean_and_transformed_geometry() -> None:
    disk = shapes.Circle(center=(0.0, 0.0), radius=1.0)
    aperture = shapes.Rectangle(bounds=((-0.25, 0.25), (-2.0, 2.0)))
    split_disk = shapes.Difference(shape=disk, tool=aperture)
    moved = split_disk.translated(offset=(2.0, 0.0)).rotated(
        angle=90.0,
        center=(2.0, 0.0),
    )

    assert split_disk.contains(0.75, 0.0)
    assert not split_disk.contains(0.0, 0.0)
    assert moved.contains(2.0, 0.75)
    assert shapes.Annulus(center=(0.0, 0.0), inner_radius=0.5, outer_radius=1.0).contains(0.75, 0.0)
    assert shapes.Ellipsoid(center=(0.0, 0.0, 0.0), radii=(1.0, 2.0, 3.0)).dimension == 3

    with pytest.raises(GeometryError):
        shapes.Polygon(points=((0.0, 0.0), (1.0, 0.0), (2.0, 0.0)))


def test_nested_transforms_visit_the_base_bounds_only_once():
    visits = 0

    class CountedSphere(shapes.Sphere):
        @property
        def bounds(self):
            nonlocal visits
            visits += 1
            return super().bounds

    sphere = CountedSphere(center=(0, 0, 0), radius=1)
    shape = sphere.translated(offset=(0, 0, 5))
    shape = shapes.Union(shapes=(shape, shapes.Sphere(center=(0, 0, 6), radius=1)))
    for _ in range(5):
        shape = shape.rotated(angle=90)
    visits = 0
    assert shape.dimension == 3
    assert visits == 0
    assert shape.bounds == pytest.approx((-1, 1, -1, 1, 4, 7))
    assert visits == 1


def test_chained_rotations_bound_the_original_corners():
    box = shapes.Box(bounds=((-24, 24), (-17, 17), (0, 20)))
    turned = box.rotated(angle=45, center=(3, 4, 5))
    shifted = turned.translated(offset=(10, 4, 1))
    restored = shifted.rotated(angle=-45, center=(13, 8, 6))
    assert restored.bounds == pytest.approx((-14, 34, -13, 21, 1, 21))


@pytest.mark.gmsh
@pytest.mark.parametrize(
    "shape",
    (
        shapes.Ellipse(center=(0.5, 0.5), radii=(0.25, 0.15)),
        shapes.RoundedRectangle(bounds=((0.2, 0.8), (0.2, 0.8)), radius=0.1),
        shapes.Difference(
            shape=shapes.Circle(center=(0.5, 0.5), radius=0.3),
            tool=shapes.Circle(center=(0.5, 0.5), radius=0.12),
        ),
    ),
)
def test_shared_extended_shapes_mesh_in_fem(shape) -> None:
    from fem.waveguide import ModeSolver2D

    solver = ModeSolver2D(frequency=299_792_458.0, x_range=1.0, y_range=1.0)
    solver.add_geometry(
        shape=shape,
        material=Material(name="inclusion", epsilon=2.25),
    )
    mesh = solver.mesh(max_element_size=0.25, material_aware=False)
    assert mesh.elements.size > 0


@pytest.mark.parametrize(
    ("package", "solver_name"),
    (
        ("fem.waveguide", "ModeSolver1D"),
        ("fem.waveguide", "ModeSolver2D"),
        ("fem.periodic", "PeriodicModeSolver2D"),
        ("fem.periodic", "PeriodicModeSolver3D"),
        ("fem.scattering", "ScatteringSolver2D"),
        ("fem.electrostatics", "ElectrostaticSolver"),
    ),
)
def test_public_solver_configuration_is_keyword_only(package: str, solver_name: str) -> None:
    module = __import__(package, fromlist=(solver_name,))
    signature = inspect.signature(getattr(module, solver_name))
    assert all(
        parameter.kind is not inspect.Parameter.POSITIONAL_OR_KEYWORD
        for parameter in signature.parameters.values()
    )


def test_clean_break_removes_obsolete_solver_workflows() -> None:
    solver_types = []
    for package, names in {
        "fem.waveguide": ("ModeSolver1D", "ModeSolver2D"),
        "fem.periodic": ("PeriodicModeSolver2D", "PeriodicModeSolver3D"),
        "fem.scattering": ("ScatteringSolver2D", "ScatteringSolver3D"),
        "fem.electrostatics": ("ElectrostaticSolver",),
    }.items():
        module = __import__(package, fromlist=names)
        solver_types.extend(getattr(module, name) for name in names)

    obsolete = ("add_pec", "add_pmc", "add_object", "add_region", "run", "visualize_with_gui")
    for solver_type in solver_types:
        assert not any(hasattr(solver_type, name) for name in obsolete)


def test_top_level_exports_every_shared_tool_once():
    import importlib

    import fem
    import fem.common

    for name in ("Material", "GoodConductor", "SurfaceImpedance", "materials", "shapes",
                 "EPSILON_0", "MU_0", "C_0", "FEMError", "load", "show", "plot_dispersion",
                 "SolveInfo", "refresh_capabilities"):
        assert name in fem.__all__
    for name in ("Material", "materials", "shapes", "C_0"):
        assert getattr(fem, name) is getattr(fem.common, name)
    # One public name per concept: families do not re-export shared tools.
    for family in ("fem.electrostatics", "fem.periodic", "fem.waveguide", "fem.scattering"):
        module = importlib.import_module(family)
        assert not {"Material", "materials", "shapes", "load_result", "C_0"} & set(module.__all__)


def test_every_solver_shares_one_workflow():
    import fem

    solvers = (fem.ElectrostaticSolver, fem.ModeSolver1D, fem.ModeSolver2D, fem.PeriodicModeSolver2D,
               fem.PeriodicModeSolver3D, fem.ScatteringSolver2D, fem.ScatteringSolver3D, fem.AntennaSolver3D)
    for solver in solvers:
        for name in ("mesh", "solve", "show"):
            assert hasattr(solver, name), (solver.__name__, name)
        mesh = inspect.signature(solver.mesh).parameters
        assert mesh["element_order"].default == 2
        assert mesh["geometry_order"].default == 2
        assert mesh["quadrature_order"].default == 5
        solve = inspect.signature(solver.solve).parameters
        assert "backend" in solve
        driven = solver in (fem.ScatteringSolver2D, fem.ScatteringSolver3D, fem.AntennaSolver3D)
        assert solve["max_refinements"].default == (8 if driven else 2)
        if solver is fem.AntennaSolver3D:
            assert solve["adaptive_tolerance"].default is None
        else:
            assert solve["adaptive_tolerance"].default == (.02 if driven else .05)
    results = (fem.ElectrostaticResult, fem.ModeSet, fem.PeriodicModeSet, fem.PeriodicSweepResult,
               fem.ScatteringResult, fem.AntennaResult, fem.AntennaSweep)
    for result in results:
        for name in ("plot", "show", "save", "solve_info"):
            assert hasattr(result, name), (result.__name__, name)
