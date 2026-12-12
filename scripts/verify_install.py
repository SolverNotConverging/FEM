"""Smoke-test an installed wheel from outside the checkout."""

from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def main():
    checkout = Path(__file__).resolve().parents[1]
    import fem

    assert not Path(fem.__file__).resolve().is_relative_to(checkout), fem.__file__
    assert fem.__version__ == version("electromagnetics-fem")
    for name in ("common", "mesh", "adaptivity", "eigenfrequency", "electrostatics", "waveguide", "periodic", "scattering", "antenna"):
        import_module(f"fem.{name}")

    with TemporaryDirectory() as directory:
        for case in _cases(fem):
            name = type(case).__name__
            archive = case.save(Path(directory) / "batch" / (name + ".h5"))
            stored = fem.load(archive)
            assert type(stored) is type(case)
            info = case.solve_info
            assert isinstance(info, fem.SolveInfo)
            assert info["backend"] == "cpu"
            loaded = stored.solve_info
            for key in ("method", "methods", "eigensolver", "factorizer", "selection_reason",
                        "backend", "device", "precision", "quadrature_order", "ndofs", "solve_seconds"):
                assert loaded.get(key) == info.get(key), (name, key)
            if isinstance(case, fem.ElectrostaticResult):
                np.testing.assert_array_equal(case.potential, stored.potential)
            print(f"{name} passed solve, save and reload")


def _cases(fem):
    """Keep the installed-package check small and independent of optional extras."""
    solver = fem.ElectrostaticSolver(dim=1, x_range=1.0, outer_potential=None)
    solver.set_potential(geometry="left", potential=0.0)
    solver.set_potential(geometry="right", potential=1.0)
    solver.mesh(max_element_size=0.2)
    result = solver.solve(max_refinements=0, backend="scipy")
    assert result.solve_info["method"] == "scipy-direct"
    np.testing.assert_allclose(result.potential, result.coordinates[:, 0], atol=1e-12)
    yield result

    cavity = fem.EigenfrequencySolver2D(x_range=1, z_range=1, polarization="TE")
    cavity.mesh(max_element_size=0.2, element_order=2)
    modes = cavity.solve(num_modes=1, backend="scipy")
    np.testing.assert_allclose(modes[0].frequency, fem.C_0 / np.sqrt(2), rtol=0.01)
    yield modes

    guide = fem.ModeSolver1D(frequency=fem.C_0, x_range=1)
    guide.mesh(resolution=36)
    yield guide.solve(max_refinements=0, num_modes=1, neff_guess=.86, backend="scipy")

    cell = fem.PeriodicModeSolver2D(frequency=fem.C_0, x_range=1, z_range=.5, polarization="TE")
    cell.mesh(max_element_size=.25, element_order=1)
    yield cell.solve(num_modes=1, neff_guess=.86, max_refinements=0, backend="scipy")

    target = fem.ScatteringSolver2D(
        frequency=fem.C_0, x_range=(-1, 1), y_range=(-1, 1), pml_layers=2
    )
    target.add_geometry(
        shape=fem.shapes.Circle(center=(0, 0), radius=.2), material=fem.Material(epsilon=4)
    )
    target.mesh(max_element_size=.12, element_order=1)
    yield target.solve(max_refinements=0, backend="scipy")

    # A short closed guide keeps the free 3D system below 200 unknowns on
    # the reference mesh while exercising two independent excitations.
    u, v = (-.36, .36), (-.15, .15)
    antenna = fem.AntennaSolver3D(
        frequency=fem.C_0, x_range=(-1, 1), y_range=(-.85, .85), z_range=(-.95, .95), pml_layers=2
    )
    outer = fem.shapes.Box(bounds=((-0.45, 0.45), (-0.27, 0.27), (-0.37, 0.37)))
    bore = fem.shapes.Box(bounds=(u, v, (-.275, .275)))
    antenna.add_geometry(shape=fem.shapes.Difference(shape=outer, tool=bore), material=fem.materials.PEC)
    for name, z in [("left", -.275), ("right", .275)]:
        antenna.add_waveguide_port(
            name=name, axis="z", position=z, cross_section=fem.shapes.Rectangle(bounds=(u, v)),
            num_modes=3,
        )
    antenna.mesh(max_element_size=.18, element_order=1)
    yield antenna.solve(max_refinements=0, backend="scipy")


if __name__ == "__main__":
    main()
