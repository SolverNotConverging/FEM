"""Uniform 3D periodic cell compared with the analytic TE10 effective index."""

from pathlib import Path

import numpy as np
import fem

OUTPUT_FOLDER = Path(__file__).parent / "outputs" / Path(__file__).stem
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

dielectric = fem.Material(name="uniform dielectric", epsilon=2.25)
solver = fem.PeriodicModeSolver3D(
    frequency=10e9, x_range=20e-3, y_range=10e-3, z_range=5e-3,
    background_material=dielectric,
)
# Sample the transverse variation of TE10 in the filled guide.
solver.mesh("Normal")
# Track the effective index of the TE10 branch on successive meshes.
solver.configure_goal_convergence(lambda case: case.neff, relative_tolerance=0.001)
modes = solver.solve(num_modes=1, neff_guess=1.3, direction="forward", max_refinements=2, backend="auto")
modes.save(OUTPUT_FOLDER / "results.h5")
expected = np.sqrt(2.25 - (np.pi / (.02 * solver.k0))**2)
print("3D TE10 effective index:", modes[0].neff)
print("Analytic TE10 effective index:", expected)
modes.show()
