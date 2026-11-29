"""Uniform 2D periodic cell with the analytic TEM effective index."""

from pathlib import Path

import fem

OUTPUT_FOLDER = Path(__file__).parent / "outputs" / Path(__file__).stem
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

dielectric = fem.Material(name="uniform dielectric", epsilon=2.25)
solver = fem.PeriodicModeSolver2D(
    frequency=10e9, x_range=20e-3, polarization="TM", z_range=5e-3,
    background_material=dielectric,
)
# The TEM field is uniform across this homogeneous cell.
solver.mesh("Coarse")
modes = solver.solve(num_modes=1, neff_guess=1.5, direction="forward", max_refinements=2, backend="auto")
modes.save(OUTPUT_FOLDER / "results.h5")
print("2D TEM effective index (exact 1.5):", modes[0].neff)

modes.show()
