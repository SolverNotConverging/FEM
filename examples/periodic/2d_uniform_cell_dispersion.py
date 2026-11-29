"""TEM dispersion in a uniform 2D periodic dielectric cell."""
from pathlib import Path

import numpy as np
import fem

OUTPUT_FOLDER = Path(__file__).parent / "outputs" / Path(__file__).stem
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

dielectric = fem.Material(name="uniform dielectric", epsilon=2.25)
frequencies = np.linspace(8e9, 12e9, 11)
solver = fem.PeriodicModeSolver2D(frequency=frequencies[-1], x_range=20e-3, z_range=5e-3,
    background_material=dielectric, polarization="TM")
# The TEM field is uniform across this homogeneous cell.
solver.mesh("Coarse")
sweep = solver.sweep(
    frequencies=frequencies,
    num_modes=1,
    neff_guess=1.5,
    direction="forward",
    max_refinements=2,
    backend="auto",
)
sweep.save(OUTPUT_FOLDER / "sweep.h5")
sweep.show()
