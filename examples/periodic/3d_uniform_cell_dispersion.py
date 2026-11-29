"""TE10 dispersion in a uniform 3D periodic dielectric cell."""
from pathlib import Path

import numpy as np
import fem

OUTPUT_FOLDER = Path(__file__).parent / "outputs" / Path(__file__).stem
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

dielectric = fem.Material(name="uniform dielectric", epsilon=2.25)
frequencies = np.linspace(8e9, 12e9, 7)
solver = fem.PeriodicModeSolver3D(frequency=frequencies[-1], x_range=20e-3, y_range=10e-3,
    z_range=5e-3, background_material=dielectric)
# Sample the transverse variation of TE10 in the filled guide.
solver.mesh("Normal")
sweep = solver.sweep(
    frequencies=frequencies,
    num_modes=1,
    neff_guess=1.3,
    direction="forward",
    eigensolver_tolerance=1e-8,
    max_refinements=2,
    backend="auto",
)
sweep.save(OUTPUT_FOLDER / "sweep.h5")
sweep.show()
