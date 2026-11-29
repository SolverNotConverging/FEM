"""Complex Bloch-mode dispersion of the grounded-slab leaky-wave cell."""
from pathlib import Path

import numpy as np
import fem

OUTPUT_FOLDER = Path(__file__).parent / "outputs" / Path(__file__).stem
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

substrate = fem.Material(name="antenna substrate", epsilon=10.2)
frequencies = np.linspace(18e9, 22e9, 25)
solver = fem.PeriodicModeSolver2D(frequency=frequencies[-1], x_range=(0., 10e-3),
                              z_range=(0., 8e-3), polarization="TM", boundary=fem.materials.PEC)
solver.add_rectangle(x_range=(0., 1.27e-3), z_range=(0., 8e-3),
                     name="grounded_dielectric_slab", material=substrate)
solver.add_rectangle(
    x_range=(1.27e-3, 1.32e-3), z_range=(1e-3, 2e-3),
    name="top_pec_perturbation", material=fem.materials.PEC,
)
solver.add_pml(thickness="auto", sigma_max="auto", direction="x+")
# Use smaller triangles near the metal perturbation on the high-index slab.
solver.mesh("Fine")
sweep = solver.sweep(
    frequencies=frequencies,
    num_modes=1,
    neff_guess=0.,
    direction="forward",
    max_refinements=2,
    backend="auto",
)
sweep.save(OUTPUT_FOLDER / "sweep.h5")
sweep.show()
