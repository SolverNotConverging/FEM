"""TE10 cutoff dispersion in a rectangular waveguide."""
from pathlib import Path

import numpy as np
import fem

OUTPUT_FOLDER = Path(__file__).parent / "outputs" / Path(__file__).stem
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

frequencies = np.linspace(200e6, 400e6, 21)
solver = fem.ModeSolver2D(frequency=frequencies[-1], x_range=1e0, y_range=500e-3)
# The fundamental mode varies smoothly across the rectangular bore.
solver.mesh("Normal")
sweep = solver.sweep(frequencies=frequencies, num_modes=1, direction="forward", max_refinements=2, backend="auto")
sweep.save(OUTPUT_FOLDER / "sweep.h5")
sweep.show()
