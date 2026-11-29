"""TEM and TE/TM cutoff dispersion of a parallel-plate guide."""
from pathlib import Path

import numpy as np
import fem

OUTPUT_FOLDER = Path(__file__).parent / "outputs" / Path(__file__).stem
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

frequencies = np.linspace(200e6, 400e6, 21)
solver = fem.ModeSolver1D(frequency=frequencies[-1], x_range=1e0)
# Start with wavelength-based spacing across the uniform plate gap.
solver.mesh("Normal")
sweep = solver.sweep(frequencies=frequencies, num_modes=3, direction="forward", max_refinements=2, backend="auto")
sweep.save(OUTPUT_FOLDER / "sweep.h5")
sweep.show()
