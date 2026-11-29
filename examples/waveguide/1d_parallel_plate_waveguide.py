"""Parallel-plate 1D modes compared with analytic cutoffs."""

from pathlib import Path

import fem

OUTPUT_FOLDER = Path(__file__).parent / "outputs" / Path(__file__).stem
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

frequency = fem.C_0  # vacuum wavelength = 1 metre
solver = fem.ModeSolver1D(frequency=frequency, x_range=1.0)
# Start with wavelength-based spacing across the uniform plate gap.
solver.mesh("Normal")
modes = solver.solve(num_modes=3, direction="forward", max_refinements=2, backend="auto")
modes.save(OUTPUT_FOLDER / "results.h5")
print("1D effective indices (TEM and TE/TM cutoff pair):", modes.neff)

modes.show()
