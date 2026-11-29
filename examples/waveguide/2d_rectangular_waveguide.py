"""Second-order rectangular waveguide modes compared with the analytic TE10 cutoff."""

from pathlib import Path

import numpy as np
import fem

OUTPUT_FOLDER = Path(__file__).parent / "outputs" / Path(__file__).stem
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

frequency = fem.C_0
expected = np.sqrt(.75)
solver = fem.ModeSolver2D(frequency=frequency, x_range=1.0, y_range=0.5)
# The fundamental mode varies smoothly across the rectangular bore.
solver.mesh("Normal")
modes = solver.solve(num_modes=1, direction="forward", max_refinements=2, backend="auto")
modes.save(OUTPUT_FOLDER / "results.h5")
print("2D TE10 effective index:", modes[0].neff)
print("Analytic TE10 effective index:", expected)
modes.show()
