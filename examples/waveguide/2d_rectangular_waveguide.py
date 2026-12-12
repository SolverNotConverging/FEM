"""Continue a TE10 mode from a saved reference to a second frequency."""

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
seed = solver.solve(frequency=.9*frequency, num_modes=1, tracking=True,
                    direction="forward", max_refinements=0, backend="auto")
seed.save(OUTPUT_FOLDER / "reference.h5")
reference = fem.load(OUTPUT_FOLDER / "reference.h5")
modes = solver.solve(num_modes=1, direction="forward", reference=reference,
                     max_refinements=2, backend="auto")
modes.save(OUTPUT_FOLDER / "results.h5")
mode = modes.by_id(seed[0].mode_id)
print(f"TE10 branch {mode.mode_id}   squared overlap {mode.tracking.overlap:.6f}")
print(f"Effective index {mode.neff:.8g}   analytic {expected:.8g}")
modes.show()
