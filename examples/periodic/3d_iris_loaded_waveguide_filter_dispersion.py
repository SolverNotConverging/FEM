"""Complex Bloch-mode dispersion of a periodic iris-loaded WR-90 cell."""
from pathlib import Path

import numpy as np
import fem

OUTPUT_FOLDER = Path(__file__).parent / "outputs" / Path(__file__).stem
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

frequencies = np.linspace(11e9, 13e9, 5)
solver = fem.PeriodicModeSolver3D(frequency=frequencies[-1], x_range=(0., 22.86e-3),
    y_range=(0., 10.16e-3), z_range=(0., 8e-3), boundary=fem.materials.PEC)
solver.add_box(
    x_range=(0., 4e-3), y_range=(0., 10.16e-3), z_range=(3.6e-3, 4.4e-3),
    name="left_iris", material=fem.materials.PEC,
)
solver.add_box(
    x_range=(18.86e-3, 22.86e-3), y_range=(0., 10.16e-3), z_range=(3.6e-3, 4.4e-3),
    name="right_iris", material=fem.materials.PEC,
)
# Use smaller tetrahedra near the iris edges where the field varies rapidly.
solver.mesh("Fine")
sweep = solver.sweep(
    frequencies=frequencies,
    num_modes=2,
    neff_guess=0.7,
    direction="forward",
    eigensolver_tolerance=1e-8,
    max_refinements=2,
    backend="auto",
)
sweep.save(OUTPUT_FOLDER / "sweep.h5")
sweep.show()
