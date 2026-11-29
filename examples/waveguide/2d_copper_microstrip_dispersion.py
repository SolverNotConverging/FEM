"""Complex dispersion of a copper microstrip with surface impedance."""
from pathlib import Path

import numpy as np
import fem

OUTPUT_FOLDER = Path(__file__).parent / "outputs" / Path(__file__).stem
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

substrate = fem.Material(name="microwave laminate", epsilon=3.55 * (1. - 1j * 0.0027))
frequencies = np.linspace(8e9, 12e9, 9)
solver = fem.ModeSolver2D(frequency=frequencies[-1], x_range=(-6e-3, 6e-3),
                      y_range=(-35e-6, 6e-3), boundary=fem.materials.PEC, background_material=fem.materials.air)
solver.add_rectangle(x_range=(-6e-3, 6e-3), y_range=(0., 1.524e-3),
                     name="substrate", material=substrate)
solver.add_rectangle(
    x_range=(-6e-3, 6e-3), y_range=(-35e-6, 0.),
    name="copper_ground", material=fem.materials.copper,
)
solver.add_rectangle(
    x_range=(-1.5e-3, 1.5e-3), y_range=(1.524e-3, 1.559e-3),
    name="copper_strip", material=fem.materials.copper,
)
# Use smaller triangles around the strip edges to sample the fringing field.
solver.mesh("Fine")
sweep = solver.sweep(frequencies=frequencies, num_modes=1, direction="forward", max_refinements=2, backend="auto")
sweep.save(OUTPUT_FOLDER / "sweep.h5")
sweep.show()
