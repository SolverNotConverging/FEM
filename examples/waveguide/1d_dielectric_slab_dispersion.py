"""Guided-mode dispersion of a silicon slab in silica."""
from pathlib import Path

import numpy as np
import fem

OUTPUT_FOLDER = Path(__file__).parent / "outputs" / Path(__file__).stem
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

cladding = fem.Material(name="silica cladding", epsilon=1.44 ** 2)
silicon = fem.Material(name="silicon core", epsilon=3.45 ** 2)
frequencies = np.linspace(180e12, 210e12, 11)
solver = fem.ModeSolver1D(frequency=frequencies[-1], x_range=(-3e-6, 3e-6),
                      background_material=cladding)
solver.add_layer(x_range=(-250e-9, 250e-9), name="core", material=silicon)
# Sample the short wavelength in the 500 nm silicon core.
solver.mesh("Fine")
sweep = solver.sweep(frequencies=frequencies, num_modes=4, direction="forward", max_refinements=2, backend="auto")
sweep.save(OUTPUT_FOLDER / "sweep.h5")
sweep.show()
