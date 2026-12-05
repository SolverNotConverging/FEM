"""First sampled gap for electric fields along the rods of a square lattice."""

from pathlib import Path

import fem
import numpy as np

output = Path(__file__).parent / "outputs" / Path(__file__).stem
a = 500e-9
solver = fem.EigenfrequencySolver2D(
    x_range=(-a / 2, a / 2),
    z_range=(-a / 2, a / 2),
    periodic_axes=("x", "z"),
    polarization="TE",
)
solver.add_circle(center=(0, 0), radius=0.2 * a, material=fem.Material(name="rod", epsilon=12))
solver.mesh(max_element_size=a / 9, element_order=2)
kpoints = [(kx, kz) for kx in np.linspace(0, 0.5, 15) for kz in np.linspace(0, kx, 15)]
sweep = solver.sweep(kpoints=kpoints, num_modes=4, backend="auto", max_refinements=2)
for gap in sweep.sampled_gaps():
    print("Gap in f*a/c:", gap.lower_frequency * a / fem.C_0, gap.upper_frequency * a / fem.C_0)
sweep.save(output / "sweep.h5")
sweep.show()
