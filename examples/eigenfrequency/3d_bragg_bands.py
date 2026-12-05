"""Full-vector Bloch bands of a quarter-wave dielectric stack at normal incidence."""

from pathlib import Path

import fem
import numpy as np

output = Path(__file__).parent / "outputs" / Path(__file__).stem
period = 1e-6
width = 0.25 * period
solver = fem.EigenfrequencySolver3D(
    x_range=width, y_range=width, z_range=period, periodic_axes=("x", "y", "z")
)
# n=3 over a/4 and n=1 over 3a/4 give equal optical thicknesses.
solver.add_box(
    x_range=(0, width),
    y_range=(0, width),
    z_range=(0, period / 4),
    material=fem.Material(name="high-index layer", epsilon=9),
)
solver.mesh(max_element_size=period / 5, element_order=2)
kpoints = [(0, 0, kz) for kz in np.linspace(0, 0.5, 9)]
sweep = solver.sweep(kpoints=kpoints, num_modes=4, backend="auto", max_refinements=0)
for gap in sweep.sampled_gaps():
    print(
        f"Normal-incidence gap between bands {gap.lower_band} and {gap.lower_band + 1}"
        f"   f*a/c = {gap.lower_frequency * period / fem.C_0:.4f}"
        f" to {gap.upper_frequency * period / fem.C_0:.4f}"
    )
print("Analytic first stop band   f*a/c = 2/9 to 4/9")
sweep.save(output / "sweep.h5")
sweep.show()
