"""Solve the two polarizations of the fundamental mode of a step-index fibre."""

from math import pi, sqrt
from pathlib import Path

import fem

OUTPUT_FOLDER = Path(__file__).parent / "outputs" / Path(__file__).stem
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

wavelength = 1e-6  # Vacuum wavelength in metres
core_radius = 1.3e-6
n_core = 1.50
n_cladding = 1.44
core = fem.Material(name="core glass", epsilon=n_core ** 2)
cladding = fem.Material(name="cladding glass", epsilon=n_cladding ** 2)

# Truncate the cladding several core radii away, where the guided field has decayed.
half_width = 4 * core_radius
solver = fem.ModeSolver2D(
    frequency=fem.C_0 / wavelength,
    x_range=(-half_width, half_width),
    y_range=(-half_width, half_width),
    background_material=cladding,
    boundary=fem.materials.PEC,
)
solver.add_circle(center=(0, 0), radius=core_radius, material=core, name="core")
# Use the glass wavelength to size the core and surrounding cladding.
# The core boundary uses Q2 by default. Try "Q1" or "Q3" at the same field order.
solver.mesh("Normal", geometry_order="Q2")
modes = solver.solve(num_modes=4, direction="forward", max_refinements=2, backend="auto")
modes.save(OUTPUT_FOLDER / "results.h5")

v_number = 2 * pi * core_radius / wavelength * sqrt(n_core ** 2 - n_cladding ** 2)
print(f"V = {v_number:.3f}, guided index range: {n_cladding} < neff < {n_core}")
for mode in modes:
    print(f"Mode {mode.index}: neff={mode.neff:.8g}, residual={mode.residual:.2e}")

modes.show()
