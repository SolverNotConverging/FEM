"""Fundamental resonance of a dielectric-filled rectangular PEC cavity."""

from pathlib import Path

import fem
import numpy as np

output = Path(__file__).parent / "outputs" / Path(__file__).stem
width, height, length = 0.10, 0.04, 0.08
index = 1.5 - 0.015j
solver = fem.EigenfrequencySolver3D(
    x_range=width,
    y_range=height,
    z_range=length,
    background_material=fem.Material(name="lossy dielectric", epsilon=index**2),
    boundary=fem.materials.PEC,
)
solver.mesh(max_element_size=0.02, element_order=2)
modes = solver.solve(num_modes=1, backend="auto", max_refinements=0)
exact = fem.C_0 / (2 * index) * np.hypot(1 / width, 1 / length)
print(f"TE101 resonance (GHz)   FEM {modes[0].frequency / 1e9:.5f}   analytic {exact / 1e9:.5f}")
print(f"Dielectric loss Q   FEM {modes[0].quality_factor:.3f}   analytic 50")
modes.save(output / "results.h5")
modes.show()
