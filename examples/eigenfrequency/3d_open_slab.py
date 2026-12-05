"""Radiation and absorption of a dielectric slab with in-plane Bloch faces and axial PML."""

from pathlib import Path

import fem

output = Path(__file__).parent / "outputs" / Path(__file__).stem
solver = fem.EigenfrequencySolver3D(
    x_range=0.025, y_range=0.025, z_range=(-0.31, 0.31), periodic_axes=("x", "y")
)
solver.add_box(
    x_range=(0, 0.025),
    y_range=(0, 0.025),
    z_range=(-0.05, 0.05),
    material=fem.Material(name="absorbing slab", epsilon=(3 - 0.03j) ** 2),
)
solver.add_pml(direction="z", thickness=0.18)
solver.mesh(max_element_size=0.025, element_order=2)
modes = solver.solve(num_modes=2, target_frequency=500e6, backend="auto", max_refinements=0)
for mode in modes:
    print(f"f = {mode.frequency / 1e6:.4f} MHz   total Q = {mode.quality_factor:.4f}")
modes.save(output / "results.h5")
modes.show()
