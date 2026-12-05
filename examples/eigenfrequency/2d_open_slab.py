"""Radiating dielectric slab at normal incidence, with bulk absorption."""

from pathlib import Path

import fem

output = Path(__file__).parent / "outputs" / Path(__file__).stem
solver = fem.EigenfrequencySolver2D(
    x_range=0.025, z_range=(-0.31, 0.31), periodic_axes=("x",), polarization="TE"
)
dielectric = fem.Material(name="absorbing slab", epsilon=(3 - 0.03j) ** 2)
solver.add_rectangle(x_range=(0, 0.025), z_range=(-0.05, 0.05), material=dielectric)
solver.add_pml(direction="z", thickness=0.18)
solver.mesh(max_element_size=0.012, element_order=2)
modes = solver.solve(num_modes=1, target_frequency=500e6, backend="auto", max_refinements=0)
print(f"f = {modes[0].frequency / 1e6:.4f} MHz, total Q = {modes[0].quality_factor:.4f}")
modes.save(output / "results.h5")
modes.show()
