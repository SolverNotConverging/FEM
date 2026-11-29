"""Solve and visualize the leading modes of a dielectric slab."""

from pathlib import Path

import fem

OUTPUT_FOLDER = Path(__file__).parent / "outputs" / Path(__file__).stem
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

wavelength = 1.55e-6
frequency = fem.C_0 / wavelength
cladding = fem.Material(name="silica cladding", epsilon=1.44**2)
silicon = fem.Material(name="silicon core", epsilon=3.45**2)
solver = fem.ModeSolver1D(
    frequency=frequency,
    x_range=(-3e-6, 3e-6),
    background_material=cladding,
)
solver.add_layer(x_range=(-2.5e-7, 2.5e-7), name="core", material=silicon)

# Sample the short wavelength in the 500 nm silicon core.
solver.mesh("Fine")
# Give the first two returned modes twice the marking weight of the other two.
solver.configure_mode_refinement(weights=[2, 2, 1, 1])
modes = solver.solve(num_modes=4, direction="forward", max_refinements=2, backend="auto")
modes.save(OUTPUT_FOLDER / "results.h5")

print("Effective indices:", modes.neff)
modes.show()
