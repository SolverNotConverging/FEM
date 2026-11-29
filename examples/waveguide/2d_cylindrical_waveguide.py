"""Solve and display 24 full-vector modes of a circular PEC waveguide."""
from pathlib import Path

import fem

OUTPUT_FOLDER = Path(__file__).parent / "outputs" / Path(__file__).stem
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

radius = 10e-3
solver = fem.ModeSolver2D(
    frequency=60e9,
    x_range=(-1.1*radius, 1.1*radius),
    y_range=(-1.1*radius, 1.1*radius),
)
# Fill the rectangular model corners with PEC, leaving a circular vacuum guide.
solver.add_geometry(
    name="circular_wall",
    shape=fem.shapes.Annulus(center=(0., 0.), inner_radius=radius, outer_radius=2*radius),
    material=fem.materials.PEC,
    clip=True,
)
# Sample the transverse oscillations of the higher circular-guide modes.
solver.mesh("Fine")
modes = solver.solve(
    num_modes=24,
    direction="forward",
    track_modes=True,
    track_options={"degeneracy_tolerance": 1e-3},
    max_refinements=2,
    backend="cpu",
)
modes.save(OUTPUT_FOLDER / "results.h5")

for mode in modes:
    print(f"Mode {mode.index}: neff={mode.neff:.9g}, {mode.polarization}, "
          f"irrep={mode.metadata['symmetry_irrep']}, "
          f"partner={mode.metadata['symmetry_partner']}")

# Select each of the 24 modes and its field components in the viewer.
modes.show()
