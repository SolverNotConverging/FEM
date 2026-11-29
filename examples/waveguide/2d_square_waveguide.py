"""Solve and display 24 full-vector modes of a square PEC waveguide."""
from pathlib import Path

import fem

OUTPUT_FOLDER = Path(__file__).parent / "outputs" / Path(__file__).stem
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

solver = fem.ModeSolver2D(
    frequency=60e9,
    x_range=(0., 20e-3),
    y_range=(0., 20e-3),
)
# Sample the higher transverse orders among the 24 requested modes.
solver.mesh("Fine")
modes = solver.solve(
    num_modes=24,
    direction="forward",
    track_modes=True,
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
