"""Solve a periodic iris-loaded WR-90 rectangular-waveguide filter cell."""

from pathlib import Path

import fem

OUTPUT_FOLDER = Path(__file__).parent / "outputs" / Path(__file__).stem
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

MM = 1.0e-3

solver = fem.PeriodicModeSolver3D(
    frequency=12e9, x_range=(0, 22.86 * MM), y_range=(0, 10.16 * MM),
    z_range=(0, 8 * MM), boundary=fem.materials.PEC,
)
solver.add_box(
    x_range=(0.0, 4.0 * MM), y_range=(0.0, 10.16 * MM), z_range=(3.6 * MM, 4.4 * MM),
    name="left_iris", material=fem.materials.PEC,
)
solver.add_box(
    x_range=(18.86 * MM, 22.86 * MM), y_range=(0.0, 10.16 * MM), z_range=(3.6 * MM, 4.4 * MM),
    name="right_iris", material=fem.materials.PEC,
)

# Use smaller tetrahedra near the iris edges where the field varies rapidly.
solver.mesh("Fine")
modes = solver.solve(
    num_modes=2,
    neff_guess=0.7,
    direction="forward",
    eigensolver_tolerance=1e-08,
    max_refinements=2,
    backend="auto",
)
modes.save(OUTPUT_FOLDER / "results.h5")
print("neff:", modes.neff)
modes.show()
