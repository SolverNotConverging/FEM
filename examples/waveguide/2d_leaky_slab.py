"""Find a leaky rectangular-core mode at a vacuum wavelength of 1.55 micrometres."""
from pathlib import Path

import fem

OUTPUT_FOLDER = Path(__file__).parent / "outputs" / Path(__file__).stem
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

silica = fem.Material(name="silica", epsilon=1.44**2)
core = fem.Material(name="core", epsilon=1.75**2)
substrate = fem.Material(name="substrate", epsilon=2.0**2)
solver = fem.ModeSolver2D(
    frequency=fem.C_0 / 1.55e-6, x_range=(-2e-6, 3e-6), y_range=(0, 400e-9),
    background_material=silica, boundary=fem.materials.PEC,
)
solver.add_rectangle(x_range=(-250e-9, 250e-9), y_range=(50e-9, 350e-9), name="core", material=core)
# A 700 nm silica gap separates the core from the substrate, which continues through the PML.
solver.add_rectangle(x_range=(950e-9, 3e-6), y_range=solver.y_range, name="substrate", material=substrate)
solver.add_pml(thickness="auto", sigma_max="auto", direction="x+")
solver.mesh("Normal")

modes = solver.solve(neff_guess=1.53, num_modes=1, direction="forward", max_refinements=2, backend="auto")
modes.save(OUTPUT_FOLDER / "results.h5")
print("PML convergence:", modes.solve_info["pml_converged"])
mode = modes[0]
print(f"neff={mode.neff:.7g}, attenuation={mode.alpha:.5g} Np/m")
modes.show()
