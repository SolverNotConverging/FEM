"""Solve the grounded-slab leaky-wave cell used by the FDFD example.

The lower face is the PEC ground, a high-permittivity slab fills the full
period, and a short PEC patch perturbs only the top of that slab.  Radiation
leaks into the air/PML region above the periodically repeated patches.
"""

from pathlib import Path

import fem

OUTPUT_FOLDER = Path(__file__).parent / "outputs" / Path(__file__).stem
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

MM = 1.0e-3

substrate = fem.Material(name="antenna substrate", epsilon=10.2)
solver = fem.PeriodicModeSolver2D(
    frequency=20e9, x_range=(0, 10 * MM), z_range=(0, 8 * MM),
    polarization="TM", boundary=fem.materials.PEC,
)
solver.add_rectangle(x_range=(0.0, 1.27 * MM), z_range=(0.0, 8.0 * MM), name='grounded_dielectric_slab', material=substrate)
solver.add_rectangle(
    x_range=(1.27 * MM, 1.32 * MM), z_range=(1.0 * MM, 2.0 * MM),
    name="top_pec_perturbation", material=fem.materials.PEC,
)
solver.add_pml(thickness="auto", sigma_max="auto", direction="x+")

# Use smaller triangles near the metal perturbation on the high-index slab.
solver.mesh("Fine")
solver.configure_goal_convergence(lambda modes: (modes.neff.real, modes.neff.imag),
                                  relative_tolerance=0.01, absolute_tolerance=1e-5)
modes = solver.solve(
    num_modes=1,  # The forward leaky branch near broadside at 20 GHz.
    neff_guess=0,
    direction="forward",
    max_refinements=5,
    backend="auto",
)
modes.save(OUTPUT_FOLDER / "results.h5")
print("neff:", modes.neff)
print("PML convergence:", modes.solve_info["pml_converged"])
print("Mesh and PML convergence:", modes.solve_info["adaptive_converged"])
print("PML energy fractions:", [mode.pml_fraction for mode in modes])

modes.show()
