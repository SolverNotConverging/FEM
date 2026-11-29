"""Plot TE and TM plane-wave scattering by an infinite dielectric cylinder."""
from pathlib import Path

import fem

OUTPUT_FOLDER = Path(__file__).parent / "outputs" / Path(__file__).stem
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

for polarization in ("TE", "TM"):
    solver = fem.ScatteringSolver2D(frequency=3e9, x_range=(-.163, .163), y_range=(-.163, .163),
                                    polarization=polarization, direction=(1, 0))
    solver.add_geometry(shape=fem.shapes.Circle(center=(0, 0), radius=.02),
                        material=fem.Material(name="dielectric", epsilon=2.25))
    solver.add_pml(thickness="auto")
    solver.add_nf2ff(distance="auto")
    # Sample the shorter wavelength inside the cylinder for both polarizations.
    solver.mesh("Fine")
    # Track backscatter on successive physical meshes for this polarization.
    solver.configure_goal_convergence(lambda case: case.radar_cross_section([[-1, 0]]),
                                      relative_tolerance=0.01)
    result = solver.solve(max_refinements=3, backend="auto")
    result.save(OUTPUT_FOLDER / f"{polarization}.h5")
    print(f"{polarization} backscatter width = {result.radar_cross_section([[-1, 0]])[0]:.5g} m")
    result.plot().savefig(OUTPUT_FOLDER / f"{polarization}.png", dpi=150)
    result.show()
