"""Parallel plates with uniform space charge and an analytic peak potential."""

from pathlib import Path

import fem

OUTPUT_FOLDER = Path(__file__).parent / "outputs" / Path(__file__).stem
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

solver = fem.ElectrostaticSolver(dim=2, outer_potential=None, x_range=1., y_range=.5)
solver.set_potential(potential=0.0, geometry='left')
solver.set_potential(potential=0.0, geometry='right')
solver.add_charge_density(density=fem.EPSILON_0, geometry=fem.shapes.Rectangle(bounds=((0.0, 1.0), (0.0, 0.5))))
# A 5 cm target samples the smooth potential over the 1 m plate separation.
solver.mesh(max_element_size=0.05)
result = solver.solve(max_refinements=2, backend="auto")
result.save(OUTPUT_FOLDER / "results.h5")
print("Charged guide peak potential (exact 0.125 V):", result.potential.max())
result.show()
