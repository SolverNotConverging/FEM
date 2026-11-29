"""Layered 1D FEM capacitor with geometry created before the mesh."""

from pathlib import Path

import fem

OUTPUT_FOLDER = Path(__file__).parent / "outputs" / Path(__file__).stem
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

dielectric = fem.Material(name="dielectric slab", epsilon=6.0)
solver = fem.ElectrostaticSolver(dim=1, outer_potential=None, x_range=(0.0, 0.01))
solver.add_layer(x_range=(0.004, 0.007), material=dielectric, name="dielectric")
solver.set_potential(potential=0.0, name='ground', geometry='left')
solver.set_potential(potential=10.0, name='drive', geometry='right')

# A 0.5 mm target gives at least six intervals across the 3 mm slab.
solver.mesh(max_element_size=0.0005)
result = solver.solve(max_refinements=2, backend="auto")
result.save(OUTPUT_FOLDER / "results.h5")
print(f"nodes={len(result.mesh_data.coordinates)}, energy={result.energy:.6e} J/m2")
result.show()
