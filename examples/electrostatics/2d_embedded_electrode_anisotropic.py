"""Anisotropic dielectric and internal electrode on a refined 2D FEM mesh."""

from pathlib import Path

import fem

OUTPUT_DIR = Path(__file__).parent / "outputs" / Path(__file__).stem

substrate = fem.Material(
    name="anisotropic substrate",
    epsilon=((9.0, 0.4), (0.4, 6.0)),
)
solver = fem.ElectrostaticSolver(
    dim=2,
    outer_potential=0.0,
    x_range=(0.0, 0.02),
    y_range=(0.0, 0.01),
)
# The off-diagonal entries couple the x and y dielectric responses.
solver.add_geometry(name='high_dk_substrate', material=substrate, shape=fem.shapes.Rectangle(bounds=((0.006, 0.014), (0.002, 0.008))))
electrode = solver.add_geometry(
    name="electrode",
    material=fem.materials.PEC,
    shape=fem.shapes.Circle(center=(0.01, 0.005), radius=0.001),
)
solver.set_potential(geometry=electrode, potential=100.0)

# Start at half the electrode radius and let boundary sizing refine its perimeter.
solver.mesh(max_element_size=0.0005)
# Use the electrode charge printed below as the convergence observable.
solver.configure_goal_convergence(lambda case: case.conductor_charge("electrode"),
                                  relative_tolerance=0.01)
result = solver.solve(backend="auto", max_refinements=2)
print(f"nodes={len(result.coordinates)}, triangles={len(result.elements)}")
print(f"electrode charge={result.conductor_charge('electrode'):.6e} C/m")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
result.save(OUTPUT_DIR / "results.h5")
result.show()
