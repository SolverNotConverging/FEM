"""View plane-wave scattering by a copper sphere and export both VTK blocks."""
from pathlib import Path

import fem

OUTPUT_FOLDER = Path(__file__).parent / "outputs" / Path(__file__).stem
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

solver = fem.ScatteringSolver3D(frequency=3e9, x_range=(-.093, .093), y_range=(-.093, .093),
                                z_range=(-.093, .093), direction=(1, 0, 0),
                                electric_vector=(0, 1, 0))
solver.add_geometry(shape=fem.shapes.Sphere(center=(0, 0, 0), radius=.015),
                    material=fem.materials.copper)
solver.add_pml(thickness="auto")
solver.add_nf2ff(distance="auto")
# CAD curvature sizing supplies smaller facets on the copper sphere.
solver.mesh("Normal")
result = solver.solve(max_refinements=2, backend="auto")
result.save(OUTPUT_FOLDER / "results.h5")
print(f"Backscatter RCS = {result.radar_cross_section([[-1, 0, 0]])[0]:.5g} m²")
result.export_vtk(OUTPUT_FOLDER / "sphere.vtm")
result.show()
