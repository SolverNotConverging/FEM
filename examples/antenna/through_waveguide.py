"""Two-port network of a straight dielectric-filled rectangular guide."""

from pathlib import Path
import numpy as np
import fem

OUTPUT_FOLDER = Path(__file__).parent / "outputs" / Path(__file__).stem
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

frequencies = np.linspace(7e9, 9e9, 5)
solver = fem.AntennaSolver3D(
    frequency=8e9, x_range=(-0.036, 0.036), y_range=(-0.030, 0.030), z_range=(-0.040, 0.040),
)
u, v, ends = (-0.010, 0.010), (-0.004, 0.004), (-0.015, 0.015)
bore = fem.shapes.Box(bounds=(u, v, ends))
housing = fem.shapes.Box(bounds=((-0.012, 0.012), (-0.006, 0.006), (-0.017, 0.017)))
solver.add_geometry(
    shape=fem.shapes.Difference(shape=housing, tool=bore), material=fem.materials.PEC
)
solver.add_geometry(shape=bore, material=fem.Material(name="Dielectric", epsilon=2.25))
for name, z, drive in (("input", ends[0], 1.0), ("output", ends[1], 0.0)):
    solver.add_waveguide_port(
        name=name,
        axis="z",
        position=z,
        cross_section=fem.shapes.Rectangle(bounds=(u, v)),
        num_modes=3,
        mode=1,
        amplitude=drive,
    )

solver.add_pml(thickness="auto")
solver.add_nf2ff(distance="auto")
# The uniform fill sets the wavelength target along the straight guide.
solver.mesh("Normal")
feed = solver.solve_port_modes(port="input", frequency=frequencies[-1], tracking=True)
sweep = solver.sweep(frequencies=frequencies, reference={"input": feed},
                     max_refinements=8, backend="auto")
sweep.save(OUTPUT_FOLDER / "sweep.h5")
for case in sweep:
    print(
        f"{case.frequency / 1e9:g} GHz   S11={case.s_parameters[0, 0]:.4f}   S21={case.s_parameters[1, 0]:.4f}"
    )
sweep.plot().savefig(OUTPUT_FOLDER / "network.png")
sweep.show()
