"""Track the forward TEM wave through the first Brillouin-zone boundary."""
from pathlib import Path

import numpy as np
import fem

OUTPUT_FOLDER = Path(__file__).parent / "outputs" / Path(__file__).stem
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

dielectric = fem.Material(name="uniform dielectric", epsilon=2.25)
frequencies = np.linspace(8e9, 12e9, 11)
solver = fem.PeriodicModeSolver2D(frequency=frequencies[-1], x_range=20e-3, z_range=10e-3,
    background_material=dielectric, polarization="TM")
# At f = c/(2 n a) the phase wraps from +pi to -pi. Resolve the spatial
# harmonic in the periodic envelope after the wrap on a fixed mesh.
solver.mesh(resolution=(10, 16), element_order=2)
sweep = solver.sweep(
    frequencies=frequencies,
    num_modes=1,
    neff_guess=1.5,
    selection=fem.ModeSelection(direction="forward", propagating_only=True, brillouin_zone="first"),
    tracking=fem.ModeTracking(overlap_threshold=.8),
    max_refinements=0,
    backend="auto",
)
sweep.save(OUTPUT_FOLDER / "sweep.h5")
for frequency, mode in zip(sweep.frequencies, sweep.branch(0), strict=True):
    if mode is not None:
        print(f"{frequency / 1e9:4.1f} GHz   branch {mode.mode_id}   "
              f"ka = {mode.beta.real * mode.period:+.6f} rad   {mode.direction}")
sweep.plot_dispersion().savefig(OUTPUT_FOLDER / "dispersion.png")
sweep.show()
