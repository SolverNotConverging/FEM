"""Plot the saved 2d_leaky_wave_antenna_dispersion frequency sweep."""
from pathlib import Path

import fem

RESULT_FOLDER = Path(__file__).resolve().parents[1] / "outputs" / "2d_leaky_wave_antenna_dispersion"

sweep = fem.load(RESULT_FOLDER / "sweep.h5")
figure = sweep.plot_dispersion()
figure.savefig(RESULT_FOLDER / "dispersion.png", dpi=160)
sweep.show()
