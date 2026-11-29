"""Plot the saved 3d_uniform_cell_dispersion frequency sweep."""
from pathlib import Path

import fem

RESULT_FOLDER = Path(__file__).resolve().parents[1] / "outputs" / "3d_uniform_cell_dispersion"

sweep = fem.load(RESULT_FOLDER / "sweep.h5")
figure = sweep.plot_dispersion()
figure.savefig(RESULT_FOLDER / "dispersion.png", dpi=160)
sweep.show()
