"""Open a saved waveguide example in the FEM viewer."""
from pathlib import Path

import fem

RESULT_FOLDER = Path(__file__).resolve().parents[1] / "outputs" / "2d_rectangular_waveguide"
RESULT_FILE = "results.h5"

result = fem.load(RESULT_FOLDER / RESULT_FILE)
fem.show(result)
