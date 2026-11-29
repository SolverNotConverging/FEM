"""Open a saved periodic example in the FEM viewer."""
from pathlib import Path

import fem

RESULT_FOLDER = Path(__file__).resolve().parents[1] / "outputs" / "3d_leaky_wave_antenna"
RESULT_FILE = "results.h5"

result = fem.load(RESULT_FOLDER / RESULT_FILE)
fem.show(result)
