"""Console progress for frequency sweeps and mesh refinement."""
import sys
from itertools import chain

from tqdm.auto import tqdm
import numpy as np

from .errors import ConfigurationError
from .validation import real_array


def adaptation_samples(frequencies, selected):
    """Visit the band centre (when available) or nominated samples, finishing at the highest frequency."""
    if selected is None:
        if len(frequencies) < 3:
            return frequencies[-1:]
        interior = frequencies[1:-1]
        middle = interior[np.argmin(abs(interior - (frequencies[0] + frequencies[-1]) / 2))]
        return np.array([middle, frequencies[-1]])
    samples = real_array(selected, "adaptation_frequencies")
    if samples.ndim != 1 or not np.isin(samples, frequencies).all():
        raise ConfigurationError("adaptation_frequencies must be a sequence of frequencies in the sweep.")
    return np.union1d(samples, frequencies[-1:])


def frequency_steps(frequencies):
    """Visit the adaptation frequency first; advance after each completed solve."""
    with tqdm(total=len(frequencies), desc="Frequency sweep", unit="freq") as bar:
        for frequency in chain(frequencies[-1:], frequencies[:-1]):
            bar.set_postfix_str(f"{frequency:g} Hz")
            yield float(frequency)
            bar.update()


def report_refinement(owner, step, limit, cells, residual, tolerance, status, field_dofs=None,
                      *, criterion=None):
    if limit:
        dofs = f"  field_dofs={field_dofs}" if field_dofs is not None else ""
        goal = getattr(owner, "_goal_check", None)
        if goal is not None:
            target = f"goal_rtol={goal.relative_tolerance}  goal_atol={goal.absolute_tolerance}"
            if criterion is not None:
                target += f"  {criterion}"
        else:
            target = criterion if criterion is not None else f"tolerance={tolerance:g}"
        tqdm.write(f"{type(owner).__name__}  refinement {step}/{limit}  "
                   f"elements={cells}{dofs}  residual={residual:.4g}  "
                   f"{target}  {status}", file=sys.stderr)
