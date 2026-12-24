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


def frequency_steps(frequencies, *, descending=False):
    """Visit the adaptation frequency first; advance after each completed solve."""
    with tqdm(total=len(frequencies), desc="Frequency sweep", unit="freq") as bar:
        order = reversed(frequencies) if descending else chain(frequencies[-1:], frequencies[:-1])
        for frequency in order:
            bar.set_postfix_str(f"{frequency:g} Hz")
            yield float(frequency)
            bar.update()


def report_system(owner, mesh, quadrature_order, field_dofs, free_field_dofs, backend, *,
                  frequency=None, **settings):
    """Report the assembled field space and the independent field unknowns before solving."""
    info = owner.mesh_data.info
    order = info.element_order if hasattr(info, "element_order") else info["element_order"]
    geometry = info.geometry_order if hasattr(info, "geometry_order") else info["geometry_order"]
    details = [type(owner).__name__, f"{mesh.dim()}D", f"backend={backend}"]
    if frequency is not None:
        details.append(f"frequency={frequency:g} Hz")
    details.extend((f"element_order={order}", f"geometry_order={geometry}", f"quadrature_order={quadrature_order}",
                    f"elements={mesh.nelements}", f"field_dofs={field_dofs}",
                    f"free_field_dofs={free_field_dofs}"))
    if getattr(owner, "_pml_strength_step", 0):
        details.append(f"pml_strength_check={owner._pml_strength_step}")
    details.extend(f"{name}={value}" for name, value in settings.items() if value is not None)
    tqdm.write("  ".join(details), file=sys.stderr)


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
