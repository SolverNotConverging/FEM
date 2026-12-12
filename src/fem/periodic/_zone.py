"""Search one reciprocal interval and publish the canonical Bloch gauge."""

from dataclasses import replace

import numpy as np


def fold(beta, period):
    """Canonical real phase in [-pi, pi), preserving complex attenuation."""
    half = np.pi / period
    if -half <= beta.real < half:
        return beta
    return complex((beta.real + half) % (2 * half) - half, beta.imag)


def search_target(solver, target, selection):
    if selection.brillouin_zone == "extended":
        return target
    beta = fold(target * solver.k0, solver.period)
    # Equivalent guesses at either edge must run the same shift-invert solve.
    # Use the positive shift for the solve and the negative edge for display.
    half = np.pi / solver.period
    if abs(abs(beta.real) - half) <= 32 * np.finfo(float).eps * half:
        beta = complex(half, beta.imag)
    return beta / solver.k0


def in_window(solver, neff, target, selection):
    """Keep the computational cut away from the targeted root on NumPy or CuPy.

    Two FE approximations to a Bloch wave can straddle both ends of the
    first zone. Use one reciprocal period centred on the shift so the
    wanted roots are interior even when the shift is on the zone edge.
    """
    if selection.brillouin_zone == "extended":
        return True
    edge = np.pi / (solver.period * solver.k0)
    offset = neff.real - target.real
    return (offset >= -edge) & (offset < edge)


def first_zone(solver, result):
    """Rephase only the exported envelopes after estimation on native eigenpairs."""
    modes = []
    half = np.pi / result.period
    for mode in result:
        beta = mode.beta
        folded = mode.folded_beta
        if abs(beta.real - half) <= 32 * np.finfo(float).eps * half:
            folded = complex(-half, beta.imag)
        if beta != folded:
            neff = complex(folded.real / mode.k0, mode.neff.imag)
            # A divide and multiply can round an endpoint outside the cell.
            if neff.real * mode.k0 < -half or neff.real * mode.k0 >= half:
                neff = complex(np.nextafter(neff.real, 0.0), neff.imag)
            mode = replace(
                mode,
                neff=neff,
                fields=mode._envelope_at(neff * mode.k0),
                metadata={**mode.metadata, "native_neff": mode.neff},
            )
        modes.append(mode)
    if all(a is b for a, b in zip(modes, result, strict=True)):
        return result
    result = replace(result, modes=modes)
    solver.neff, solver.beta, solver.gamma = result.neff, result.beta, result.gamma
    if result.dimension == 2:
        solver.gammas = result.gamma
        for component in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
            setattr(solver, component, np.stack([mode.component(component) for mode in result]))
    return result
