"""Longitudinal Maxwell observables for unresolved repeated representations."""

import numpy as np
from scipy.linalg import eigh

from .core import clusters, hermitian


def _split(blocks, operator, metric, scale):
    """Restrict each Hermitian form to unresolved parts of its predecessor."""
    result = []
    for basis in blocks:
        if basis.shape[1] == 1:
            result.append(basis)
            continue
        weight = hermitian(basis.conj().T @ metric @ basis)
        spectrum = np.linalg.eigvalsh(weight)
        if spectrum[0] <= max(0.0, 1e-9 * spectrum[-1]):
            result.append(basis)
            continue
        vals, vecs = eigh(hermitian(basis.conj().T @ operator @ basis), weight)
        parts = clusters(vals / scale, 1e-5)
        if len(parts) == 1:
            result.append(basis)
        else:
            result.extend(basis @ vecs[:, part] for part in parts)
    return result


def longitudinal_blocks(electric, magnetic, n, k0, eps, mu, weights):
    """Resolve longitudinal fractions, then directional and total gradient ties.

    Magnetic fields are scaled by the reference impedance. Recover derivatives
    in each material from the transverse curl equations. Direct differentiation
    of a lowest-order edge element's axial magnetic field would give zero.
    """
    ex, ey, ez = electric
    hx, hy, hz = magnetic

    def gram(a):
        return a.conj().T @ (weights[:, None] * a)

    axial = gram(ez)
    metric = axial + gram(hz)
    eig = np.linalg.eigvalsh(metric)
    full = sum(np.trace(gram(a)).real for a in (*electric, *magnetic))
    blocks = [np.eye(len(n), dtype=complex)]
    if eig[0] <= max(1e-12 * full, 1e-9 * eig[-1]):
        return blocks
    eps_x, eps_y = (a.reshape(-1, 1) for a in eps)
    mu_x, mu_y = (a.reshape(-1, 1) for a in mu)
    kx = k0**2 * (gram(mu_y * hy - n * ex) + gram(eps_y * ey + n * hx))
    ky = k0**2 * (gram(mu_x * hx + n * ey) + gram(eps_x * ex - n * hy))
    total = kx + ky
    scale = float(eigh(hermitian(total), hermitian(metric), eigvals_only=True)[-1])
    blocks = _split(blocks, axial, metric, 1.0)
    if scale > 0.0:
        blocks = _split(blocks, kx - ky, metric, scale)
        blocks = _split(blocks, total, metric, scale)
    return blocks
