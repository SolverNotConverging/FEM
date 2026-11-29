"""One-way Bloch and PML check for the 2D grounded-slab antenna example.

Mesh the cell directly, or reuse the example's mesh and bulk materials with
--archive. Repeat the full-field TM solve with two strengths of the 2.5 mm,
cubic x+ PML. Only the stable surface propagator is diagonalized. This
calculation assumes a passive cell with no unit-modulus Bloch multipliers.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import linalg
from scipy.optimize import linear_sum_assignment
from scipy.sparse.linalg import splu
from skfem import Basis, ElementTriP1, ElementTriP2, MeshTri, asm

import fem
from fem.common.constants import ETA_0
from fem.common.pml import PMLSpec
from fem.periodic.assembly_2d import _a0
from fem.periodic.meshing_2d import discretize_periodic_2d
from fem.periodic.periodic import trace_dof_pairs


EXAMPLE_ARCHIVE = (Path(__file__).resolve().parents[1] / "examples" / "periodic"
                   / "outputs" / "2d_leaky_wave_antenna" / "results.h5")
PML_THICKNESS = 2.5e-3


@dataclass
class Cell:
    basis: Basis
    k0: float
    period: float
    node_pairs: np.ndarray
    epsilon: np.ndarray
    mu: np.ndarray


def antenna_cell(max_element_size):
    solver = fem.PeriodicModeSolver2D(frequency=20e9, x_range=(0, 10e-3),
                                      z_range=(0, 8e-3), polarization="TM")
    solver.add_rectangle(x_range=(0, 1.27e-3), z_range=(0, 8e-3),
                         material=fem.Material(name="substrate", epsilon=10.2))
    solver.add_rectangle(x_range=(1.27e-3, 1.32e-3), z_range=(1e-3, 2e-3),
                         material=fem.materials.PEC)
    solver.add_pml(thickness=PML_THICKNESS, direction="x+")
    mesh = discretize_periodic_2d(solver.geometry, max_element_size=max_element_size,
                                  element_order=2)
    centers = mesh.nodes[mesh.elements].mean(axis=1)
    epsilon, mu = solver.geometry.material_at(*centers.T)
    basis = Basis(mesh.mesh.scaled(solver.k0), ElementTriP2(), intorder=5)
    return Cell(basis, solver.k0, solver.period,
                np.column_stack((mesh.slave_nodes, mesh.master_nodes)), epsilon.T, mu.T)


def archived_cell(archive):
    case = fem.load(archive)
    if case.dimension != 2 or any(mode.polarization != "TM" for mode in case):
        raise ValueError("Supply the TM archive from the 2D grounded-slab example.")
    walls = case.metadata["boundary_facets"]
    if any(len(walls.get(group, ())) for group in ("pmc", "outer_pmc")):
        raise ValueError("This TM check assumes PEC walls.")
    fields = case[0].fields
    mesh = MeshTri(fields.mesh_points.T.copy(), fields.mesh_cells.T.copy())
    pml_cells = mesh.p[0, mesh.t].mean(axis=0) > mesh.p[0].max() - PML_THICKNESS
    if not np.array_equal(pml_cells, fields.metadata["cell_pml_fraction"] > 0.5):
        raise ValueError("The archive does not match the example's 2.5 mm x+ PML.")
    element = {1: ElementTriP1, 2: ElementTriP2}[case.metadata["element_order"]]()
    k0 = case[0].k0
    return Cell(Basis(mesh.scaled(k0), element, intorder=5), k0, case.period,
                case.metadata["periodic_node_pairs"], fields.metadata["cell_epsilon_r"],
                fields.metadata["cell_mu_r"])


@dataclass
class Mode:
    multiplier: complex
    neff: complex
    power: complex
    pml_fraction: float
    layer_ratio: float
    physical_hy: np.ndarray


def right_propagator(diagonal, upper):
    """Solve upper.T + diagonal @ R + upper @ R² = 0 by cyclic reduction."""
    lower = upper.T
    surface = diagonal.copy()
    bulk, left, right = diagonal, lower, upper
    for _ in range(60):
        to_left, to_right = np.hsplit(linalg.solve(bulk, np.hstack((left, right))), 2)
        surface -= right @ to_left
        bulk = bulk - left @ to_right - right @ to_left
        left, right = -left @ to_left, -right @ to_right
        if max(linalg.norm(left), linalg.norm(right)) < 1e-12 * linalg.norm(bulk):
            break
    else:
        raise ValueError("Cyclic reduction did not resolve a decaying subspace. "
                         "Unit-circle modes require a limiting-absorption treatment.")
    propagator = linalg.solve(surface, -lower)
    linear = diagonal @ propagator
    quadratic = upper @ propagator @ propagator
    residual = linalg.norm(lower + linear + quadratic)
    scale = linalg.norm(lower) + linalg.norm(linear) + linalg.norm(quadratic)
    if not np.isfinite(residual) or residual > 1e-9 * scale:
        raise ArithmeticError("The one-way propagator failed its matrix polynomial residual.")
    return propagator


def forward_modes(cell, left, right, sigma):
    basis, k0 = cell.basis, cell.k0
    x, z = basis.global_coordinates() / k0
    depth = x - (basis.mesh.p[0].max() / k0 - PML_THICKNESS)
    physical = depth <= 0
    entrance = (depth > 0) & (depth < 0.2 * PML_THICKNESS)
    outer = depth > 0.8 * PML_THICKNESS
    if not np.any(entrance) or not np.any(outer):
        raise ValueError("The mesh must resolve the inner and outer fifths of the x+ PML.")
    stretch = PMLSpec(PML_THICKNESS, sigma_max=sigma, direction="x+").stretch(depth)
    eps_x, _, eps_z = cell.epsilon.T[:, :, None]
    mu_y = cell.mu[:, 1, None]
    # TM uses Hy as the primary field. PEC faces have natural boundary conditions.
    matrix = asm(_a0, basis, c_x=1 / (eps_z * stretch), c_z=stretch / eps_x,
                 mass=mu_y * stretch).tocsc()
    faces = np.concatenate((left, right))
    interior = np.setdiff1d(np.arange(basis.N), faces)
    factor = splu(matrix[interior][:, interior].tocsc())
    extension = -factor.solve(matrix[interior][:, faces].toarray())
    schur = matrix[faces][:, faces].toarray() + matrix[faces][:, interior] @ extension
    size = len(left)
    diagonal = schur[:size, :size] + schur[size:, size:]
    upper = schur[:size, size:]
    if linalg.norm(schur - schur.T) > 1e-10 * linalg.norm(schur):
        raise ArithmeticError("The condensed cell failed its reciprocity check.")
    propagator = right_propagator(diagonal, upper)
    multipliers, traces = linalg.eig(propagator)
    if np.any(abs(multipliers) >= 1 - 1e-10):
        raise ValueError("This check requires a strictly decaying right-going subspace.")

    weights = basis.dx / k0**2
    z_offset = z - basis.mesh.p[1].min() / k0
    multiplier_floor = np.finfo(float).eps * linalg.norm(propagator)
    modes = []
    for multiplier, trace in zip(multipliers, traces.T, strict=True):
        if abs(multiplier) <= multiplier_floor:
            continue  # The logarithm of a numerically zero multiplier is unresolved.
        neff = 1j * np.log(multiplier) / (k0 * cell.period)
        full = np.empty(basis.N, dtype=complex)
        full[faces] = np.concatenate((trace, multiplier * trace))
        full[interior] = extension @ full[faces]
        field = basis.interpolate(full)
        envelope = np.exp(1j * k0 * neff * z_offset)
        hy = np.asarray(field) * envelope
        ex = 1j * ETA_0 * field.grad[1] * envelope * stretch / eps_x
        ez = -1j * ETA_0 * field.grad[0] * envelope / (eps_z * stretch)
        power = np.sum(weights[physical] * (ex * hy.conj())[physical]) / (2 * cell.period)
        energy = weights * (abs(eps_x) * abs(ex)**2 + abs(eps_z) * abs(ez)**2
                            + ETA_0**2 * abs(mu_y) * abs(hy)**2)
        pml_fraction = energy[~physical].sum() / energy.sum()
        hy2 = abs(hy)**2
        entrance_mean = np.average(hy2[entrance], weights=weights[entrance])
        outer_mean = np.average(hy2[outer], weights=weights[outer])
        layer_ratio = np.sqrt(outer_mean / entrance_mean) if entrance_mean > 0 else np.nan
        # The full field has the same phase convention on either side of a zone edge.
        physical_hy = np.sqrt(weights[physical]) * np.asarray(field)[physical]
        physical_norm = linalg.norm(physical_hy)
        if physical_norm == 0:
            continue
        physical_hy /= physical_norm
        modes.append(Mode(multiplier, neff, power, pml_fraction, layer_ratio, physical_hy))
    return modes


def compare(cell, strengths, max_log_shift):
    if np.any(cell.epsilon.imag > 0) or np.any(cell.mu.imag > 0):
        raise ValueError("Selecting forward multipliers by decay requires a passive cell.")
    right, left = trace_dof_pairs(cell.basis, *cell.node_pairs.T)
    baseline, perturbed = (forward_modes(cell, left, right, s) for s in strengths)
    # Limit the baseline search around zero. Perturbed branches may leave this window.
    baseline = sorted((m for m in baseline if abs(m.neff) <= 1), key=lambda m: abs(m.neff))
    if not baseline or not perturbed:
        raise ValueError("No resolved modes in the search window.")
    overlaps = np.abs(np.stack([m.physical_hy for m in baseline]).conj()
                      @ np.stack([m.physical_hy for m in perturbed]).T)
    rows, cols = linear_sum_assignment(-overlaps)
    matches = dict(zip(rows, cols, strict=True))
    kept = []
    frequency = cell.k0 * fem.C_0 / (2 * np.pi)
    print(f"{frequency / 1e9:g} GHz, {cell.basis.nelems} triangles, {len(left)} trace DOFs, "
          f"PML strengths {strengths[0]:g} and {strengths[1]:g}")
    print("base neff              check neff             PML frac   outer/inner |Hy|   overlap   |delta log(mult)|   selection")
    for i, mode in enumerate(baseline):
        if i not in matches:
            print(f"{mode.neff:+.6f}   unmatched")
            continue
        j = matches[i]
        other = perturbed[j]
        drift = abs(np.log(other.multiplier / mode.multiplier))
        reasons = []
        if any(m.power.real <= 1e-3 * abs(m.power) for m in (mode, other)):
            reasons.append("no resolved +z power")
        if overlaps[i, j] < 0.9:
            reasons.append("uncertain field match")
        if drift > max_log_shift:
            reasons.append("PML-sensitive")
        if not np.isfinite([mode.layer_ratio, other.layer_ratio]).all():
            reasons.append("unresolved PML field ratio")
        elif max(mode.layer_ratio, other.layer_ratio) > 1.02:
            reasons.append("field grows across PML")
        if not reasons:
            kept.append(mode)
        print(f"{mode.neff:+.6f}    {other.neff:+.6f}    {mode.pml_fraction:7.3f}"
              f"       {mode.layer_ratio:7.3f}        {overlaps[i, j]:6.3f}"
              f"        {drift:7.4f}        {', '.join(reasons) or 'keep'}")
    return kept


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    meshes = parser.add_mutually_exclusive_group()
    meshes.add_argument("--archive", nargs="?", type=Path, const=EXAMPLE_ARCHIVE,
                        help="Reuse the saved example mesh, optionally from another path.")
    meshes.add_argument("--max-element-size", type=float, default=0.4e-3,
                        help="Maximum element size for a fresh mesh in metres, default 0.0004.")
    parser.add_argument("--strengths", nargs=2, type=float, default=(5., 10.),
                        metavar=("BASE", "CHECK"), help="Two different positive PML strengths.")
    parser.add_argument("--max-log-shift", type=float, default=0.02,
                        help="Allowed change in complex phase per cell, default 0.02.")
    args = parser.parse_args()
    if args.archive and not args.archive.is_file():
        parser.error("Supply the example's results.h5 or omit --archive to mesh the cell.")
    if (not np.isfinite(args.strengths).all() or min(args.strengths) <= 0
            or args.strengths[0] == args.strengths[1]):
        parser.error("--strengths needs two distinct, finite positive values.")
    if not np.isfinite(args.max_log_shift) or args.max_log_shift <= 0:
        parser.error("--max-log-shift must be finite and positive.")
    cell = archived_cell(args.archive) if args.archive else antenna_cell(args.max_element_size)
    compare(cell, args.strengths, args.max_log_shift)
