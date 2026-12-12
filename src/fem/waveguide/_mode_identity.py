"""Symmetry and modal identity for the full-vector 2D propagation pencil.

Symmetry is a property of the continuous scene.  Detection uses deterministic
physical probes, not mesh connectivity.  Eigenvectors are rotated only when
the resulting vectors still satisfy the original pencil and Gauss law.
"""
from dataclasses import dataclass
import re

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix

from .exceptions import ConfigurationError
from fem.common.constants import ETA_0
from fem.tracking.gradients import longitudinal_blocks
from fem.tracking.continuation import advance
from fem.tracking.selection import side
from fem.tracking.core import assign, clusters as _clusters, compare, frame, normalize as _normalized, span_members
from fem.tracking.circular import bore_radius, ellipse_probes, ring_operators


@dataclass(frozen=True)
class Symmetry:
    name: str
    n: int
    rotation: np.ndarray
    mirror: np.ndarray | None
    radius: float | None = None


def _rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def _transform(points, matrix, center):
    return center[:, None] + matrix @ (points - center[:, None])


def _scene_probes(geometry):
    # Feature-local probes keep small objects from being lost in a global grid.
    bounds = [(*geometry.x_span, *geometry.y_span)]
    bounds += [item.shape.bounds for item in (*geometry.regions, *geometry.boundaries)]
    probes = [probe for item in (*geometry.regions, *geometry.boundaries)
              for probe in ellipse_probes(item.shape)]
    for xmin, xmax, ymin, ymax in bounds:
        t = (np.arange(13) + .371) / 13
        x, y = np.meshgrid(xmin + t*(xmax-xmin), ymin + t*(ymax-ymin))
        probes.append(np.array([x.ravel(), y.ravel()]))
    return np.concatenate(probes, axis=1)


def _scene_values(geometry, points):
    x, y = points
    inside = ((x > geometry.x_span[0]) & (x < geometry.x_span[1])
              & (y > geometry.y_span[0]) & (y < geometry.y_span[1]))
    code = np.where(inside, 0, 1 if geometry.outer_boundary == 'pec' else 2)
    impedance = np.zeros(x.size, complex)
    for item in geometry.boundaries:
        mask = inside & item.shape.contains(x, y)
        code[mask] = {'pec': 1, 'pmc': 2, 'impedance': 3}[item.kind]
        impedance[mask] = 0 if item.impedance is None else item.impedance
    # Avoid evaluating a PML outside its physical bounding rectangle.
    clipped = np.array([np.clip(x, *geometry.x_span), np.clip(y, *geometry.y_span)])
    epsilon, mu = geometry.transformed_material_at(*clipped)
    return code, impedance, epsilon, mu


def detect_symmetry(solver, requested):
    """Check concentric CAD first, then sample finite axis-aligned groups.

    This is sampled verification, not an exact CAD proof.  Explicit groups
    undergo the same verification; arbitrary group centres/orientations are
    deliberately not inferred.  The mirror reverses x about the box centre.
    """
    if requested is None:
        return Symmetry('C1', 1, np.eye(2), None)
    if not isinstance(requested, str) or not (requested in ('auto','Cinfv') or
            re.fullmatch(r'C[1-8]v', requested)):
        raise ConfigurationError("symmetry must be None, 'auto', 'Cinfv' or 'C1v' through 'C8v'.")
    key = (solver.geometry.revision, solver.frequency, requested)
    cached = getattr(solver, '_symmetry_cache', None)
    if cached is not None and cached[0] == key:
        return cached[1]
    geometry = solver._material_geometry()
    if requested in ('auto','Cinfv'):
        radius = bore_radius(geometry)
        if radius is not None:
            found = Symmetry('Cinfv', 0, np.eye(2), np.diag([-1.,1.]), radius)
            solver._symmetry_cache = (key, found)
            return found
        if requested == 'Cinfv':
            raise ConfigurationError('The continuous materials/boundaries do not support verified Cinfv symmetry.')
    points = _scene_probes(geometry)
    center = np.array([np.mean(geometry.x_span), np.mean(geometry.y_span)])
    code, impedance, eps, mu = _scene_values(geometry, points)

    def invariant(matrix):
        other_code, other_impedance, other_eps, other_mu = _scene_values(
            geometry, _transform(points, matrix, center))
        if not np.array_equal(code, other_code) or not np.allclose(
                impedance, other_impedance, rtol=1e-10, atol=1e-12):
            return False
        active = code == 0
        r = np.eye(3)
        r[:2, :2] = matrix
        for original, other in ((eps, other_eps), (mu, other_mu)):
            # Compare full rotated tensors: diagonal anisotropy can forbid
            # rotations even when the material outlines have that symmetry.
            transformed = np.einsum('ij,jp,kj->ikp', r, original[:, active], r)
            diagonal = np.einsum('ip,ij->ijp', other[:, active], np.eye(3))
            if not np.allclose(transformed, diagonal, rtol=1e-9, atol=1e-11):
                return False
        return True

    found = Symmetry('C1', 1, np.eye(2), None)
    candidates = range(8, 0, -1) if requested == 'auto' else (int(requested[1]),)
    for n in candidates:
        rotation = _rotation(2*np.pi/n)
        mirrors = (np.diag([-1., 1.]), np.diag([1., -1.])) if requested == 'auto' else (np.diag([-1., 1.]),)
        for mirror in mirrors:
            if all(invariant(np.linalg.matrix_power(rotation, j)) and
                   invariant(mirror @ np.linalg.matrix_power(rotation, j)) for j in range(n)):
                found = Symmetry(f'C{n}v', n, rotation, mirror)
                break
        if found.mirror is not None:
            break
    if requested != 'auto' and found.name != requested:
        raise ConfigurationError(f'The continuous materials/boundaries do not support {requested} symmetry.')
    solver._symmetry_cache = (key, found)
    return found


def _probe_matrix(system, points):
    """Electric-field evaluation on common physical points, including edge signs."""
    transverse, scalar = system.basis.split_bases()
    matrices = []
    count = points.shape[1]
    for basis, indices, offset in ((transverse, system.transverse_indices, 0),
                                   (scalar, system.longitudinal_indices, 2*count)):
        probe = basis.probes(points*system.k0).tocoo()
        matrices.append(coo_matrix((probe.data, (probe.row+offset, indices[probe.col])),
                                  shape=(3*count, system.full_size)).tocsr())
    return (matrices[0]+matrices[1])[:, system.free_dofs]


def _sample_operators(solver, system, symmetry):
    from matplotlib.tri import Triangulation
    nodes, weights = np.polynomial.legendre.leggauss(16)
    spans = (solver.x_span, solver.y_span)
    axes = [(lo+hi)/2 + nodes*(hi-lo)/2 for lo, hi in spans]
    x, y = np.meshgrid(*axes)
    points = np.array([x.ravel(), y.ravel()])
    weights = np.outer(weights, weights).ravel()
    center = np.array([np.mean(span) for span in spans])
    transforms = {'identity': np.eye(2)}
    if symmetry.n > 1:
        transforms.update(rotation=symmetry.rotation, inverse=symmetry.rotation.T)
    if symmetry.mirror is not None:
        transforms['mirror'] = symmetry.mirror
    mesh = system.physical_mesh
    finder = Triangulation(*mesh.p, mesh.t.T).get_trifinder()
    if symmetry.radius is not None:
        return ring_operators(system, center, symmetry.radius, _probe_matrix, finder)
    valid = solver._physical_integration_mask(points)
    positions = {}
    for name, matrix in transforms.items():
        positions[name] = _transform(points, matrix.T, center)
        valid &= finder(*positions[name]) >= 0
    ids = np.flatnonzero(valid)
    if len(ids) < 8:
        raise ConfigurationError('Too few common interior points for mode identification.')
    root_weights = np.sqrt(weights[ids])
    operators = {}
    for name, matrix in transforms.items():
        probe = _probe_matrix(system, positions[name][:, ids])
        r = np.eye(3)
        r[:2, :2] = matrix

        def apply(vectors, probe=probe, r=r):
            values = (probe @ vectors).reshape(3, len(ids), -1)
            return (np.einsum('ij,jpk->ipk', r, values)*root_weights[None, :, None]).reshape(3*len(ids), -1)

        operators[name] = apply
    radius_squared = np.sum((points[:, ids]-center[:, None])**2, axis=0)
    radius_squared /= max(hi-lo for lo, hi in spans)**2
    def radial_moment(vectors):
        fields = operators['identity'](vectors).reshape(3, len(ids), -1)
        return (fields*radius_squared[None, :, None]).reshape(3*len(ids), -1)
    operators['radial_moment'] = radial_moment
    return ids, operators


def _common_samples(ids, samples, reference):
    _, left, right = np.intersect1d(ids, reference['point_ids'], return_indices=True)
    if len(left) < 8:
        return None
    current = samples.reshape(3, len(ids), -1)[:, left].reshape(3*len(left), -1)
    previous = reference['samples'].reshape(3, len(reference['point_ids']), -1)[:, right].reshape(3*len(right), -1)
    return _normalized(current), _normalized(previous)


def _reference_cluster(ids, samples, reference, threshold, direction):
    """Match whole subspaces before resolving individual partner vectors."""
    common = _common_samples(ids, samples, reference)
    if common is None:
        return None, None
    current, previous = common
    best, best_score = None, 0.
    for group in dict.fromkeys(reference['clusters']):
        indices = [j for j, value in enumerate(reference['clusters']) if value == group]
        if len(indices) != samples.shape[1] or reference['directions'][indices[0]] != direction:
            continue
        score, _ = compare(previous[:, indices], current)
        if score > best_score:
            best, best_score = indices, score
    return (best, best_score) if best_score >= threshold else (None, best_score)


def _longitudinal_sectors(solver, system, basis, neff, sample):
    """Recover pure TE/TM kernels from hybrid combinations when both exist.

    Both Ez and Hz are needed: maximizing Ez alone need not produce a pure
    TM vector under an approximate common-point overlap metric.
    """
    electric, magnetic = [], []
    e_norm, h_norm = 0., 0.
    for vector in basis.T:
        data = solver._field_data(system, system.expand(vector), neff)
        weights = system.basis.dx*solver._physical_integration_mask(data['coordinates'])
        fields = data['fields']
        electric.append((np.sqrt(weights)*fields[..., 2]).ravel())
        magnetic.append((np.sqrt(weights)*fields[..., 5]).ravel())
        e_norm += float(np.sum(weights[..., None]*abs(fields[..., :3])**2))
        h_norm += float(np.sum(weights[..., None]*abs(fields[..., 3:])**2))
    kernels = []
    for columns, norm in ((electric, e_norm), (magnetic, h_norm)):
        longitudinal = np.column_stack(columns)
        d, u = eigh(longitudinal.conj().T @ longitudinal)
        kernels.append(u[:, d <= 1e-13*max(norm, 1e-300)])
    if not all(kernel.shape[1] for kernel in kernels):
        return basis, [list(range(basis.shape[1]))]
    change = np.column_stack(kernels)
    if change.shape[1] != basis.shape[1] or np.linalg.svd(change, compute_uv=False)[-1] < 1e-6:
        return basis, [list(range(basis.shape[1]))]
    basis = basis @ change
    cut = kernels[0].shape[1]
    sectors = [list(range(cut)), list(range(cut, basis.shape[1]))]
    for sector in sectors:
        columns = np.array(sector)
        values = sample(basis[:, columns])
        d, u = eigh(values.conj().T @ values)
        basis[:, columns] = basis[:, columns] @ (u/np.sqrt(d))
    return basis, sectors


def _diagonalize(basis, q, symmetry, action, blocks, kind):
    """Rotate each invariant block and its probe samples in place, then split by label."""
    next_blocks = []
    for members, angular, parity in blocks:
        indices = np.array(members)
        block = q[:, indices].conj().T @ action(basis[:, indices])
        eigenvalues, rotation = eigh((block+block.conj().T)/2)
        basis[:, indices] = basis[:, indices] @ rotation
        q[:, indices] = q[:, indices] @ rotation
        if kind == 'angular':
            labels = np.rint(eigenvalues).astype(int)
        elif kind == 'rotation':
            targets = np.cos(2*np.pi*np.arange(symmetry.n//2+1)/symmetry.n)
            labels = np.argmin(abs(eigenvalues[:, None]-targets), axis=1)
        elif kind == 'mirror':
            labels = np.where(eigenvalues >= 0, 1, -1)
        else:
            # Preserve resolved longitudinal/spatial descriptors when
            # choosing a gauge for repeated copies of the same irrep.
            labels = np.empty(len(indices), dtype=int)
            for label, cluster in enumerate(_clusters(eigenvalues, 1e-7)):
                labels[cluster] = label
        for label in sorted(set(labels), reverse=kind == 'mirror'):
            selected = indices[labels == label].tolist()
            next_blocks.append((selected, int(label) if kind in ('rotation','angular') else angular,
                                int(label) if kind == 'mirror' else parity))
    return next_blocks


def _gradient_sectors(solver, system, basis, q, blocks, neff):
    """Split only repeated copies left by the symmetry and longitudinal tests."""
    result = []
    for members, angular, parity in blocks:
        if len(members) == 1:
            result.append((members, angular, parity))
            continue
        fields = []
        for j in members:
            data = solver._field_data(system, system.expand(basis[:, j]), neff)
            fields.append(data['fields'].reshape(-1, 6))
        weights = system.basis.dx*solver._physical_integration_mask(data['coordinates'])
        samples = np.stack(fields, axis=-1).transpose(1, 0, 2)
        parts = longitudinal_blocks(samples[:3], ETA_0*samples[3:], np.full(len(members), neff),
                                    system.k0, data['epsilon'][:2], data['mu'][:2], weights.ravel())
        # The generalized gradient eigenvectors use a longitudinal metric.
        # Restore unit norm in the physical probe metric within each remaining tie.
        offset = 0
        changes = []
        for part in parts:
            change, _ = np.linalg.qr(part, mode="reduced")
            changes.append(change)
            stop = offset + part.shape[1]
            result.append((members[offset:stop], angular, parity))
            offset = stop
        transform = np.column_stack(changes)
        basis[:, members] = basis[:, members] @ transform
        q[:, members] = q[:, members] @ transform
    return result


def _circular_windows(samples, vectors, operators, values, solver, system, windows, circular_gap):
    """Screen by angular family before a nearby root can truncate a doublet."""
    families = {}
    for j, value in enumerate(values):
        m, purity = operators['purity'](samples[:, j])
        if purity < .95:
            # Leave mixed inputs for joint angular diagonalization.
            continue
        pol = solver._polarization(solver._field_data(
            system, system.expand(vectors[:, j]), value)['fields'])
        family = (m, pol)
        for i, other in families.items():
            if {family, other} == {(0, 'TE'), (1, 'TM')}:
                # The radial spectra coincide in a homogeneous PEC bore.
                # Keep them eligible at the ordinary spectral tolerance.
                continue
            if family != other:
                windows[i,j] = windows[j,i] = -1.
            elif m > 0 and circular_gap is not None:
                windows[i,j] = windows[j,i] = max(windows[i,j], circular_gap)
        families[j] = family


def _refinement_windows(values, directions, current, previous, reference, threshold, base):
    """Use shrinking gaps between overlapping modes as evidence of mesh splitting."""
    scores = abs(previous.conj().T @ current)**2
    scores[np.not_equal.outer(reference['directions'], directions)] = 0.
    matches = assign(scores, threshold)
    drift = [None]*len(values)
    windows = np.full((len(values), len(values)), base)
    for i, old in matches.items():
        drift[i] = float(abs(values[i]-reference['values'][old]))
        for j, other in matches.items():
            if i == j or drift[j] is None or directions[i] != directions[j]:
                continue
            gap = abs(values[i]-values[j])
            coarse_gap = abs(reference['values'][old]-reference['values'][other])
            if coarse_gap > 1.1*gap:
                scale = max(1., abs(values[i]), abs(values[j]))
                estimate = (drift[i]+drift[j])/scale
                windows[i,j] = windows[j,i] = max(base, min(1e-3, estimate))
    return windows, drift


def _continue_remesh(ids, samples, vectors, info, polarizations, directions, reference, threshold, phase_alignment=True):
    """Align probe frames between meshes, keeping all returned eigenvectors physical."""
    sectors = list(zip(map(side, directions), polarizations, strict=True))
    groups = {}
    for j, item in enumerate(info):
        key = item['degenerate_cluster'], sectors[j], item['symmetry_irrep'], item.get('unresolved_block')
        groups.setdefault(key, []).append(j)
    previous = compatible = None
    current = samples
    next_id = 0
    if reference is not None:
        next_id = reference['next_id']
        common = _common_samples(ids, samples, reference)
        if common is not None:
            current, old = common
            old_sectors = list(zip(map(side, reference['directions']), reference['polarizations'], strict=True))
            previous = old, reference['mode_ids'], old_sectors
            compatible = np.array([
                [label[0] is None or not item['symmetry_resolved']
                 or label == (item['symmetry_irrep'], item['symmetry_partner']) for item in info]
                for label in reference['labels']])
    records, state, next_id = advance(previous, current, list(groups.values()), sectors,
                                      threshold, next_id, compatible=compatible)
    transported, mode_ids, _ = state
    for group in groups.values():
        if records[group[0]]['tracking_status'] == 'subspace':
            # Extend the alignment on the intersecting probe set to all
            # current samples. Only this auxiliary frame enters the next solve.
            _, left, _ = np.intersect1d(ids, reference['point_ids'], return_indices=True)
            shared = samples[:, group].reshape(3, len(ids), -1)[:, left].reshape(3*len(left), -1)
            change = np.linalg.lstsq(shared, transported[:, group], rcond=1e-8)[0]
            samples[:, group] = _normalized(samples[:, group] @ change)
    for j, row in enumerate(records):
        if mode_ids[j] is None:
            # Retain a stable sort key for a rank-deficient common probe set.
            mode_ids[j], next_id = next_id, next_id+1
        phase = row['tracking_phase'] if phase_alignment and row['tracking_status'] == 'matched' else np.exp(
            -1j*np.angle(samples[np.argmax(abs(samples[:, j])), j]))
        vectors[:, j] *= phase
        if row['tracking_status'] != 'subspace':
            samples[:, j] *= phase
        for name in ('mode_id', 'tracking_status', 'tracking_overlap', 'branch_ids'):
            info[j][name] = row[name]
        if row['subspace_overlap'] is not None:
            info[j]['subspace_overlap'] = row['subspace_overlap']
    return mode_ids, next_id


def identify_modes(solver, system, values, vectors, *, symmetry, tolerance,
                   residual_tolerance, divergence_tolerance, track, reference, directions,
                   overlap_threshold=.5, symmetry_tolerance=.25, estimate_mesh_gap=False, circular_gap=None, phase_alignment=True):
    """Return residual-checked vectors, identities and a compact mesh-free reference."""
    values = np.array(values, dtype=complex, copy=True)
    vectors = np.array(vectors, dtype=complex, copy=True)
    ids, operators = _sample_operators(solver, system, symmetry)
    samples = operators['identity'](vectors)
    info = [{} for _ in values]
    # Never mix opposite propagation or decay directions near cutoff.
    windows = None
    drift = [None]*len(values)
    if estimate_mesh_gap:
        common = _common_samples(ids, samples, reference)
        if common is not None:
            windows, drift = _refinement_windows(values, directions, *common, reference,
                                                  overlap_threshold, tolerance)
    if symmetry.radius is not None:
        if windows is None:
            windows = np.full((len(values),len(values)), tolerance)
        _circular_windows(samples, vectors, operators, values, solver, system, windows, circular_gap)
    groups = _clusters(values, tolerance, directions, pair_windows=windows)
    for group_id, group in enumerate(groups):
        ix = np.array(group)
        original = vectors[:, ix]
        f = samples[:, ix]
        gram = f.conj().T @ f
        d, u = eigh(gram)
        if d[0] <= max(d[-1], 1e-300)*1e-10:
            raise ConfigurationError('The candidate modal subspace is rank deficient at the identification probes.')
        original_polarizations = [solver._polarization(solver._field_data(
            system, system.expand(original[:, j]), values[ix[j]])['fields'])
            for j in range(len(group))]
        # Do not contaminate already separated TE/TM invariant spaces through
        # quadrature error in the common-point overlap metric. If the input
        # contains hybrid combinations, use the whole subspace to resolve them.
        sectors = [list(range(len(group)))]
        if set(original_polarizations) == {'TE', 'TM'}:
            sectors = [[j for j, p in enumerate(original_polarizations) if p == kind]
                       for kind in ('TE', 'TM')]
        basis = np.zeros_like(original)
        for sector in sectors:
            indices = np.array(sector)
            d, u = eigh(gram[np.ix_(indices, indices)])
            basis[:, indices] = original[:, indices] @ (u / np.sqrt(d))
        if 'hybrid' in original_polarizations and len(group) > 1:
            basis, sectors = _longitudinal_sectors(
                solver, system, basis, np.mean(values[ix]), operators['identity'])
        q = operators['identity'](basis)
        blocks = [(sector, 0, 0) for sector in sectors]

        # The class sum (R + R^-1)/2 is central in Cnv. Schur's lemma
        # gives the scalar cos(2*pi*m/n) on each irrep. A reflection then
        # chooses partners within E_m. The continuous analogue uses |m|.
        if symmetry.radius is not None:
            blocks = _diagonalize(basis, q, symmetry, operators['angular'], blocks, 'angular')
        elif symmetry.n > 1:
            blocks = _diagonalize(
                basis, q, symmetry, lambda v: (operators['rotation'](v)+operators['inverse'](v))/2,
                blocks, 'rotation')
        if symmetry.mirror is not None:
            blocks = _diagonalize(basis, q, symmetry, operators['mirror'], blocks, 'mirror')
        def longitudinal(v):
            z = operators['identity'](v).reshape(3, len(ids), -1)
            z[:2] = 0
            return z.reshape(3*len(ids), -1)
        blocks = _diagonalize(basis, q, symmetry, longitudinal, blocks, 'longitudinal')
        blocks = _gradient_sectors(solver, system, basis, q, blocks, np.mean(values[ix]))
        blocks = _diagonalize(basis, q, symmetry, operators['radial_moment'], blocks, 'spatial')

        labels = [None]*len(group)
        orders = [None]*len(group)
        partners = [None]*len(group)
        canonical_order = []
        unresolved = [None]*len(group)
        ties = []
        for members, angular, parity in sorted(blocks, key=lambda item: (item[1], -item[2])):
            # For Cnv, angular 0 (and n/2 when n is even) are 1D irreps;
            # other angular sectors are 2D E multiplets, with mirror partners.
            if symmetry.mirror is not None:
                doublet = angular != 0 and not (symmetry.n % 2 == 0 and angular == symmetry.n//2)
                label = f'{symmetry.name}:E{angular}' if doublet else f'{symmetry.name}:m{angular}:{parity:+d}'
                for member in members:
                    labels[member], partners[member] = label, parity
                    orders[member] = angular
            if len(members) > 1:
                start = len(canonical_order)
                ties.append(list(range(start, start + len(members))))
                for j in ties[-1]:
                    unresolved[j] = start
            canonical_order.extend(members)
        basis, q = basis[:, canonical_order], q[:, canonical_order]
        labels = [labels[j] for j in canonical_order]
        partners = [partners[j] for j in canonical_order]
        orders = [orders[j] for j in canonical_order]
        polarizations = [solver._polarization(solver._field_data(
            system, system.expand(basis[:, j]), values[ix[0]])['fields'])
            for j in range(len(group))]
        old_cluster, subspace_overlap = (None, None) if reference is None else _reference_cluster(
            ids, q, reference, overlap_threshold, directions[group[0]])

        # Keep every distinction made by the symmetry, gradient and moment
        # operators. Only the remaining ties admit a free choice of basis.
        if ties and reference is not None and old_cluster is not None:
            common = _common_samples(ids, q, reference)
            if common is not None:
                current, previous = common
                used = set()
                for new in ties:
                    j = new[0]
                    if any(polarizations[k] != polarizations[j] for k in new):
                        continue
                    eligible = [k for k in old_cluster if k not in used
                                and reference['labels'][k] == (labels[j], partners[j])
                                and reference['polarizations'][k] == polarizations[j]]
                    local = frame(current[:, new])
                    old = span_members(previous, local, eligible) if local is not None else None
                    if old is None:
                        continue
                    score, alignment = compare(previous[:, old], current[:, new])
                    if alignment is not None and score >= overlap_threshold:
                        used.update(old)
                        basis[:, new] = basis[:, new] @ alignment
                        q[:, new] = q[:, new] @ alignment

        # Associate projected partners with the original eigenpairs before
        # deciding whether rotations are accurate enough for returned fields.
        original_unit = _normalized(f)
        row, col = linear_sum_assignment(-abs(original_unit.conj().T @ _normalized(q))**2)
        assignment = np.empty(len(group), int)
        assignment[col] = row
        new_values = values[ix[assignment]].copy()
        # The best scalar neff near each assigned root follows a few Newton
        # steps minimizing ||Q(neff)v||; this does not average distinct roots.
        for j in range(len(group)):
            v = basis[:, j]
            for _ in range(3):
                r = system.polynomial(new_values[j]) @ v
                derivative = (system.A1 + 2*new_values[j]*system.A2) @ v
                denom = np.vdot(derivative, derivative).real
                if denom > np.finfo(float).tiny:
                    new_values[j] -= np.vdot(derivative, r)/denom
        residuals = [system.relative_residual(basis[:, j], z) for j, z in enumerate(new_values)]
        divergence = [system.divergence_residual(system.expand(basis[:, j]), z) for j, z in enumerate(new_values)]
        rotate = (np.isfinite(residuals).all() and np.isfinite(divergence).all()
                  and max(residuals) <= residual_tolerance and max(divergence) <= divergence_tolerance)
        if rotate:
            vectors[:, ix], values[ix], samples[:, ix] = basis, new_values, q
        else:
            vectors[:, ix] = original[:, assignment]
            values[ix] = values[ix[assignment]].copy()
            samples[:, ix] = f[:, assignment]
        span, _ = np.linalg.qr(q)
        closure = np.zeros(len(group))
        for name in ('rotation', 'mirror'):
            if name in operators:
                transformed = operators[name](basis)
                closure = np.maximum(closure, np.linalg.norm(
                    transformed-span @ (span.conj().T @ transformed), axis=0))
        for j, index in enumerate(group):
            symmetry_residual = float(closure[j])
            if symmetry.mirror is not None:
                reflected = operators['mirror'](basis[:, j:j+1])[:, 0]
                symmetry_residual = max(symmetry_residual, float(np.linalg.norm(reflected-partners[j]*q[:, j])))
            if symmetry.radius is not None:
                purity = operators['purity'](q[:, j], orders[j])
                symmetry_residual = max(symmetry_residual, np.sqrt(max(0., 1.-purity)))
                if orders[j] and not any(orders[k] == orders[j] and partners[k] == -partners[j]
                                         and polarizations[k] == polarizations[j] for k in range(len(group))):
                    symmetry_residual = 1.
            elif symmetry.n > 1:
                cosine = (operators['rotation'](basis[:, j:j+1])[:, 0]
                          + operators['inverse'](basis[:, j:j+1])[:, 0])/2
                angular = float(np.vdot(q[:, j], cosine).real)
                targets = np.cos(2*np.pi*np.arange(symmetry.n//2+1)/symmetry.n)
                symmetry_residual = max(symmetry_residual, float(
                    np.linalg.norm(cosine-targets[np.argmin(abs(targets-angular))]*q[:, j])))
            # An incomplete multiplet cannot be assigned a reliable symmetry
            # partner merely by taking the sign of a small expectation value.
            resolved = symmetry.mirror is not None and symmetry_residual <= symmetry_tolerance
            # Label confidence measures actual returned fields, not only the
            # ideal symmetry-adapted identification vectors.
            confidence = float(abs(np.vdot(_normalized(samples[:, index:index+1])[:, 0],
                                           _normalized(q[:, j:j+1])[:, 0]))**2)
            info[index] = dict(degenerate_cluster=group_id, cluster_size=len(group),
                unresolved_block=unresolved[j] if rotate else None,
                mesh_neff_change=drift[ix[assignment[j]]],
                candidate_tolerance=tolerance if windows is None else float(windows[np.ix_(ix, ix)].max()),
                symmetry_irrep=labels[j] if resolved else None,
                symmetry_partner=partners[j] if resolved else None,
                symmetry_resolved=bool(resolved and confidence >= 1.-symmetry_tolerance**2),
                symmetry_subspace_residual=symmetry_residual,
                azimuthal_order=orders[j] if resolved and symmetry.radius is not None else None,
                subspace_overlap=subspace_overlap,
                symmetry_projection='applied' if rotate and len(group)>1 else
                                    'residual_rejected' if not rotate and len(group)>1 else 'not_needed',
                symmetry_overlap=min(1., confidence))

    samples = _normalized(samples)
    final_pol = [solver._polarization(solver._field_data(
        system, system.expand(vectors[:, j]), values[j])['fields']) for j in range(len(values))]
    mode_ids, next_id = _continue_remesh(ids, samples, vectors, info, final_pol, directions,
                                          reference if track else None, overlap_threshold, phase_alignment)
    order = np.argsort(mode_ids, kind='stable')
    info = [info[j] for j in order]
    reference = dict(point_ids=ids, samples=samples[:, order], values=values[order], ndofs=system.ndofs,
                     labels=[(item['symmetry_irrep'], item['symmetry_partner'])
                             if item['symmetry_resolved'] else (None, None) for item in info],
                     polarizations=[final_pol[j] for j in order],
                     directions=[directions[j] for j in order], next_id=next_id,
                     clusters=[item['degenerate_cluster'] for item in info],
                     mode_ids=[mode_ids[j] for j in order])
    return values[order], vectors[:, order], info, reference
