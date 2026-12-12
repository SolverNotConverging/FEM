"""Physical port coordinates, separate from the roots of the propagation pencil."""

import numpy as np
from scipy.linalg import eigh

from fem.common.constants import ETA_0
from fem.common.errors import ConfigurationError
from .core import clusters, default_gap, frame, hermitian, normalize
from .gradients import longitudinal_blocks


def _whiten(columns, power):
    values, vectors = eigh(hermitian(columns.conj().T @ power @ columns))
    if values[0] <= max(0.0, values[-1] * 1e-10):
        raise ConfigurationError("Port channels have a singular or indefinite real power overlap.")
    return columns @ (vectors / np.sqrt(values)) @ vectors.conj().T


def _orient(modes, dx, k0, eps, mu, axis):
    weights = dx.ravel() / k0**2

    def field(name):
        return np.column_stack([m.fields.component(name) for m in modes])

    e = [field(k) for k in ("Ex", "Ey", "Ez")]
    h = [ETA_0 * field(k) for k in ("Hx", "Hy", "Hz")]
    flux = (
        h[1].conj().T @ (weights[:, None] * e[0]) - h[0].conj().T @ (weights[:, None] * e[1])
    ) / (2 * ETA_0)
    power = hermitian(flux)
    n = np.array([m.neff for m in modes])
    moments = np.stack([weights @ e[0], weights @ e[1]])
    unit = _whiten(np.eye(len(n)), power)
    # The polar factor orients a fundamental pair even if the solver returned
    # nonorthogonal linear combinations and arbitrary complex phases.
    if len(n) == 2 and len({m.polarization for m in modes}) == 1:
        u, s, vh = np.linalg.svd(moments @ unit)
        scale = sum(abs(weights) @ np.linalg.norm(a @ unit, axis=1) for a in e[:2])
        if s[-1] > max(s[0] * 1e-4, scale * 1e-3):
            return unit @ vh.conj().T @ u.conj().T @ axis, [(2, "transverse_moments")]

    blocks = longitudinal_blocks(
        e,
        h,
        n,
        k0,
        (np.repeat(eps, dx.shape[1]),) * 2,
        (np.repeat(mu, dx.shape[1]),) * 2,
        abs(weights),
    )
    transform = np.column_stack([_whiten(block, power) for block in blocks])
    # Higher-order modes can have zero mean. Use their low spatial moments.
    xy = np.array(modes[0].fields.coordinates)
    x, y = (xy - xy.mean(axis=1, keepdims=True)) / np.ptp(xy, axis=1, keepdims=True)
    tests = np.stack([np.ones_like(x), x, y, x * y, x * x, y * y])
    obs = np.vstack([(tests * weights) @ a @ transform for a in (*e, *h)])
    pivot = obs[np.argmax(abs(obs), axis=0), np.arange(len(n))]
    # A singleton is already distinguished. Only transport the remaining
    # higher-dimensional blocks, independently of one another.
    parts = [
        (b.shape[1], "unresolved" if b.shape[1] > 1 else "longitudinal_gradient") for b in blocks
    ]
    return transform * np.exp(-1j * np.angle(pivot)), parts


def port_gap(config, order):
    if config is not None and config.degeneracy_tolerance != "auto":
        return config.gap(order)
    return 1e-3 if order == 1 else default_gap(order)


def port_basis(modes, system, eps, mu, gap, axis=None):
    """Return the native-from-channel transform and the basis choice at each rank."""
    transform = np.eye(len(modes), dtype=complex)
    methods = ["native"] * len(modes)
    blocks = []
    if axis is None:
        rotation = np.eye(2)
    else:
        u, v = axis
        rotation = np.array([[u, -v], [v, u]])
    # Include a larger first-order mesh split in the trial window. Distinct
    # propagation constants are retained in the boundary operator throughout.
    groups = clusters([m.neff for m in modes], gap, [m.metadata["direction"] for m in modes])
    for group in groups:
        if len(group) == 1 or modes[group[0]].metadata["classification"] != "propagating":
            blocks.append(tuple(group))
            continue
        block, parts = _orient(
            [modes[j] for j in group], system.basis.dx, system.k0, eps, mu, rotation
        )
        transform[np.ix_(group, group)] = block
        offset = 0
        for width, method in parts:
            members = tuple(group[offset : offset + width])
            blocks.append(members)
            for j in members:
                methods[j] = method
            offset += width
    return transform, methods, tuple(blocks)


def follow_channels(previous, current, port, weights, config):
    """Continue physical channels, including unresolved power-normalized spans."""
    from dataclasses import replace
    from fem.common._modal_pml import weighted_field_samples
    from .continuation import advance
    from .reference import points, sample_indices, validate_reference

    validate_reference(previous, current)
    if (
        previous.metadata.get("port_name") != port.name
        or previous.metadata.get("port_position") != port.position
    ):
        raise ConfigurationError("The reference must belong to the same numerical port.")
    target = np.ones(len(weights), bool)

    def columns(case):
        source = np.ones(len(points(case)), bool)
        indices = sample_indices(case, current, target, source)
        native = weighted_field_samples(
            case, target, weights, normalize=False, sample_indices=indices
        )
        transform = case.metadata["channel_transform"]
        dominant = np.argmax(abs(transform), axis=0)
        sectors = [(case[i].classification, case[i].polarization) for i in dominant]
        return native @ transform, sectors

    old, sectors = columns(previous)
    new, current_sectors = columns(current)
    state = normalize(old), list(range(len(previous))), sectors
    groups = [list(group) for group in current.metadata["channel_blocks"]]
    rows, _, _ = advance(
        state,
        normalize(new),
        groups,
        current_sectors,
        config.overlap_threshold,
        len(previous),
        phase_alignment=config.phase_alignment,
    )
    methods = list(current.metadata["channel_methods"])
    transform = current.metadata["channel_transform"].copy()
    perm = [None] * len(current)
    overlaps = [None] * len(current)
    for group in groups:
        if current_sectors[group[0]][0] != "propagating":
            continue
        first = rows[group[0]]
        keys = list(first["branch_ids"])
        if (
            len(group) > 1
            and first["subspace_overlap"] is not None
            and (
                first["tracking_status"] == "subspace"
                or all(methods[j] == "unresolved" for j in group)
            )
        ):
            # Both sets of incoming channels are already power orthonormal.
            # The polar factor of the cross Gram minimizes the field distance
            # over unitaries, preserving power and the exact DtN operator.
            if len(keys) != len(group) or max(keys) >= min(len(previous), len(current)):
                continue
            if any(current_sectors[i][0] != "propagating" for i in keys):
                continue
            unitary = frame(new[:, group].conj().T @ old[:, keys])
            if unitary is None:
                continue
            transform[:, group] = transform[:, group] @ unitary
            for i, j in zip(keys, group, strict=True):
                perm[i] = j
                methods[j] = "procrustes"
                overlaps[i] = first["subspace_overlap"]
            continue
        for j in group:
            row = rows[j]
            i = row["mode_id"]
            if (
                i is not None
                and i < min(len(previous), len(current))
                and current_sectors[i][0] == "propagating"
            ):
                perm[i] = j
                overlaps[i] = row["tracking_overlap"]
                if port.polarization_axis is None:
                    transform[:, j] *= row["tracking_phase"]
    if port.mode > len(perm) or perm[port.mode - 1] is None:
        raise ConfigurationError(
            f"Cannot follow {port.name} channel {port.mode} at {current.frequency:g} Hz. "
            "Check cutoff, retain more modes or reduce the sweep step."
        )
    unused = iter(i for i in range(len(current)) if i not in perm)
    indices = [next(unused) if j is None else j for j in perm]
    for i, j in enumerate(indices):
        if methods[j] == "native" and (i != j or transform[i, j] != 1):
            methods[j] = "tracked"
    return replace(
        current,
        metadata={
            **current.metadata,
            "channel_transform": transform[:, indices],
            "channel_methods": tuple(methods[j] for j in indices),
            "channel_blocks": tuple(tuple(indices.index(j) for j in group) for group in groups),
            "channel_tracking_overlap": tuple(overlaps),
            "channel_reference_frequency": previous.frequency,
        },
    )
