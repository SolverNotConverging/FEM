"""Continuous axial symmetry and angular Fourier analysis on complete rings."""

import numpy as np

from fem.common import shapes


def ellipse_probes(shape):
    """Probe both sides of an almost circular ellipse, including Boolean cutouts."""
    if isinstance(shape, shapes.Difference):
        yield from ellipse_probes(shape.shape)
        yield from ellipse_probes(shape.tool)
    elif isinstance(shape, (shapes.Union, shapes.Intersection)):
        for child in shape.shapes:
            yield from ellipse_probes(child)
    elif isinstance(shape, shapes.Ellipse) and shape.radii[0] != shape.radii[1]:
        # A radius halfway between the semiaxes lies inside on one axis and
        # outside on the other. A coarse Cartesian grid can miss the difference.
        directions = np.array([[1.0, -1.0, 0.0, 0.0], [0.0, 0.0, 1.0, -1.0]])
        yield np.array(shape.center)[:, None] + np.mean(shape.radii) * directions


def bore_radius(geometry):
    """Prove circular symmetry for a centred, enclosed, concentric stack.

    Be conservative with unknown CAD, clipping, PMLs and transverse anisotropy.
    An arbitrary rectangular truncation of an open fibre is not circular.
    """
    from fem.waveguide.geometry import Circle

    if geometry.pmls:
        return None
    spans = np.array([geometry.x_span, geometry.y_span])
    center = spans.mean(axis=1)
    half = np.ptp(spans, axis=1) / 2
    for medium in [geometry.background, *(reg.material for reg in geometry.regions)]:
        if any(t[0] != t[1] for t in (medium.eps_r, medium.mu_r)):
            return None

    def disk(shape):
        if isinstance(shape, (Circle, shapes.Circle)) and not getattr(shape, "inner_radius", None):
            if np.allclose(shape.center, center, rtol=0, atol=1e-13 * min(half)):
                return shape.radius
        if isinstance(shape, shapes.Ellipse) and shape.radii[0] == shape.radii[1]:
            if np.allclose(shape.center, center, rtol=0, atol=1e-13 * min(half)):
                return shape.radii[0]
        return None

    radius = None
    for item in (*geometry.boundaries, *geometry.regions):
        shape = item.shape
        inner = outer = None
        if isinstance(shape, (Circle, shapes.Annulus)) and shape.inner_radius is not None:
            if not np.allclose(shape.center, center, rtol=0, atol=1e-13 * min(half)):
                return None
            inner = shape.inner_radius
            outer = shape.radius if isinstance(shape, Circle) else shape.outer_radius
        elif isinstance(shape, shapes.Difference):
            inner, outer = disk(shape.tool), disk(shape.shape)
            if isinstance(shape.shape, shapes.Rectangle) and np.allclose(
                shape.shape.bounds, spans.ravel(), rtol=0, atol=1e-13 * min(half)
            ):
                outer = np.inf
            if inner is None or outer is None:
                return None
        elif disk(shape) is None:
            return None

        if (
            inner is not None
            and getattr(item, "kind", None) in ("pec", "pmc", "impedance")
            and outer >= np.linalg.norm(half)
            and inner <= min(half)
        ):
            radius = inner
    return radius


def ring_operators(system, center, radius, probe, finder):
    """Evaluate E in a cylindrical frame. FFT orders include both angular signs."""
    ntheta = 96
    g, w = np.polynomial.legendre.leggauss(24)
    radii = (g + 1) * radius / 2
    theta = 2 * np.pi * np.arange(ntheta) / ntheta
    cs, sn = np.cos(theta), np.sin(theta)
    xy = (
        center[:, None, None]
        + np.outer(radii, np.ones(ntheta))[None, :, :] * np.array([cs, sn])[:, None, :]
    )
    valid = (finder(*xy) >= 0).all(axis=1)
    if not valid.any():
        from fem.waveguide.exceptions import ConfigurationError

        raise ConfigurationError("No complete interior rings for circular mode identification.")
    ids = np.arange(len(g) * ntheta).reshape(-1, ntheta)[valid].ravel()
    evaluate = probe(system, xy[:, valid].reshape(2, -1))
    weights = np.sqrt(w[valid] * radii[valid] / radius)
    angular = np.abs(np.fft.fftfreq(ntheta, 1 / ntheta)).round().astype(int)

    def sample(v):
        ex, ey, ez = (evaluate @ v).reshape(3, -1, ntheta, v.shape[1])
        e = np.stack(
            [cs[:, None] * ex + sn[:, None] * ey, -sn[:, None] * ex + cs[:, None] * ey, ez]
        )
        return (e * weights[None, :, None, None]).reshape(3 * len(ids), -1)

    # A noncommensurate rotation tests closure of a candidate doublet.
    # Mirror parity alone can pair different radial functions at the same m.
    shift = np.exp(-2j * np.pi * ((np.sqrt(5.0) - 1.0) / 2.0) * np.fft.fftfreq(ntheta, 1 / ntheta))

    def rotation(v):
        e = sample(v).reshape(3, -1, ntheta, v.shape[1])
        return np.fft.ifft(np.fft.fft(e, axis=2) * shift[:, None], axis=2).reshape(3 * len(ids), -1)

    def angular_action(v):
        e = sample(v).reshape(3, -1, ntheta, v.shape[1])
        return np.fft.ifft(np.fft.fft(e, axis=2) * angular[:, None], axis=2).reshape(
            3 * len(ids), -1
        )

    def mirror(v):
        e = sample(v).reshape(3, -1, ntheta, v.shape[1])
        e = e[:, :, (ntheta // 2 - np.arange(ntheta)) % ntheta, :]
        e[1] *= -1
        return e.reshape(3 * len(ids), -1)

    def purity(q, m=None):
        power = abs(np.fft.fft(q.reshape(3, -1, ntheta), axis=2)) ** 2
        distribution = np.bincount(angular, weights=power.sum(axis=(0, 1)))
        if m is None:
            return int(np.argmax(distribution)), float(distribution.max() / power.sum())
        return float(distribution[m] / power.sum())

    def radial(v):
        data = sample(v).reshape(3, -1, ntheta, v.shape[1])
        return (data * (radii[valid] / radius)[None, :, None, None] ** 2).reshape(3 * len(ids), -1)

    return ids, dict(
        identity=sample,
        angular=angular_action,
        rotation=rotation,
        mirror=mirror,
        radial_moment=radial,
        purity=purity,
    )
