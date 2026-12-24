"""Scaled XY geometry for the two-dimensional scattering-width plot."""

from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.patches import FancyArrowPatch
from matplotlib.patheffects import withStroke
from matplotlib.transforms import Affine2D
import numpy as np

from fem.common._pattern_geometry import _volume_regions
from fem.scattering.visualization import INCIDENT_COLOR


def add_incident_wave(ax, case) -> bool:
    """Draw the propagation direction from upstream towards the scatterer."""
    direction = np.asarray(getattr(case, "direction", ()), dtype=float)
    if direction.shape != (2,) or not np.isfinite(direction).all() or not direction.any():
        return False
    bearing = np.arctan2(direction[1], direction[0])
    theta = ax.get_theta_offset() + ax.get_theta_direction() * bearing
    unit = np.array([np.cos(theta), np.sin(theta)])
    # The upstream arrow sits opposite the propagation angle. Move only
    # the tick labels if that ray would pass through the radial scale.
    labels = ax.get_rlabel_position()
    if abs((np.degrees(bearing) - labels) % 360 - 180) < 20:
        ax.set_rlabel_position((labels + 90) % 360)
    ax.add_artist(
        FancyArrowPatch(
            0.5 - 0.45 * unit,
            0.5 - 0.235 * unit,
            transform=ax.transAxes,
            gid="rcs_incident",
            shrinkA=0,
            shrinkB=0,
            arrowstyle="simple,tail_width=0.24,head_width=0.78,head_length=0.72",
            mutation_scale=14,
            facecolor=INCIDENT_COLOR,
            edgecolor=ax.get_facecolor(),
            linewidth=1,
            zorder=2.5,
        )
    )
    # Keep the label upright even when the propagation direction reverses.
    tilt = (theta + np.pi / 2) % np.pi - np.pi / 2
    ax.annotate(
        "Incident",
        0.5 - 0.35 * unit,
        xycoords=ax.transAxes,
        xytext=(-9 * np.sin(tilt), 9 * np.cos(tilt)),
        textcoords="offset points",
        ha="center",
        va="center",
        rotation=np.degrees(tilt),
        fontsize=9,
        color=INCIDENT_COLOR,
        path_effects=[withStroke(linewidth=2.5, foreground=ax.get_facecolor())],
        zorder=2.5,
    )
    return True


def add_geometry(ax, case) -> bool:
    """Centre the physical scatterers together, independent of the radial scale."""
    mesh = getattr(case, "mesh_data", None)
    if mesh is None or mesh.coordinates.shape[1] != 2:
        return False

    from fem.common._mesh_display import sample_edges, triangulate
    geometry = mesh.metadata.get("geometry")
    bounds = []
    artists = []
    axis_layer = min(ax.xaxis.get_zorder(), ax.yaxis.get_zorder())
    palette = ("#adc9db", "#a3c9bf", "#c9b5d5")
    colors = {}
    for _, name, cells in _volume_regions(mesh):
        vertices, faces, _ = triangulate(mesh.coordinates, cells, geometry)
        polygons = vertices[faces]
        bounds.append(polygons.reshape(-1, 2))
        color = colors.setdefault(name, palette[len(colors) % len(palette)])
        artists.append(
            PolyCollection(
                polygons,
                facecolors=color,
                edgecolors="none",
                antialiased=False,
                label=name,
                zorder=axis_layer - 0.2,
            )
        )
    facets = mesh.metadata.get("boundary_facets", {})
    for kind, color in (("pec", "#b96109"), ("sibc", "#566884")):
        edges = np.asarray(facets.get(kind, ()), dtype=int)
        if edges.size:
            segments = sample_edges(mesh.coordinates, edges, geometry)
            bounds.append(segments.reshape(-1, 2))
            artists.append(
                LineCollection(
                    segments,
                    colors=color,
                    linewidths=1.6,
                    capstyle="round",
                    label=kind.upper(),
                    zorder=axis_layer - 0.1,
                )
            )
    if not artists:
        return False

    points = np.concatenate(bounds)
    lo, hi = points.min(axis=0), points.max(axis=0)
    diagonal = np.hypot(*(hi - lo))
    if not diagonal:
        return False
    # An affine map keeps straight edges straight across the polar seam.
    # A diagonal of 42.5% of the chart diameter matches the 3D overlay.
    transform = (
        Affine2D()
        .translate(*(-(lo + hi) / 2))
        .scale(1, ax.get_theta_direction())
        .rotate(ax.get_theta_offset())
        .scale(0.425 / diagonal)
        .translate(0.5, 0.5)
        + ax.transAxes
    )
    for artist in artists:
        artist.set_gid("rcs_structure")
        artist.set_transform(transform)
        ax.add_collection(artist, autolim=False)
    return True
