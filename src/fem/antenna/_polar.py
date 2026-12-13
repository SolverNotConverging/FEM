"""One-degree cuts of the coherent far field, independent of Qt and VTK."""

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from fem.common.errors import ConfigurationError
from fem.common.validation import finite_real, positive_real

from .visualization import PATTERNS


PLANES = ("XY", "XZ", "YZ", "Custom")
QUANTITIES = ("dBi", "linear")


def directions(plane, azimuth=0.0):
    """Return 361 angles in radians and Cartesian unit vectors, including closure.

    XY runs from +X toward +Y. Vertical cuts run from +Z toward the
    selected azimuth, measured in degrees from +X toward +Y.
    """
    if plane not in PLANES:
        raise ConfigurationError("Choose XY, XZ, YZ or a Custom vertical cut.")
    angles = np.deg2rad(np.arange(361))
    c, s = np.cos(angles), np.sin(angles)
    zeros = np.zeros_like(c)
    if plane == "XY":
        rays = np.column_stack((c, s, zeros))
    elif plane == "XZ":
        rays = np.column_stack((s, zeros, c))
    elif plane == "YZ":
        rays = np.column_stack((zeros, s, c))
    else:
        phi = np.deg2rad(finite_real(azimuth, "azimuth") % 360)
        rays = np.column_stack((s * np.cos(phi), s * np.sin(phi), c))
    # Exact principal directions also keep the two ends of a deep null identical.
    rays[abs(rays) < 1e-15] = 0.0
    return angles, rays


def _note(ax, text, offset, *, color="#41596e", size=9, weight="normal"):
    # Keep the chart as tall as possible in a short, wide results pane. Use
    # point offsets so the readout also stays together in a resized or saved plot.
    ax.annotate(
        text,
        (1, 0.5),
        xycoords="axes fraction",
        xytext=(72, offset),
        textcoords="offset points",
        ha="left",
        va="center",
        color=color,
        fontsize=size,
        fontweight=weight,
    )


def _axes(component, plane, azimuth, frequency):
    fig = Figure(figsize=(8.2, 5.3), layout="compressed", facecolor="white")
    ax = fig.add_subplot(projection="polar")
    label = f"{plane} plane"
    if plane == "XY":
        cardinal = ("+X", "+Y", "−X", "−Y")
    else:
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        if plane == "Custom":
            az = azimuth % 360
            label = f"φ = {az:g}°"
            cardinal = ("+Z", f"φ {az:g}°", "−Z", f"φ {(az + 180) % 360:g}°")
        else:
            cardinal = ("+Z", f"+{plane[0]}", "−Z", f"−{plane[0]}")
    _note(ax, component, 51, color="#16344c", size=13, weight="bold")
    _note(ax, f"{label}   ·   {frequency / 1e9:.6g} GHz", 33)
    labels = [f"{angle}°" for angle in range(0, 360, 30)]
    horizontal = (0, 6) if plane == "XY" else (3, 9)
    for i, direction in enumerate(cardinal):
        labels[3 * i] += ("\n" if 3 * i in horizontal else "  ") + direction
    ax.set_thetagrids(range(0, 360, 30), labels)
    ax.tick_params(axis="x", colors="#50677c", labelsize=9, pad=3)
    for i in horizontal:
        ax.xaxis.get_major_ticks()[i].set_pad(14 if plane == "Custom" else 8)
    ax.tick_params(axis="y", colors="#41596e", labelsize=8)
    ax.spines["polar"].set_color("#90a7b9")
    ax.set_facecolor("#f8fbfd")
    ax.set_axisbelow(False)
    ax.grid(color="#b3c6d4", linewidth=0.7, alpha=0.6)
    for tick in ax.get_xticklabels()[::3]:
        tick.set(color="#173c5c", fontweight="bold")
    for spoke in ax.get_xgridlines()[::3]:
        spoke.set(color="#8eaabd", linewidth=0.9)
    return fig, ax


def _scale(values, unit):
    if unit == "linear":
        ticks = MaxNLocator(nbins=5, steps=(1, 2, 2.5, 5, 10)).tick_values(0, 1.04 * values.max())
        return values, ticks
    # Plot absolute dBi. Keep the original ratios (including exact nulls)
    # for the readout, clipping only the drawn curve to a 40 dB window.
    db = np.full(values.shape, -np.inf)
    np.log10(values, where=values > 0, out=db)
    db *= 10
    top = 5 * np.ceil((db.max() + 0.5) / 5)
    ticks = np.linspace(top - 40, top, 9)
    return np.maximum(db, ticks[0]), ticks


def plot_pattern(data, component, quantity, plane, azimuth, frequency):
    """Plot a cached far-field cut at frequency in Hz, with azimuth in degrees."""
    if component not in PATTERNS or PATTERNS[component] not in data:
        raise ConfigurationError("Choose a sampled Directivity, Gain or Realized gain pattern.")
    unit = "dBi" if quantity in (None, "dB") else quantity
    if unit not in QUANTITIES:
        raise ConfigurationError("Choose dBi or linear power ratios.")
    frequency = positive_real(frequency, "frequency")
    angles, _ = directions(plane, azimuth)
    values = np.asarray(data[PATTERNS[component]])
    if values.shape != angles.shape or values.dtype.kind not in "iuf" or np.any(values < 0):
        raise ConfigurationError("A far-field cut needs 361 nonnegative real power ratios.")
    fig, ax = _axes(component, plane, azimuth, frequency)
    if not np.isfinite(values).all() or not np.any(values):
        ax.set_yticks([])
        ax.xaxis.grid(False)
        _note(ax, "No measurable power\nin this cut", -8)
        return fig

    radius, ticks = _scale(values, unit)
    labels = [f"{v:.4g}" if unit == "linear" or v % 10 == 0 else "" for v in ticks[1:-1]]
    ax.set_yticks(ticks[1:-1], labels)
    ax.set_ylim(ticks[0], ticks[-1])
    ax.set_rlabel_position(45)
    for tick in ax.get_yticklabels():
        tick.set_bbox(dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.6))
    ax.fill_between(angles, ticks[0], radius, color="#128d95", alpha=0.12, linewidth=0)
    ax.plot(angles, radius, color="#00777e", linewidth=2, label=component)

    def readout(i):
        if unit == "linear":
            return f"{values[i]:.4g}"
        return f"{10 * np.log10(values[i]):.2f} dBi" if values[i] else "−∞ dBi"

    def format_coord(theta, r):
        i = round(np.rad2deg(theta)) % 360
        return f"{i}°   {component} {readout(i)}"

    ax.format_coord = format_coord
    peaks = np.flatnonzero(np.isclose(values[:-1], values.max(), rtol=1e-10, atol=0))
    summary = "Cut peak"
    if len(peaks) == 360:
        summary = "Uniform in this cut"
    elif 0 < len(peaks) <= 2:
        ax.scatter(
            angles[peaks], radius[peaks], color="#d26122", edgecolors="white", s=40, zorder=4
        )
        summary = "Peak at " + " and ".join(f"{i}°" for i in peaks)
    _note(ax, summary, 4)
    _note(ax, readout(values.argmax()), -16, color="#00777e", size=15, weight="bold")
    _note(ax, f"Scale   {ticks[0]:.4g} to {ticks[-1]:.4g} {unit}", -47)
    return fig
