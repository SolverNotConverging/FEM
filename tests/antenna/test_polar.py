"""Numerical conventions and rendering of far-field plane cuts."""

from threading import Event
from types import SimpleNamespace

from matplotlib.backends.backend_agg import FigureCanvasAgg
import numpy as np
import pytest

from fem.antenna._polar import directions, plot_pattern
from fem.common._view_patterns import _evaluate
from fem.common.errors import ConfigurationError


@pytest.mark.parametrize(
    "plane, zero, quarter",
    [
        ("XY", (1, 0, 0), (0, 1, 0)),
        ("XZ", (0, 0, 1), (1, 0, 0)),
        ("YZ", (0, 0, 1), (0, 1, 0)),
    ],
)
def test_principal_cuts_have_361_unit_rays_with_exact_closure(plane, zero, quarter):
    theta, rays = directions(plane)
    np.testing.assert_allclose(np.rad2deg(theta), np.arange(361))
    np.testing.assert_allclose(np.linalg.norm(rays, axis=1), 1)
    np.testing.assert_array_equal(rays[[0, 90]], [zero, quarter])
    np.testing.assert_allclose(rays[180:360], -rays[:180], atol=1e-15)
    np.testing.assert_array_equal(rays[360], rays[0])


def test_custom_vertical_cut_follows_azimuth_from_positive_x():
    theta, rays = directions("Custom", -30)
    np.testing.assert_allclose(rays[:, 2], np.cos(theta), atol=1e-15)
    np.testing.assert_allclose(rays[90], [np.sqrt(3) / 2, -0.5, 0])
    np.testing.assert_allclose(rays[270], -rays[90])
    np.testing.assert_array_equal(directions("Custom", 330)[1], rays)
    np.testing.assert_array_equal(directions("Custom", 0)[1], directions("XZ")[1])
    np.testing.assert_array_equal(directions("Custom", 90)[1], directions("YZ")[1])
    with pytest.raises(ConfigurationError, match="azimuth"):
        directions("Custom", float("inf"))
    with pytest.raises(ConfigurationError, match="cut"):
        directions("unknown")


class Dipole:
    """A z-directed dipole with radiation and mismatch losses."""

    def far_field(self, rays):
        directivity = 1.5 * np.sum(rays[:, :2] ** 2, axis=1)
        return SimpleNamespace(
            directivity=directivity, gain=0.5 * directivity, realized_gain=0.2 * directivity
        )


@pytest.mark.parametrize(
    "component, peak", [("Directivity", 1.5), ("Gain", 0.75), ("Realized gain", 0.3)]
)
def test_cached_ratios_and_absolute_dbi_have_correct_peaks_and_nulls(component, peak):
    theta, rays = directions("XZ")
    cache = _evaluate(Dipole(), rays, Event())
    expected = peak * np.sin(theta) ** 2
    with np.errstate(divide="raise", invalid="raise"):
        fig = plot_pattern(cache, component, "dBi", "XZ", 0, 2.45e9)
        FigureCanvasAgg(fig).draw()
    ax = fig.axes[0]
    assert ax.name == "polar" and ax.get_theta_direction() == -1
    assert ax.get_theta_offset() == pytest.approx(np.pi / 2)
    readout = " ".join(t.get_text() for t in ax.texts)
    assert all(t in readout for t in (component, "dBi", "2.45 GHz", "XZ"))
    curve = ax.lines[0]
    np.testing.assert_array_equal(curve.get_xdata(), theta)
    radius = curve.get_ydata()
    assert np.isfinite(radius).all()
    lo, hi = ax.get_ylim()
    assert hi - lo == 40
    assert radius[0] == radius[180] == radius[360] == lo
    np.testing.assert_allclose(radius[[90, 270]], 10 * np.log10(peak))
    assert "−∞ dBi" in ax.format_coord(0, lo)
    assert "270°" in ax.format_coord(-np.pi / 2, hi)
    assert "90° and 270°" in readout
    # Switching scale must reuse the original linear ratios.
    linear = plot_pattern(cache, component, "linear", "XZ", 0, 2.45e9).axes[0]
    assert linear.get_ylim()[0] == 0
    np.testing.assert_allclose(linear.lines[0].get_ydata(), expected, atol=1e-15)


def test_xy_orientation_and_custom_azimuth_labels():
    xy = _evaluate(Dipole(), directions("XY")[1], Event())
    fig = plot_pattern(xy, "Gain", "linear", "XY", 0, 1e9)
    ax = fig.axes[0]
    assert ax.get_theta_offset() == 0 and ax.get_theta_direction() == 1
    assert any("Uniform" in t.get_text() for t in ax.texts)
    assert "+X" in ax.get_xticklabels()[0].get_text()
    assert "+Y" in ax.get_xticklabels()[3].get_text()
    vertical = _evaluate(Dipole(), directions("Custom", 37.5)[1], Event())
    fig = plot_pattern(vertical, "Realized gain", "dBi", "Custom", 37.5, 2.45e9)
    ax = fig.axes[0]
    labels = [tick.get_text() for tick in ax.get_xticklabels()]
    assert "+Z" in labels[0] and "−Z" in labels[6]
    assert "37.5°" in labels[3] and "217.5°" in labels[9]
    fig.set_dpi(100)
    canvas = FigureCanvasAgg(fig)
    for width, height in ((800, 280), (1100, 600)):
        fig.set_size_inches(width / 100, height / 100)
        canvas.draw()
        assert ax.bbox.height >= height - 70
        right = max(t.get_window_extent().x1 for t in ax.get_xticklabels())
        for text in ax.texts:
            box = text.get_window_extent()
            assert right < box.x0 < box.x1 <= width
            assert 0 < box.y0 < box.y1 <= height


@pytest.mark.parametrize("value", [0, np.nan, np.inf])
def test_zero_or_undefined_power_has_no_fictitious_lobe(value):
    data = {"gain": np.full(361, value)}
    with np.errstate(all="raise"):
        fig = plot_pattern(data, "Gain", "dBi", "YZ", 0, 1e9)
    ax = fig.axes[0]
    assert not ax.lines
    assert any("No measurable power" in t.get_text() for t in ax.texts)


def test_wrong_sample_count_component_or_quantity_is_rejected():
    with pytest.raises(ConfigurationError, match="361"):
        plot_pattern({"gain": np.ones(360)}, "Gain", "dBi", "XY", 0, 1e9)
    with pytest.raises(ConfigurationError, match="pattern"):
        plot_pattern({}, "Total E", "dBi", "XY", 0, 1e9)
    with pytest.raises(ConfigurationError, match="linear"):
        plot_pattern({"gain": np.ones(361)}, "Gain", "phase", "XY", 0, 1e9)
