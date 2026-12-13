"""Scaled scattering geometry must leave the polar measurement untouched."""

from types import SimpleNamespace

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
import numpy as np
import pytest

from fem.common.contracts import MeshSnapshot
from fem.scattering._polar_geometry import add_geometry, add_incident_wave
from fem.scattering.visualization import INCIDENT_COLOR


def _case(*, dielectrics=True, conductors=True):
    # A small off-axis target inside a much larger exterior. The named bore
    # is vacuum even though its region name does not imply that.
    xy = np.array(
        [
            [-200, -100],
            [200, -100],
            [200, 100],
            [31, 53],
            [35, 53],
            [31, 55],
            [37, 56],
            [37, 53],
        ]
    )
    cells = np.array([[0, 1, 2], [3, 4, 5], [0, 3, 5], [1, 2, 6]])
    facets = {"monitor": [[0, 1]]}
    if conductors:
        facets.update(pec=[[6, 7]], sibc=[[5, 6]])
    metadata = {
        "element_tags": np.array([0, int(dielectrics), 2, 3]),
        "physical_names": {0: "background", 1: "Quartz", 2: "vacuum", 3: "Bore"},
        "context": {"regions": [{}, {}, {"material": {"epsilon": 1, "mu": 1}}]},
        "boundary_facets": facets,
    }
    return SimpleNamespace(mesh_data=MeshSnapshot(xy, cells, ("x", "y"), {}, metadata))


def _polar(peak=1.0):
    figure = Figure(figsize=(6, 4))
    FigureCanvasAgg(figure)
    ax = figure.add_subplot(projection="polar")
    angles = np.linspace(0, 2 * np.pi, 361)
    ax.plot(angles, peak * (0.5 + 0.5 * np.cos(angles)))
    ax.set_ylim(bottom=0)
    return ax


@pytest.mark.parametrize("peak", [0.0, 1e-6, 2e3])
def test_overlay_keeps_data_limits_and_relative_geometry_even_at_zero_width(peak):
    case = _case()
    ax = _polar(peak)
    (line,) = ax.lines
    original = line.get_xydata().copy()
    limits = ax.get_ylim()
    assert add_geometry(ax, case)
    ax.figure.canvas.draw()
    assert list(ax.lines) == [line] and ax.get_ylim() == limits
    np.testing.assert_array_equal(line.get_xydata(), original)
    artists = {artist.get_label(): artist for artist in ax.collections}
    assert set(artists) == {"Quartz", "PEC", "SIBC"}
    for artist in artists.values():
        assert artist.get_gid() == "rcs_structure"
        assert artist.get_zorder() < min(line.get_zorder(), ax.yaxis.get_zorder())
    # All parts share one scale. Ignore the outer box when centring the group.
    xy = case.mesh_data.coordinates[3:]
    display = artists["PEC"].get_transform().transform(xy)
    projected = ax.transAxes.inverted().transform(display)
    span = np.ptp(projected, axis=0)
    np.testing.assert_allclose(projected.min(axis=0) + span / 2, [0.5, 0.5])
    np.testing.assert_allclose(projected - projected[0], (xy - xy[0]) * span[0] / 6)
    assert 0.35 < np.linalg.norm(span) < 0.5
    for artist in artists.values():
        np.testing.assert_allclose(artist.get_transform().transform(xy), display)


def test_rotated_clockwise_axes_keep_the_metal_edge_aligned_with_xy():
    ax = _polar()
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    assert add_geometry(ax, _case(dielectrics=False))
    ax.figure.canvas.draw()
    pec, sibc = ax.collections
    assert pec.get_label() == "PEC" and sibc.get_label() == "SIBC"
    # The vertical PEC edge goes towards -Y, now left on the screen.
    first, last = pec.get_transform().transform(pec.get_segments()[0])
    assert first[0] > last[0] and first[1] == pytest.approx(last[1])


@pytest.mark.parametrize("case", [None, _case(conductors=False, dielectrics=False)])
def test_no_overlay_for_missing_or_vacuum_geometry(case):
    ax = _polar()
    assert not add_geometry(ax, case)
    assert not ax.collections


@pytest.mark.parametrize("direction", [(1, 0), (-1, 0), (0, -1), (-3, 4), (4, -3)])
def test_incident_arrow_points_inward_from_upstream_without_changing_the_chart(direction):
    case = _case()
    case.direction = np.array(direction, dtype=float)
    case.direction.flags.writeable = False
    ax = _polar()
    assert add_geometry(ax, case)
    limits = ax.get_ylim()
    curve = ax.lines[0].get_xydata().copy()
    geometry = list(ax.collections)
    assert add_incident_wave(ax, case)
    ax.figure.canvas.draw()
    (arrow,) = ax.patches
    assert arrow.get_gid() == "rcs_incident"
    assert to_hex(arrow.get_facecolor()) == INCIDENT_COLOR
    # The arrowhead is closest to the origin, outside the scaled geometry.
    unit = case.direction / np.linalg.norm(case.direction)
    vertices = arrow.get_path().vertices - 0.5
    along = vertices @ unit
    assert along.min() == pytest.approx(-0.45)
    np.testing.assert_allclose(vertices[along.argmax()], -0.235 * unit, atol=1e-10)
    assert ax.get_ylim() == limits and list(ax.collections) == geometry
    np.testing.assert_array_equal(ax.lines[0].get_xydata(), curve)
    np.testing.assert_array_equal(case.direction, direction)


def test_incident_arrow_follows_rotated_axes_and_avoids_radial_labels_at_zero_width():
    ax = _polar(0)
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_rlabel_position(0)
    limits = ax.get_ylim()
    assert add_incident_wave(ax, SimpleNamespace(direction=(-1, 0)))
    ax.figure.canvas.draw()
    assert ax.get_rlabel_position() == pytest.approx(90)
    assert ax.get_ylim() == limits
    # With +X pointing north, a -X wave arrives from above the centre.
    assert np.all(ax.patches[0].get_path().vertices[:, 1] > 0.5)


@pytest.mark.parametrize("direction", [(), (0, 0), (np.nan, 1)])
def test_missing_direction_leaves_chart_untouched(direction):
    ax = _polar()
    assert not add_incident_wave(ax, SimpleNamespace(direction=direction))
    assert not ax.patches and not ax.texts
