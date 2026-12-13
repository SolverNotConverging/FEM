"""Unshielded wave ports on a straight line with a finite ground plane."""

import numpy as np
import pytest

import fem
from fem.common.shapes import Box, Circle, Rectangle, Sheet


LENGTH = 0.020
FREQ = 2.45e9
WINDOW = Rectangle(bounds=((-0.0225, 0.0225), (0, 0.020)))


def _line(*, strip=True, ground=True):
    solver = fem.AntennaSolver3D(frequency=FREQ, pml_layers=2, pml_distance=0.015)
    x, y = (0, LENGTH), (-0.029, 0.029)
    if ground:
        solver.add_geometry(shape=Box(bounds=(x, y, (-0.0002, 0))), material=fem.materials.PEC)
    solver.add_geometry(
        shape=Box(bounds=(x, y, (0, 0.0016))), material=fem.Material(name="FR-4", epsilon=4.4)
    )
    if strip:
        profile = Rectangle(bounds=(x, (-0.0015, 0.0015)))
        solver.add_geometry(
            shape=Sheet(shape=profile, axis="z", position=0.0016), material=fem.materials.PEC
        )
    return solver


def _port(solver, name="in", position=0, aperture=WINDOW, **kwargs):
    solver.add_waveguide_port(
        name=name,
        axis="x",
        position=position,
        cross_section=aperture,
        microstrip=True,
        num_modes=3,
        amplitude=float(name == "in"),
        **kwargs,
    )


def test_microstrip_requires_an_independent_rectangular_window():
    solver = _line()
    with pytest.raises(fem.ConfigurationError, match="rectangle"):
        _port(solver, aperture=Circle(center=(0, 0), radius=0.01))
    with pytest.raises(fem.ConfigurationError, match="polarization"):
        _port(solver, polarization_axis=(1, 0))
    _port(solver)
    with pytest.raises(fem.GeometryError, match="overlap"):
        _port(solver, "copy")


@pytest.mark.gmsh
@pytest.mark.parametrize(
    "options,position,message",
    [
        ({"strip": False}, 0, "strip inside"),
        ({"ground": False}, 0, "ground along"),
        ({}, LENGTH / 2, "end of the substrate"),
    ],
)
def test_microstrip_rejects_incomplete_or_interior_feeds(options, position, message):
    solver = _line(**options)
    _port(solver, position=position)
    solver.mesh(max_element_size=0.010, element_order=1)
    with pytest.raises(fem.GeometryError, match=message):
        solver.solve_port_modes(port="in")


@pytest.mark.gmsh
def test_dominant_mode_stays_on_the_line_when_the_window_grows():
    indices = []
    for aperture in (WINDOW, Rectangle(bounds=((-0.027, 0.027), (0, 0.024)))):
        solver = _line()
        _port(solver, aperture=aperture)
        solver.mesh(max_element_size=0.01, element_order=2)
        modes = solver.solve_port_modes(port="in", backend="scipy")
        assert [m.metadata["classification"] for m in modes] == [
            "propagating",
            "evanescent",
            "evanescent",
        ]
        assert modes.metadata["port_microstrip"] and not modes.metadata["port_has_backing"]
        boundaries = modes.mesh_data.metadata["boundary_facets"]
        assert len(boundaries["pmc"]) and len(boundaries["pec"])
        fields = modes[0].fields
        y, z = fields.coordinates
        field = fields.quantity("E", "magnitude")
        outer = (abs(y) > 0.018) | (z > 0.016)
        assert np.max(field[outer]) < 0.05 * np.max(field)
        indices.append(modes[0].neff.real)
    assert 1.7 < indices[0] < 1.95
    assert indices[0] == pytest.approx(indices[1], rel=0.01)


@pytest.mark.gmsh
@pytest.mark.slow
def test_through_line_drives_both_ends_with_opposite_normals():
    solver = _line()
    _port(solver)
    _port(solver, "out", LENGTH)
    solver.mesh(max_element_size=0.007, element_order=1)
    result = solver.solve(backend="cpu", max_refinements=0)
    s = result.s_parameters
    np.testing.assert_allclose(s, s.T, atol=1e-5)
    expected = np.exp(-2j * np.pi * FREQ * result.port_modes["in"][0].neff * LENGTH / fem.C_0)
    assert abs(s[1, 0]) > 0.95
    assert abs(s[1, 0] - expected) < 0.12
    assert result.metadata["surface_loss_w"] == 0
    assert 0 <= result.metadata["port_rear_power_w"] < 0.01
    groups = result.mesh_data.metadata["boundary_facets"]
    for name in ("in", "out"):
        assert len(groups[f"port:{name}"]) == len(groups[f"port_rear:{name}"]) > 0
