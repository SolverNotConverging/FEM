"""Circular guides with an explicit fill inside a coaxial conducting cylinder."""

import numpy as np
import pytest
from scipy.special import jnp_zeros

import fem


pytestmark = pytest.mark.gmsh
RADIUS = 9e-3
CENTER = (3e-3, -4e-3)
SECTION = fem.shapes.Circle(center=CENTER, radius=RADIUS)
FC = jnp_zeros(1, 1)[0] * fem.C_0 / (2 * np.pi * RADIUS)


def _guide(*, inset=0.1e-3, height=0.01, frequency=8e9, fill=fem.materials.vacuum, wall=True):
    solver = fem.AntennaSolver3D(frequency=frequency, pml_layers=2)
    if wall:
        solver.add_geometry(
            shape=fem.shapes.Cylinder(center=CENTER, radius=10e-3, z_range=(0, height)),
            material=fem.materials.PEC,
        )
    solver.add_geometry(
        shape=fem.shapes.Cylinder(center=CENTER, radius=RADIUS, z_range=(inset, height - inset)),
        material=fill,
    )
    return solver


def _port(solver, position, name="in", aperture=SECTION):
    solver.add_waveguide_port(
        name=name,
        axis="z",
        position=position,
        cross_section=aperture,
        num_modes=2,
        amplitude=float(name == "in"),
    )


@pytest.mark.parametrize("inset, height", [(0, 0.02), (0.1e-3, 0.01)])
def test_vacuum_te11_pair_below_cutoff_at_either_end(inset, height, tmp_path):
    solver = _guide(inset=inset, height=height)
    _port(solver, inset)
    _port(solver, height - inset, "out")
    mesh = solver.mesh(max_element_size=0.01, element_order=1)
    expected = -1j * np.sqrt((FC / 8e9) ** 2 - 1)
    for port in ("in", "out"):
        modes = solver.solve_port_modes(port=port, backend="scipy")
        assert solver.mesh_data is mesh
        assert modes.metadata["port_has_backing"] == bool(inset)
        assert len(modes.mesh_data.elements) > 200
        assert all(mode.metadata["classification"] == "evanescent" for mode in modes[:2])
        np.testing.assert_allclose(modes.neff[:2], expected, rtol=0.02)
        saved = fem.load(modes.save(tmp_path / f"{port}.h5"))
        assert saved.metadata["port_has_backing"] == bool(inset)
        np.testing.assert_allclose(saved.neff, modes.neff)
    message = "below cutoff" if inset else "conducting backing"
    with pytest.raises((fem.ConfigurationError, fem.GeometryError), match=message):
        solver.solve(backend="scipy", max_refinements=0)


@pytest.mark.parametrize("geometry_order", [1, 2, 3])
def test_capped_circular_guide_above_cutoff_transmits_power(geometry_order):
    solver = _guide(frequency=12e9)
    _port(solver, 0.0001)
    _port(solver, 0.0099, "out")
    solver.mesh(max_element_size=0.01, element_order=1, geometry_order=geometry_order)
    result = solver.solve(backend="scipy", max_refinements=0)
    assert result.mesh_data.info["geometry_order"] == geometry_order
    assert result.port_modes["in"].mesh_data.info["geometry_order"] == geometry_order
    expected = np.sqrt(1 - (FC / 12e9) ** 2)
    np.testing.assert_allclose(result.port_modes["in"].neff[:2], expected, rtol=0.02)
    assert abs(result.s_parameters[1, 0]) > 0.99
    assert abs(result.s_parameters[0, 0]) < 0.02
    assert result.radiated_power == pytest.approx(0, abs=1e-10)


def test_flush_preview_samples_inside_the_guide_only():
    solver = _guide(inset=0, fill=fem.Material(name="Glass", epsilon=2.25))
    _port(solver, 0)
    _port(solver, 0.01, "out")
    solver.mesh(max_element_size=0.01, element_order=1)
    for name in ("in", "out"):
        modes = solver.solve_port_modes(port=name, backend="scipy")
        np.testing.assert_allclose(modes.neff[:2], np.sqrt(2.25 - (FC / 8e9) ** 2), rtol=0.02)
    with pytest.raises(fem.GeometryError, match="conducting backing"):
        solver.solve(backend="scipy", max_refinements=0)


def test_no_artificial_pec_wall_on_an_unshielded_interface():
    solver = _guide(inset=0, wall=False)
    _port(solver, 0)
    solver.mesh(max_element_size=0.01, element_order=1)
    with pytest.raises(fem.GeometryError, match="conducting rim"):
        solver.solve_port_modes(port="in")


def test_preview_ignores_other_invalid_waveguide_ports_and_checks_the_full_rim():
    solver = _guide()
    _port(solver, 0.002, "wrong plane")
    _port(solver, 0.0001, "small", fem.shapes.Circle(center=CENTER, radius=8.9e-3))
    _port(solver, 0.0001, "large", fem.shapes.Circle(center=CENTER, radius=9.4e-3))
    _port(solver, 0.0001, "clipped", fem.shapes.Rectangle(bounds=(-7e-3, 13e-3, -8e-3, 0)))
    _port(solver, 0.0099, "out")
    solver.mesh(max_element_size=0.01, element_order=1)
    assert solver.solve_port_modes(port="out").metadata["port_name"] == "out"
    for name in ("small", "large", "clipped"):
        with pytest.raises(fem.GeometryError, match="aperture"):
            solver.solve_port_modes(port=name)
    with pytest.raises(fem.GeometryError, match="wrong plane"):
        solver.solve(backend="scipy", max_refinements=0)


@pytest.mark.parametrize("inside_metal", [False, True])
def test_preview_skips_other_invalid_feed_traces(inside_metal):
    solver = _guide()
    x = 0.0123 if inside_metal else 0.0
    solver.add_discrete_port(
        name="bad feed",
        axis="z",
        gap=fem.shapes.Box(bounds=(x, x + 0.0004, -0.0042, -0.0038, 0.002, 0.004)),
    )
    _port(solver, 0.0001)
    solver.mesh(max_element_size=0.01, element_order=1)
    modes = solver.solve_port_modes(port="in")
    assert modes.metadata["port_name"] == "in"
    with pytest.raises(fem.GeometryError, match="bad feed"):
        solver.solve(backend="scipy", max_refinements=0)
