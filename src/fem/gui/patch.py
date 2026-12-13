"""Parameterised patch antennas with numerical microstrip and gap feeds."""

from .project import (
    Feature,
    Material,
    Parameter,
    Port,
    Profile,
    Project,
    Settings,
    WorkPlane,
)


def patch_project():
    """An inset-fed patch with an unshielded microstrip port at the left board edge."""
    # All profile points and the port use the same named dimensions in mm.
    # The two sheets meet across the full strip width at the end of the inset.
    patch = (
        "-L/2",
        "-W/2",
        "L/2",
        "-W/2",
        "L/2",
        "W/2",
        "-L/2",
        "W/2",
        "-L/2",
        "slot/2",
        "-L/2+inset",
        "slot/2",
        "-L/2+inset",
        "-slot/2",
        "-L/2",
        "-slot/2",
    )
    return Project(
        parameters=tuple(
            Parameter(k, v)
            for k, v in (
                ("A", "58"),
                ("B", "58"),
                ("hs", "1.6"),
                ("th", "0.2"),
                ("L", "25.6"),
                ("W", "37"),
                ("strip", "3"),
                ("clearance", "1"),
                ("slot", "strip+2*clearance"),
                ("inset", "8.4"),
                ("port_x", "-A/2"),
                ("port_w", "45"),
                ("port_h", "20"),
                ("fmin", "2.35"),
                ("fmax", "2.55"),
            )
        ),
        materials=(
            Material("FR-4", "4.4", loss_tangent="0.02"),
            Material("Patch metal", kind="Impedance", resistance="0.05", reactance="0.02"),
        ),
        planes=(WorkPlane("Board plane", "z", "-th"),),
        profiles=(
            Profile("Board", "Board plane", "Rectangle", ("A", "B", "0", "0"), "FR-4"),
            Profile("Radiator", "Board plane", "Polygon", patch, "Patch metal"),
            Profile(
                "Strip",
                "Board plane",
                "Rectangle",
                ("-L/2+inset-port_x", "strip", "port_x", "-strip/2"),
                "Patch metal",
                placement="Corner",
            ),
        ),
        features=(
            Feature("Ground", "Extrude", ("0", "th"), "Copper", profile="Board"),
            Feature("Laminate", "Extrude", ("0", "hs"), "FR-4", profile="Board", support="Ground"),
            Feature(
                "Patch", "Sheet", ("0",), "Patch metal", profile="Radiator", support="Laminate"
            ),
            Feature(
                "Feed line", "Sheet", ("0",), "Patch metal", profile="Strip", support="Laminate"
            ),
        ),
        ports=(
            Port(
                "Feed",
                "x",
                position="port_x",
                aperture=("-port_w/2", "port_w/2", "0", "port_h"),
                microstrip=True,
            ),
        ),
        domain=("-100", "100", "-100", "100", "-75", "85"),
        settings=Settings(
            family="Antenna",
            size="Physics:Coarse",
            frequency="fmin",
            sweep_stop="fmax",
            sweep_points=5,
            modes=3,
        ),
    )


def lumped_patch_project():
    """Gap-fed comparison with a solid impedance radiator on a dielectric layer."""
    return Project(
        parameters=tuple(
            Parameter(k, v)
            for k, v in (
                ("A", "44"),
                ("B", "40"),
                ("hs", "2.4"),
                ("th", "0.3"),
                ("L", "24"),
                ("W", "28"),
                ("feed_x", "-7"),
                ("fmin", "3"),
                ("fmax", "3.4"),
            )
        ),
        materials=(
            Material("Substrate", "3.2"),
            Material("Patch metal", kind="Impedance", resistance="0.05", reactance="0.02"),
        ),
        planes=(WorkPlane("Board plane", "z", "-th"),),
        profiles=(
            Profile("Board", "Board plane", "Rectangle", ("A", "B", "0", "0"), "Substrate"),
            Profile("Radiator", "Board plane", "Rectangle", ("L", "W", "0", "0"), "Patch metal"),
        ),
        features=(
            Feature("Ground", "Extrude", ("0", "th"), "PEC", profile="Board"),
            Feature(
                "Laminate", "Extrude", ("0", "hs"), "Substrate", profile="Board", support="Ground"
            ),
            Feature(
                "Patch",
                "Extrude",
                ("0", "th"),
                "Patch metal",
                profile="Radiator",
                support="Laminate",
            ),
        ),
        ports=(
            Port(
                "Feed",
                "z",
                kind="Lumped",
                gap=("feed_x-1", "feed_x+1", "-1", "1", "0", "hs"),
                impedance="50",
            ),
        ),
        domain=("-74", "74", "-74", "74", "-55", "55"),
        settings=Settings(
            family="Antenna",
            size="Physics:Extremely coarse",
            frequency="fmin",
            sweep_stop="fmax",
            sweep_points=3,
            modes=1,
        ),
    )
