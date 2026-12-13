"""A round-wire dipole, an open-ended radiator and a two-port circular guide."""

from .project import Feature, Parameter, Port, Project, Settings


def dipole_project():
    """Centre-fed 470 mm dipole with a circular gap linked to both wire ends."""
    return Project(
        parameters=(
            Parameter("length", "470"),
            Parameter("radius", "3"),
            Parameter("gap", "4"),
            Parameter("f0", "0.299792458"),
        ),
        features=tuple(
            Feature(
                name,
                "Cylinder",
                ("radius", "(length-gap)/2", "0", "0", base),
                "PEC",
                placement="Base",
            )
            for name, base in (("Lower arm", "-length/2"), ("Upper arm", "gap/2"))
        ),
        ports=(
            Port(
                "Feed",
                "z",
                kind="Lumped",
                shape="Circle",
                solid="Lower arm",
                face="z+",
                other="Upper arm",
                impedance="50",
            ),
        ),
        settings=Settings(
            size="Physics:Extremely coarse",
            frequency="0.9*f0",
            sweep_stop="1.1*f0",
            sweep_points=5,
        ),
    )


def circular_project(*, open_end=False):
    height = "length+cap" if open_end else "length+2*cap"
    ports = (Port("Feed" if open_end else "Input", "z", solid="Bore", face="z-", shape="Circle"),)
    if not open_end:
        ports += (Port("Output", "z", solid="Bore", face="z+", shape="Circle", amplitude="0"),)
    return Project(
        parameters=(
            Parameter("radius", "13"),
            Parameter("wall", "1"),
            Parameter("length", "20"),
            Parameter("cap", "0.5"),
        ),
        features=(
            Feature(
                "Housing",
                "Cylinder",
                ("radius+wall", height, "0", "0", "-cap"),
                "PEC",
                placement="Base",
            ),
            Feature(
                "Bore", "Cylinder", ("radius", "length", "0", "0", "0"), "Vacuum", placement="Base"
            ),
        ),
        ports=ports,
        materials=(),
        domain=("-36", "36", "-36", "36", "-26", "46"),
        settings=Settings(
            family="Antenna",
            size="Physics:Coarse" if open_end else "10",
            frequency="8",
            modes=1 if open_end else 2,
        ),
    )
