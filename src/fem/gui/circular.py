"""An open-ended radiator and a two-port guide made from the same two cylinders."""

from .project import Feature, Parameter, Port, Project, Settings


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
