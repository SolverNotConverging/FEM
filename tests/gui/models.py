"""Small antenna geometries shared by workbench tests."""

from fem.gui.project import Feature, Material, Parameter, Project, Settings


def insert_project():
    """A dielectric block with a through bore, for construction and view tests."""
    return Project(
        parameters=(
            Parameter("width", "48"),
            Parameter("depth", "34"),
            Parameter("height", "20"),
            Parameter("radius", "7"),
        ),
        materials=(Material("Ceramic", "4"),),
        features=(
            Feature(
                "Block",
                "Block",
                ("width", "depth", "height", "0", "0", "height/2"),
                "Ceramic",
                placement="Center",
            ),
            Feature(
                "Bore",
                "Cylinder",
                ("radius", "height+2", "0", "0", "-1"),
                "Vacuum",
                placement="Base",
            ),
            Feature("Insert", "Subtract", (), "Ceramic", ("Block", "Bore")),
        ),
        domain=("-45", "45", "-32", "32", "0", "42"),
        settings=Settings(size="10"),
    )
