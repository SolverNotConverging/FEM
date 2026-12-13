"""Open the antenna workbench with the microstrip-fed patch or a saved project."""

import argparse
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", nargs="?", type=Path, help="Saved antenna project (.fem.json)")
    path = parser.parse_args().project
    if path is not None:
        path = path.expanduser().absolute()
        if path.suffix.lower() != ".json" or not path.is_file():
            parser.error(f"Expected an existing antenna project (.json) at {path}")

    # Use this checkout even if another FEM release is installed.
    source = Path(__file__).resolve().parents[2] / "src"
    if (source / "fem").is_dir():
        sys.path.insert(0, str(source))
    try:
        from fem.gui import launch

        return launch(path, example="patch")
    except ImportError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
