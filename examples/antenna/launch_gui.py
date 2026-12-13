"""Open an antenna example or a saved project in the workbench."""

import argparse
from pathlib import Path
import sys


def main():
    # Use this checkout even if another FEM release is installed.
    source = Path(__file__).resolve().parents[2] / "src"
    if (source / "fem").is_dir():
        sys.path.insert(0, str(source))
    from fem.gui import EXAMPLES, launch

    parser = argparse.ArgumentParser(description=__doc__)
    start = parser.add_mutually_exclusive_group()
    start.add_argument("project", nargs="?", type=Path, help="Saved antenna project (.fem.json)")
    start.add_argument("--example", choices=EXAMPLES, help="Antenna example (default: patch)")
    args = parser.parse_args()
    path = args.project
    if path is not None:
        path = path.expanduser().absolute()
        if path.suffix.lower() != ".json" or not path.is_file():
            parser.error(f"Expected an existing antenna project (.json) at {path}")

    try:
        return launch(path, example=None if path else args.example or "patch")
    except ImportError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
