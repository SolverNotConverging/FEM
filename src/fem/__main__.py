"""Command-line entry point for the modelling workbench and result utilities."""
import argparse
from pathlib import Path

from . import __version__


def _inspect(path: Path) -> int:
    from fem.common.archive import archive_summary

    path = path.expanduser().resolve()
    summary = archive_summary(path)
    print(f"path={path}")
    for name, value in summary.items():
        print(f"{name}={value}")
    return 0


def _info() -> int:
    from fem.common.errors import BackendCapabilityError
    from fem.common.linalg import DIRECT_SOLVE_METHODS, resolve_backend, resolve_eigen_backend

    print(f"FEM {__version__}")
    print("Backend availability before mesh size and memory checks")
    print(f"Sparse direct  {DIRECT_SOLVE_METHODS[resolve_backend()]}")
    print(f"Sparse modal   {resolve_eigen_backend()}")
    for request in ("pardiso", "cuda-hybrid", "cuda-resident", "sparta-cpu", "sparta-metal"):
        try:
            resolve_eigen_backend(request)
        except BackendCapabilityError as exc:
            print(f"{request:<15} unavailable ({exc})")
        else:
            print(f"{request:<15} ready")
    return 0


def main(argv=None):
    from .gui import EXAMPLES

    parser = argparse.ArgumentParser(prog="fem", description="FEM electromagnetic solvers")
    parser.add_argument("--version", action="version", version=f"FEM {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("info", help="print version and direct and modal solver capabilities")
    gui = commands.add_parser("gui", help="open the 3D antenna workbench")
    start = gui.add_mutually_exclusive_group()
    start.add_argument("path", type=Path, nargs="?", help="Antenna project (.json), result or port modes (.h5)")
    start.add_argument("--example", choices=EXAMPLES, help="Start a new antenna from an example")
    view = commands.add_parser("view", help="open a result archive in the interactive viewer")
    view.add_argument("path", type=Path)
    inspect = commands.add_parser("inspect", help="print a short summary of a result archive")
    inspect.add_argument("path", type=Path)
    args = parser.parse_args(argv)
    if args.command == "info":
        return _info()
    if args.command == "gui":
        from fem.gui import launch

        try:
            return launch(example=args.example) if args.example else launch(args.path)
        except ImportError as exc:
            parser.error(str(exc))
    if args.command == "view":
        from fem.common.viewer import show
        show(args.path)
        return 0
    from fem.common.errors import PersistenceError
    try:
        return _inspect(args.path)
    except PersistenceError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
