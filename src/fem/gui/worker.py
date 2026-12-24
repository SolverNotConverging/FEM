"""Headless antenna workbench job, run in a private job directory."""

import argparse
from hashlib import sha256

import numpy as np

from fem.common.contracts import mesh_snapshot

from .project import build_solver, load_project, solve


def mesh_signatures(points, elements, tags, geometry=None):
    """Compare deterministic meshes without staging a second large array archive."""

    def digest(array):
        if array is None:
            return "none"
        array = np.ascontiguousarray(array)
        if array.dtype.hasobject:
            raise ValueError("Mesh verification requires numeric arrays.")
        signature = sha256(f"{array.shape} {array.dtype.str}".encode("ascii"))
        signature.update(array)
        return signature.hexdigest()

    geometry = geometry or {}
    return (
        digest(points),
        digest(elements),
        digest(tags),
        digest(geometry.get("vertices")),
        digest(geometry.get("offsets")),
    )


def _verify_mesh(mesh, expected):
    snapshot = mesh_snapshot(mesh)
    actual = mesh_signatures(
        snapshot.coordinates,
        snapshot.elements,
        snapshot.metadata["element_tags"],
        snapshot.metadata.get("geometry"),
    )
    labels = (
        "node coordinates",
        "tetrahedron connectivity",
        "material tags",
        "geometry vertices",
        "geometry offsets",
    )
    differences = [name for name, a, b in zip(labels, actual, expected, strict=True) if a != b]
    if differences:
        raise ValueError(
            f"The initial mesh differs from the selected mesh ({', '.join(differences)}). "
            "Generate a new mesh and review it before solving."
        )


def main():
    parser = argparse.ArgumentParser(description="Run one FEM antenna workbench job")
    parser.add_argument("action", choices=("mesh", "solve", "port"))
    parser.add_argument(
        "--expected-mesh", nargs=5, metavar=("POINTS", "ELEMENTS", "TAGS", "VERTICES", "OFFSETS")
    )
    parser.add_argument("--port")
    parser.add_argument("--frequency", type=float)
    args = parser.parse_args()
    if args.action == "port" and not args.port:
        parser.error("A port preview needs a waveguide port name.")

    project = load_project("project.json")
    settings = project.settings
    if settings.sweep_stop:
        print(f"[Mesh] Using the highest frequency in the {settings.sweep_points}-point sweep.")
    if settings.size.startswith("Physics:"):
        print("[Mesh] Physics-controlled sizing, " + settings.size.removeprefix("Physics:"))
    print("[Mesh] Generating tetrahedra")
    solver = build_solver(project)
    mesh = solver.mesh_data
    print(f"[Mesh] {len(mesh.nodes):,} nodes, {len(mesh.elements):,} tetrahedra")
    thickness = mesh.info["pml_thickness"]
    distance = solver.pml_distance
    gap = f"{distance * 1e3:.6g} mm" if distance is not None else "set by fixed domain bounds"
    print(f"[Mesh] PML thickness {thickness * 1e3:.6g} mm, distance {gap}")
    if args.expected_mesh is not None:
        _verify_mesh(mesh, args.expected_mesh)
        print(
            "[Mesh] Verified the selected initial mesh, including connectivity and material tags."
        )
    if args.action == "port":
        frequency = solver.frequency if args.frequency is None else args.frequency
        print(
            f"[Port] Computing modes for {args.port} at {frequency / 1e9:.9g} GHz with backend auto"
        )
        modes = solver.solve_port_modes(port=args.port, frequency=frequency, backend="auto")
        # A frequency above the study band can trigger a finer physics-controlled mesh.
        if args.expected_mesh is not None and solver.mesh_data is not mesh:
            _verify_mesh(solver.mesh_data, args.expected_mesh)
        mesh = solver.mesh_data
        modes.save("port.h5")
        print(f"[Port] Computed {len(modes)} mode(s) for {args.port}")
    elif args.action == "solve":
        print(f"[Solve] Antenna with backend {settings.backend}")
        result = solve(project, solver)
        # The highest sweep case owns the final adaptive mesh shared by all cases.
        mesh = (result[-1] if settings.sweep_stop else result).mesh_data
        print("[Results] Saving HDF5 archive")
        result.save("result.h5")

    snapshot = mesh_snapshot(mesh)
    names = snapshot.metadata["physical_names"]
    arrays = {
        "points": snapshot.coordinates,
        "elements": snapshot.elements,
        "tags": snapshot.metadata["element_tags"],
        "background": next(int(tag) for tag, name in names.items() if name == "background"),
    }
    # Metal is excluded from the volume cells. Keep its actual boundary
    # triangles so a 3D mesh preview of a PEC antenna includes the antenna.
    walls = snapshot.metadata.get("boundary_facets", {})
    faces = [walls[key] for key in ("pec", "sibc") if key in walls and len(walls[key])]
    if faces:
        arrays["metal"] = np.concatenate(faces)
    if geometry := snapshot.metadata.get("geometry"):
        arrays["geometry_vertices"] = geometry["vertices"]
        arrays["geometry_offsets"] = geometry["offsets"]
    np.savez("mesh.npz", **arrays)


if __name__ == "__main__":
    main()
