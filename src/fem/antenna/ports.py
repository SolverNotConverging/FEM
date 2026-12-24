"""Numerical wave ports on conforming cross-sections of the antenna mesh."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.sparse import csr_matrix
from skfem import FacetBasis, LinearForm, MeshTri, asm
from skfem.helpers import dot

from fem.common import shapes
from fem.tracking.api import DEFAULT_SELECTION
from fem.tracking.channels import port_gap, port_basis, follow_channels
from fem.common.contracts import mesh_snapshot
from fem.common.errors import ConfigurationError, GeometryError
from fem.waveguide import ModeSolver2D, SampledFields
from fem.waveguide.meshing import FEMMesh2D, MeshInfo, _edge_extrema


@dataclass(frozen=True)
class WaveguidePort:
    name: str
    axis: str
    position: float
    cross_section: object
    num_modes: int
    mode: int
    amplitude: float
    phase_deg: float
    polarization_axis: tuple[float, float] | None = None
    microstrip: bool = False

    @property
    def bounds(self):
        limits = np.asarray(self.cross_section.bounds).reshape(2, 2).tolist()
        limits.insert("xyz".index(self.axis), (self.position, self.position))
        return np.asarray(limits).ravel()

    @property
    def drive(self):
        return self.amplitude * np.exp(1j * np.deg2rad(self.phase_deg))

    def _select(self, mesh, candidates, axis, uv, tol):
        z = mesh.p[axis, mesh.facets[:, candidates]]
        planar = candidates[np.all(abs(z - self.position) < tol, axis=0)]
        xy = mesh.p[:, mesh.facets[:, planar]][uv]
        shape = self.cross_section
        if isinstance(shape, shapes.Circle):
            radii = np.hypot(xy[0] - shape.center[0], xy[1] - shape.center[1])
            inside = np.all(radii <= shape.radius + tol, axis=0)
        elif isinstance(shape, shapes.Rectangle):
            lo, hi = np.asarray(shape.bounds).reshape(2, 2).T
            inside = np.all(
                (xy >= lo[:, None, None] - tol) & (xy <= hi[:, None, None] + tol), axis=(0, 1)
            )
        else:
            inside = shape.contains(*xy.mean(axis=1))
        return np.sort(planar[inside])

    def _check_rim(self, mesh, facets, metal, axis, uv, tol):
        """Require a complete aperture, including conductive walls around its edge."""
        shape = self.cross_section
        if not isinstance(shape, (shapes.Circle, shapes.Rectangle)):
            return
        edges, counts = np.unique(mesh.f2e[:, facets], return_counts=True)
        rim = edges[counts == 1]
        xy = mesh.p[:, mesh.edges[:, rim]][uv]
        walls = metal[np.ptp(mesh.p[axis, mesh.facets[:, metal]], axis=0) > tol]
        valid = bool(len(rim)) and np.isin(rim, mesh.f2e[:, walls]).all()
        if isinstance(shape, shapes.Circle):
            radii = np.hypot(xy[0] - shape.center[0], xy[1] - shape.center[1])
            valid &= np.all(abs(radii - shape.radius) <= tol)
        else:
            # Interior conductors are allowed, e.g. a shielded microstrip.
            # All four outer edges must still span the requested rectangle.
            limits = np.asarray(shape.bounds).reshape(2, 2)
            for i in (0, 1):
                lengths = abs(xy[1 - i, 1] - xy[1 - i, 0])
                for end in limits[i]:
                    side = np.all(abs(xy[i] - end) <= tol, axis=0)
                    valid &= abs(lengths[side].sum() - np.ptp(limits[1 - i])) <= tol
        if not valid:
            raise GeometryError(
                f"Port {self.name!r} must match the entire waveguide aperture and its conducting rim. "
                "Check the face, centre, shape and dimensions."
            )

    def _open_section(self, mesh, tags, axis, uv, tol):
        # At a flush end the guide fill and exterior share interior facets.
        # Read the permittivity on the bore side, never from the exterior.
        on_plane = abs(mesh.p[axis] - self.position) < tol
        planar = np.flatnonzero(np.all(on_plane[mesh.facets], axis=0))
        adjacent = mesh.f2t[:, planar]
        candidates = planar[np.all((adjacent >= 0) & (adjacent < len(tags)), axis=0)]
        materials = tags[mesh.f2t[:, candidates]]
        interface = (materials[0] == 0) != (materials[1] == 0)
        facets = self._select(mesh, candidates[interface], axis, uv, tol)
        adjacent = mesh.f2t[:, facets]
        cells = np.where(tags[adjacent[0]] != 0, adjacent[0], adjacent[1])
        if len(cells):
            side = mesh.p[axis, mesh.t[:, cells]].mean(axis=0) > self.position
            if side.any() and not side.all():
                raise GeometryError(f"Port {self.name!r} has an ambiguous waveguide interior.")
        return facets, cells

    def _microstrip_traces(self, mesh, tags, axis, cut):
        """Distinguish the board from the exterior without assuming an axis sign."""
        error = (f"Microstrip port {self.name!r} must be at the end of the substrate "
                 "with background air behind the port.")
        if cut is None or not len(cut):
            raise GeometryError(error)
        cells = mesh.f2t[0, cut]
        positive = mesh.p[axis, mesh.t[:, cells]].mean(axis=0) > self.position
        board = np.unique(positive[tags[cells] != 0])
        if len(board) != 1:
            raise GeometryError(error)
        forward = positive == board[0]
        if not np.any(~forward) or not np.any(tags[cells[forward]] == 0):
            raise GeometryError(error + " Include air above the strip.")
        return np.sort(cut[forward]), np.sort(cut[~forward])

    def _microstrip_edges(self, mesh, metal, tri, nodes, axis, tol):
        """Keep only physical ground and strip edges as electric or impedance walls."""
        boundary = tri.boundary_facets()
        walls = metal[np.ptp(mesh.p[axis, mesh.facets[:, metal]], axis=0) > tol]
        edges = np.unique(mesh.f2e[:, walls])
        pairs = {tuple(sorted(pair)) for pair in mesh.edges[:, edges].T}
        line = tri.facets[:, boundary]
        conducting = np.array([tuple(sorted(pair)) in pairs for pair in nodes[line].T])
        xy = tri.p[:, line]
        limits = np.asarray(self.cross_section.bounds).reshape(2, 2)
        outer = np.zeros(len(boundary), dtype=bool)
        grounds = 0
        for i in (0, 1):
            for end in limits[i]:
                side = np.all(abs(xy[i] - end) <= tol, axis=0)
                length = abs(xy[1 - i, 1, side] - xy[1 - i, 0, side]).sum()
                if abs(length - np.ptp(limits[1 - i])) > tol:
                    raise GeometryError(f"Microstrip port {self.name!r} has an incomplete aperture.")
                outer |= side
                if conducting[side].all():
                    grounds += 1
                elif conducting[side].any():
                    raise GeometryError(f"Microstrip port {self.name!r} has a partially conducting edge.")
        if grounds != 1 or outer.all() or not conducting[~outer].all():
            raise GeometryError(
                f"Microstrip port {self.name!r} needs ground along one full edge, "
                "a strip inside the aperture and three open edges."
            )
        return boundary[conducting], boundary[~conducting]

    def section(self, mesh, element, candidates, length, tags, names, impedance_edges,
                quadrature_order, *, preview=False, cut=None, geometry_order=2):
        axis = "xyz".index(self.axis)
        uv = [i for i in range(3) if i != axis]
        tol = length * 1e-9
        rear = None
        if self.microstrip:
            facets, rear = self._microstrip_traces(mesh, tags, axis, cut)
        else:
            facets = self._select(mesh, candidates, axis, uv, tol)
        cells = mesh.f2t[0, facets]
        face = None
        if len(facets):
            face = FacetBasis(mesh, element, facets=facets, intorder=quadrature_order)
            if np.ptp(face.normals[axis]) > 1e-8:
                raise GeometryError(f"Port {self.name!r} includes faces with opposing normals.")
        elif preview and isinstance(self.cross_section, (shapes.Circle, shapes.Rectangle)):
            facets, cells = self._open_section(mesh, tags, axis, uv, tol)
        if not len(facets):
            raise GeometryError(
                f"No conforming reference face for port {self.name!r}. Check its plane and aperture. "
                "A driven waveguide port needs conducting backing. Inset the bore end inside the conductor."
            )
        if not self.microstrip:
            self._check_rim(mesh, facets, candidates, axis, uv, tol)
        nodes, local = np.unique(mesh.facets[:, facets], return_inverse=True)
        from fem.mesh.curved import section_geometry, with_geometry
        tri = MeshTri(mesh.p[:, nodes][uv], local.reshape(3, -1))
        tri = with_geometry(tri, section_geometry(mesh, nodes, uv))
        hmin, hmax = _edge_extrema(tri.p.T, tri.t.T)
        info = MeshInfo(tri.nvertices, tri.nelements, hmin, hmax, hmax, element.maxdeg, geometry_order=geometry_order)
        if self.microstrip:
            boundary, magnetic = self._microstrip_edges(mesh, candidates, tri, nodes, axis, tol)
        else:
            boundary = tri.boundary_facets()
        sides = {}
        for edge in boundary:
            pair = tuple(sorted(nodes[tri.facets[:, edge]]))
            wall = impedance_edges.get(pair)
            if wall is not None:
                sides.setdefault(wall, []).append(edge)
        impedance_facets = [edge for edges in sides.values() for edge in edges]
        data = FEMMesh2D(
            tri,
            tags[cells],
            names,
            {
                "pec": np.setdiff1d(boundary, impedance_facets),
                "sibc": np.asarray(impedance_facets, dtype=int),
            },
            info,
            0,
        )
        if self.microstrip:
            # Unconstrained tangential electric DOFs give the natural magnetic
            # boundary on the three distant edges of the 2D mode window.
            data.boundary_facets["pmc"] = magnetic
        return PortSection(self, face, uv, data, sides, quadrature_order, rear)


@dataclass
class PortSection:
    port: WaveguidePort
    face: FacetBasis | None
    uv: list
    mesh_data: FEMMesh2D
    wall_facets: dict
    quadrature_order: int
    rear: np.ndarray | None = None

    def solve_modes(self, frequency, props, backend, *, reference=None, tracking=None, selection=DEFAULT_SELECTION):
        data = self.mesh_data
        tri = data.mesh
        eps, mu = np.asarray(props, dtype=complex)[data.element_tags].T

        # The modal solver evaluates all material samples on native element quadrature.
        def material_at(x, y):
            return (np.broadcast_to(eps[:, None], x.shape), np.broadcast_to(mu[:, None], y.shape))

        solver = ModeSolver2D(
            frequency=frequency,
            x_range=(tri.p[0].min(), tri.p[0].max()),
            y_range=(tri.p[1].min(), tri.p[1].max()),
        )
        walls = [
            (edges, wall.at_frequency(frequency=frequency))
            for wall, edges in self.wall_facets.items()
        ]
        gap = port_gap(tracking, data.info.element_order)
        modes = solver._solve_cross_section(
            data, material_at, self.port.num_modes, np.sqrt(np.max(np.abs(eps * mu))) * 1.001, walls,
            self.quadrature_order, backend, gap=gap, selection=selection,
        )

        def order(m):
            if m.metadata["classification"] == "propagating":
                return (0, -m.neff.real)
            return (1, abs(m.neff.imag))

        ordered = []
        for idx, mode in enumerate(sorted(modes, key=order)):
            fields = mode.fields
            # Set the phase against spatial moments in fixed transverse coordinates.
            # Using an edge coefficient as reference would depend on face numbering.
            xy = np.asarray(fields.coordinates)
            xy = (xy - xy.min(axis=1, keepdims=True)) / np.ptp(xy, axis=1, keepdims=True) * 2 - 1
            e = np.array([fields.values[c] for c in ("Ex", "Ey")])
            weights = solver.system.basis.dx.ravel()
            moments = [
                e @ (weights * w)
                for w in (np.ones_like(xy[0]), *xy, xy[0] * xy[1], xy[0] ** 2, xy[1] ** 2)
            ]
            moments = np.asarray(moments).ravel()
            pivot = moments[np.argmax(abs(moments))]
            if abs(pivot) < 1e-9 * np.sum(weights * np.linalg.norm(e, axis=0)):
                pivot = e.ravel()[np.argmax(abs(e))]
            phase = np.exp(-1j * np.angle(pivot))
            sampled = SampledFields(
                fields.coordinates,
                {k: phase * v for k, v in fields.values.items()},
                mesh_points=fields.mesh_points,
                mesh_cells=fields.mesh_cells,
                material=fields.material,
                metadata=fields.metadata,
            )
            metadata = dict(mode.metadata)
            metadata["coefficient_vector"] = phase * metadata["coefficient_vector"]
            ordered.append(replace(mode, fields=sampled, index=idx, metadata=metadata))
        transform, methods, blocks = port_basis(ordered, solver.system, eps, mu, gap, self.port.polarization_axis)
        if (self.port.polarization_axis is not None
                and methods[self.port.mode-1] != "transverse_moments"):
            raise ConfigurationError("A polarization axis requires a propagating pair with independent transverse moments.")
        snapshot = mesh_snapshot(data, axes=tuple("xyz"[i] for i in self.uv))
        result = replace(
            modes, modes=tuple(ordered), metadata={**modes.metadata, "port_mesh": snapshot,
                "port_name": self.port.name, "port_position": self.port.position,
                "port_has_backing": self.face is not None and not self.port.microstrip,
                "port_microstrip": self.port.microstrip,
                "requested_port_modes": self.port.num_modes, "channel_transform": transform,
                "channel_methods": tuple(methods), "channel_blocks": blocks,
                "polarization_axis": self.port.polarization_axis}
        )
        result._set_mesh_snapshot(snapshot)
        if tracking is not None:
            from fem.tracking.sweep import track_cases
            result, = track_cases(solver, [result], tracking, reference)
        if reference is not None:
            result = follow_channels(reference, result, self.port, solver.system.basis.dx.ravel(), tracking)
            result._set_mesh_snapshot(snapshot)
        return result

    def operators(self, modes):
        """Return magnetic loads, reciprocal amplitude projectors, and the power overlap."""
        face = self.face
        if face is None:
            raise GeometryError("A driven waveguide port needs conducting backing.")
        weights = face.dx
        # Each native triangle and its 3D facet use the same symmetric quadrature.
        # Match the point permutation explicitly for either local facet orientation.
        xy = np.stack(modes[0].fields.coordinates).reshape(2, *weights.shape)
        face_xy = face.global_coordinates()[self.uv]
        delta = face_xy[:, :, :, None] - xy[:, :, None, :]
        distances = np.linalg.norm(delta, axis=0)
        index = distances.argmin(axis=-1)
        if distances.min(axis=-1).max() > self.mesh_data.info.maximum_edge * 1e-8:
            raise GeometryError("The modal and volume face quadratures do not coincide.")
        electric, magnetic, loads = [], [], []
        for mode in modes:

            def component(key, mode=mode):
                return np.take_along_axis(
                    mode.fields.values[key].reshape(weights.shape), index, axis=1
                )

            e = np.stack([component("Ex"), component("Ey")])
            h = np.stack([component("Hy"), -component("Hx")])
            electric.append(e)
            magnetic.append(h)
            profile = np.zeros(face.global_coordinates().shape, dtype=complex)
            profile[self.uv] = h

            @LinearForm(dtype=complex)
            def load(test, w, profile=profile):
                return dot(test, profile)

            loads.append(asm(load, face))
        # A_mn = integral (H_m x z) . E_n. Unconjugated reciprocity also works
        # for evanescent and lossy modes. Use the complete overlap for hybrid modes.
        gram = np.einsum("mifq,nifq,fq->mn", magnetic, electric, weights)
        flux = np.einsum("mifq,nifq,fq->mn", np.conj(magnetic), electric, weights) / 2
        load = csr_matrix(np.column_stack(loads))
        try:
            projector = csr_matrix(np.linalg.inv(gram)) @ load.T
        except np.linalg.LinAlgError as exc:
            raise ConfigurationError(f"Singular modal basis at port {self.port.name!r}.") from exc
        profiles = np.zeros((len(magnetic), 3, *weights.shape), dtype=complex)
        profiles[:, self.uv] = magnetic
        # Coordinate change only. L C and C^-1 P leave the exact DtN product
        # L P unchanged. Both the driven field and the measured rows use C.
        transform = modes.metadata["channel_transform"]
        if not np.array_equal(transform, np.eye(len(modes))):
            load = load @ csr_matrix(transform)
            projector = csr_matrix(np.linalg.inv(transform)) @ projector
            flux = transform.conj().T @ flux @ transform
            profiles = np.einsum("ij,i...->j...", transform, profiles)
        return load, projector, flux, profiles


@dataclass(frozen=True)
class DiscretePort:
    name: str
    axis: str
    gap: object
    impedance: float
    amplitude: float
    phase_deg: float
    mode = "gap"

    @property
    def bounds(self):
        if isinstance(self.gap, shapes.Box):
            return self.gap.bounds
        base = self.gap
        rotation, shift = np.eye(3), np.zeros(3)
        while isinstance(base, shapes.Transformed):
            center = np.asarray(base.center)
            shift += rotation @ (center + base.offset - base.matrix @ center)
            rotation = rotation @ base.matrix
            base = base.shape
        if not isinstance(base, shapes.Cylinder):
            raise GeometryError("A discrete port needs a Box or Cylinder spanning the feed gap.")
        axis = "xyz".index(self.axis)
        if not np.allclose(abs(rotation[:, 2]), np.eye(3)[axis], atol=1e-10, rtol=0):
            raise GeometryError("The cylinder's longitudinal axis must match the discrete port axis.")
        midpoint = rotation @ [*base.center, np.mean(base.z_range)] + shift
        half_size = np.full(3, base.radius)
        half_size[axis] = (base.z_range[1] - base.z_range[0]) / 2
        return tuple(np.column_stack((midpoint - half_size, midpoint + half_size)).ravel())

    @property
    def drive(self):
        return self.amplitude * np.exp(1j * np.deg2rad(self.phase_deg))

    def voltage_trace(self, basis, metal_facets, cells):
        """Gap voltage is the area-average of line integrals along the positive axis."""
        mesh = basis.mesh
        axis = "xyz".index(self.axis)
        bounds = np.asarray(self.bounds).reshape(3, 2)
        spans = np.diff(bounds).ravel()
        if not len(cells):
            raise GeometryError(f"Gap {self.name!r} has no volume elements.")
        sub = basis.with_elements(cells)
        # Use the faceted mesh area so a uniform axial field integrates to E*length.
        area = sub.dx.sum() / spans[axis]
        terminals, counts = np.unique(mesh.t2f[:, cells], return_counts=True)
        terminals = terminals[counts == 1]
        vertices = mesh.p[:, mesh.facets[:, terminals]]
        for end in bounds[axis]:
            facets = terminals[np.all(abs(vertices[axis] - end) < spans.max() * 1e-8, axis=0)]
            if not len(facets) or not np.isin(facets, metal_facets).all():
                raise GeometryError(f"Both end faces of gap {self.name!r} must contact conductors.")

        @LinearForm
        def voltage(test, w):
            return test[axis] / area

        return csr_matrix(asm(voltage, sub)[:, None])
