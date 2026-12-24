"""Driven three-dimensional edge-element antenna model with multimode wave ports."""

from dataclasses import dataclass, replace
from collections.abc import Mapping
from typing import Literal

import numpy as np
from scipy.sparse import bmat, eye, hstack, vstack
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu
from skfem import Basis, BilinearForm, FacetBasis, asm
from skfem.helpers import curl, dot

from fem.common import materials, shapes
from fem.common.constants import C_0, ETA_0
from fem.tracking.api import ModeSelection, ModeTracking, resolve_tracking, resolve_selection
from fem.common.discretization import DEFAULT_QUADRATURE_ORDER, field_orders
from fem.adaptivity import run_adaptive
from fem.adaptivity.driven import AbsorberCheck, driven_residual
from fem.common._mesh_sizing import mesh_preset
from fem.common.contracts import bounds
from fem.common.errors import ConfigurationError, GeometryError, SolverError
from fem.common.diagnostics import check_linear_solution
from fem.common.linalg import DIRECT_SOLVE_METHODS, accelerated_solve, direct_plan
from fem.common.materials import bulk_values
from fem.common.pml import PMLSpec
from fem.common.radiation_pml import shell_matrix
from fem.common.progress import adaptation_samples, frequency_steps, report_system
from fem.common.tet_hcurl import conductor_current, tetrahedral_element
from fem.common.validation import finite_real, positive_integer, positive_real, real_array
from fem.mesh.radiation import RadiationBoxSolver, build_mesh

from ._walls import (
    is_wall, partition_faces, patch_facets, surface_losses, trace_power,
    validate_impedances, wall_material,
)
from .farfield import HuygensSurface
from .ports import DiscretePort, WaveguidePort
from .results import AntennaResult, AntennaSweep


def _bulk_loss(electric, dx, eps, mu, k):
    """Time-averaged loss in the physical volume, excluding the PML."""
    # Integrate at the assembly points. Squaring the recovered cell means
    # would miss losses from variations of the field within a tetrahedron.
    watts = 0.0
    for field, factor in ((electric, -k * eps.imag), (electric.curl, (1 / mu).imag / k)):
        indices = np.flatnonzero(factor)
        for start in range(0, len(indices), 4096):
            cells = indices[start:start + 4096]
            norm2 = np.sum(abs(field[:, cells]) ** 2, axis=0)
            watts += float(np.einsum("eq,eq,e->", dx[cells], norm2, factor[cells]))
    return watts / (2 * ETA_0)


def _recover_fields(basis, coeff, mu, k, conductors, *, electric=None, quadrature_order=DEFAULT_QUADRATURE_ORDER):
    """Cell means and the conductor-side surface current from the FE curl."""
    if electric is None:
        electric = basis.interpolate(coeff)
    weights = basis.dx / basis.dx.sum(axis=1, keepdims=True)
    field = np.einsum("ieq,eq->ei", electric, weights)
    mean_curl = np.einsum("ieq,eq->ei", electric.curl, weights)
    magnetic = (1j / (k * ETA_0)) * mean_curl / mu[:, None]
    current, vertices = conductor_current(basis, coeff, mu, k, conductors, quadrature_order)
    varying_trace = basis.elem.maxdeg == 2 or not basis.mesh.affine
    return field, magnetic, current, vertices if varying_trace else None


def _drive(amplitude, phase_deg):
    amplitude = finite_real(amplitude, "amplitude")
    if amplitude < 0:
        raise ConfigurationError("Wave amplitude in sqrt(W) must be nonnegative.")
    return amplitude, finite_real(phase_deg, "phase_deg")


@dataclass(frozen=True)
class _SParameterConvergence:
    tolerance: float
    minimum_passes: int
    consecutive_checks: int

    def __call__(self, result, history, record):
        matrix = np.asarray(result.s_parameters)
        if not matrix.size or not np.isfinite(matrix).all():
            raise SolverError("S-parameter convergence requires a finite, nonempty matrix.")
        previous = history[-1] if history else None
        physical_pass, checks, delta = 1, 0, None
        if previous is not None:
            physical_pass = previous["physical_pass"]
            checks = previous["s_parameter_checks"]
            # The absorber has its own convergence check on a fixed physical mesh.
            if previous["status"] != "pml_refine":
                physical_pass += 1
                reference = previous["s_parameter_matrix"]
                if reference.shape != matrix.shape:
                    raise SolverError("Port matrix shape changed during mesh refinement.")
                delta = float(np.max(np.abs(matrix - reference)))
                checks = checks + 1 if delta < self.tolerance else 0
        record.update(physical_pass=physical_pass, s_parameter_checks=checks,
                      s_parameter_delta=delta, s_parameter_matrix=matrix.copy(),
                      s_parameter_tolerance=self.tolerance, minimum_passes=self.minimum_passes,
                      consecutive_checks=self.consecutive_checks)
        return physical_pass >= self.minimum_passes and checks >= self.consecutive_checks


class AntennaSolver3D(RadiationBoxSolver):
    """Omit all ranges to fit a radiation box around all solids and ports, or supply all three including the PML.
    Before meshing, inspect ``domain_bounds`` (outer box), ``physical_bounds`` (PML interface)
    and ``nf2ff_bounds`` (far-field monitor) as ``(xmin, xmax, ymin, ymax, zmin, zmax)`` in metres.
    The read-only ``pml_distance`` is the vacuum clearance in metres or None for fixed ranges.
    """

    # The automatic box depends on the PML profiles, so axes cannot be inferred from its bounds.
    _pml_axes = "xyz"

    def __init__(
        self,
        *,
        frequency: float,
        x_range: float | tuple[float, float] | None = None,
        y_range: float | tuple[float, float] | None = None,
        z_range: float | tuple[float, float] | None = None,
        pml_thickness: "float | Literal['auto'] | None" = None,
        pml_layers: int = 5,
        domain_frequency: float | None = None,
        pml_distance: float | None = None,
    ):
        self.frequency = positive_real(frequency, "frequency")
        ranges = (x_range, y_range, z_range)
        if all(value is None for value in ranges):
            self._fixed_ranges = None
            self._domain_frequency = (self.frequency if domain_frequency is None
                                      else positive_real(domain_frequency, "domain_frequency"))
            self._pml_distance = (C_0 / self._domain_frequency / 4 if pml_distance is None
                                  else positive_real(pml_distance, "pml_distance"))
            if pml_thickness is None or (isinstance(pml_thickness, str) and pml_thickness == "auto"):
                pml_thickness = C_0 / self._domain_frequency / 3
        else:
            if any(value is None for value in ranges):
                raise ConfigurationError("Supply all three axis ranges or omit all three for automatic sizing.")
            if domain_frequency is not None:
                raise ConfigurationError("domain_frequency applies only to automatic antenna domains.")
            if pml_distance is not None:
                raise ConfigurationError("pml_distance applies only to automatic antenna domains.")
            self._pml_distance = None
            self._fixed_ranges = tuple(
                bounds(value, f"{axis}_range") for axis, value in zip("xyz", ranges, strict=True)
            )
        self._configure_pml(pml_thickness, pml_layers)
        self._regions = []
        self._face_impedances = {}
        self._refinements = []
        self._ports = {}
        self._s_parameter_check = None
        self._cad_point_size = None
        self._mesh_frequency = None
        self._size = None
        self._mesh = self.mesh_data = self.result = None

    @property
    def pml_distance(self):
        """Vacuum gap to the PML in metres, or None for explicitly supplied box ranges."""
        return self._pml_distance

    @property
    def domain_bounds(self):
        """Outer Cartesian bounds including the PML, in metres, before or after meshing."""
        return tuple(map(float, np.ravel(self._ranges)))

    @property
    def physical_bounds(self):
        """Cartesian bounds of the physical region inside the PML, in metres."""
        return tuple(map(float, self._physical_ranges(self._pml_profiles).ravel()))

    @property
    def nf2ff_bounds(self):
        """Cartesian bounds of the closed near-to-far-field surface, in metres."""
        return tuple(map(float, self._nf2ff_surface().bounds))

    def _automatic_interior(self, pending=None):
        extents = self._enclosed_bounds()
        if pending is not None:
            extents.append(pending)
        # The origin is a placeholder only for a completely empty project.
        if extents:
            boxes = np.asarray(extents).reshape(-1, 3, 2)
            envelope = np.column_stack((boxes[:, :, 0].min(axis=0), boxes[:, :, 1].max(axis=0)))
        else:
            envelope = np.zeros((3, 2))
        return envelope + [-self._pml_distance, self._pml_distance]

    @property
    def _ranges(self):
        if self._fixed_ranges is not None:
            return self._fixed_ranges
        width = self._pml_profiles["x-"].thickness
        return self._automatic_interior() + [-width, width]

    def _physical_ranges(self, profiles):
        if self._fixed_ranges is None:
            return self._automatic_interior()
        return super()._physical_ranges(profiles)

    def _check_geometry_clearance(self, extents, *, vacuum=False):
        if self._fixed_ranges is not None:
            return super()._check_geometry_clearance(extents, vacuum=vacuum)
        if self._nf_box is not None or self._nf_distance is not None:
            limits = self._automatic_interior(extents)
            self._validate_interior(limits)
            self._check_inside(extents, self._configured_monitor(limits).bounds,
                               "The NF2FF surface must enclose all geometry and sources with vacuum clearance.")

    def add_pml(
        self, *, thickness: float | Literal["auto"] = "auto", order: int = 3,
        sigma_max: float = 5.0, direction: str = "all",
    ) -> PMLSpec:
        """Configure an exterior PML. Automatic antenna domains require all six sides."""
        if self._fixed_ranges is None:
            if self._pml_direction(direction) != "all":
                raise ConfigurationError("An automatic antenna domain requires a PML on all six sides.")
            if isinstance(thickness, str) and thickness == "auto":
                thickness = C_0 / self._domain_frequency / 3
        return super().add_pml(thickness=thickness, order=order, sigma_max=sigma_max, direction=direction)

    def add_geometry(self, *, shape, material, face_impedances=None):
        """Add isotropic bulk, PEC, or impedance geometry inside the radiation box.

        A conducting solid excludes its interior. A Sheet applies its material
        independently to both exposed sides of its zero-thickness profile.

        For a solid conductor, map selected faces to SurfaceImpedance or GoodConductor
        objects. A Box or rectangular Extrusion supports x-, x+, y-, y+, z- and
        z+ at its Cartesian limits. Cylinders and other extrusions support z caps.
        After transforms and cuts, only surviving axis-aligned faces qualify.
        Remaining faces retain the original material. Waveguide reference planes
        replace the cap condition and must leave each selected patch some area.
        """
        if not isinstance(shape, shapes.Shape) or shape.dimension != 3:
            raise GeometryError("Antenna geometry must be three-dimensional.")
        if isinstance(shape, shapes.Sheet):
            if isinstance(material, materials.Material):
                raise ConfigurationError("A sheet requires PEC, a good conductor or surface impedance.")
            if face_impedances:
                raise ConfigurationError("Set the sheet material directly to apply it to both sides.")
        self._check_geometry_clearance(shape.bounds, vacuum=self._vacuum(material))
        if isinstance(material, materials.Material):
            eps, mu = bulk_values(material, form="scalar")
            if mu == 0 or not material.is_passive:
                raise ConfigurationError(
                    "Antenna power accounting requires passive media and nonzero mu."
                )
        elif material != materials.PEC and not isinstance(
            material, (materials.SurfaceImpedance, materials.GoodConductor)
        ):
            raise ConfigurationError("Expected a bulk material, PEC, or surface impedance.")
        patches = validate_impedances(shape, material, face_impedances)
        self._regions.append((shape, material))
        if patches:
            self._face_impedances[len(self._regions)] = patches
        self._mesh = self.mesh_data = self.result = None

    def _enclosed_bounds(self):
        solids = ([shape.bounds for shape, _ in self._regions] if self._fixed_ranges is None
                  else super()._enclosed_bounds())
        return solids + [port.bounds for port in self._ports.values()]

    def _validate_port(self, name, axis):
        if not isinstance(name, str) or not name.strip() or name in self._ports:
            raise ConfigurationError("Each port needs a unique nonempty name.")
        if axis not in ("x", "y", "z"):
            raise ConfigurationError("Port axis must be x, y, or z.")

    def add_waveguide_port(
        self,
        *,
        name,
        axis,
        position,
        cross_section,
        mode=1,
        num_modes=None,
        polarization_axis=None,
        microstrip=False,
        amplitude=1.0,
        phase_deg=0.0,
    ):
        """Assign a wave port, retaining close partners of the requested channels.

        A transverse direction (u, v) orients the first member of a fundamental
        pair in the two remaining Cartesian axes, in their natural order.
        Use microstrip=True for a rectangular window at an unshielded board
        edge. Span the ground along one edge and include air around the strip.
        """
        self._validate_port(name, axis)
        if not isinstance(cross_section, shapes.Shape) or cross_section.dimension != 2:
            raise GeometryError("cross_section must be a 2D aperture shape.")
        if not isinstance(microstrip, bool):
            raise ConfigurationError("microstrip must be a boolean.")
        if microstrip and (type(cross_section) is not shapes.Rectangle or polarization_axis is not None):
            raise ConfigurationError("A microstrip port requires a rectangle without a polarization axis.")
        rank = positive_integer(mode, "mode")
        count = rank if num_modes is None else positive_integer(num_modes, "num_modes")
        if rank > count:
            raise ConfigurationError("Selected mode exceeds num_modes.")
        if polarization_axis is not None:
            axis_values = real_array(polarization_axis, "polarization_axis")
            if axis_values.shape != (2,) or not np.linalg.norm(axis_values):
                raise ConfigurationError("polarization_axis must be a nonzero pair of transverse components.")
            polarization_axis = tuple(axis_values / np.linalg.norm(axis_values))
        port = WaveguidePort(
            name,
            axis,
            finite_real(position, "position"),
            cross_section,
            count,
            rank,
            *_drive(amplitude, phase_deg),
            polarization_axis,
            microstrip,
        )
        if microstrip:
            for other in self._microstrip_ports():
                lo, hi = np.asarray(cross_section.bounds).reshape(2, 2).T
                a, b = np.asarray(other.cross_section.bounds).reshape(2, 2).T
                if (other.axis == axis and other.position == port.position
                        and np.all(np.maximum(a, lo) < np.minimum(b, hi))):
                    raise GeometryError(f"Microstrip ports {name!r} and {other.name!r} overlap.")
        self._check_geometry_clearance(port.bounds)
        self._ports[name] = port
        self._mesh = self.mesh_data = self.result = None

    def _microstrip_ports(self):
        return [p for p in self._ports.values() if isinstance(p, WaveguidePort) and p.microstrip]

    def add_discrete_port(self, *, name, axis, gap, impedance=50.0, amplitude=1.0, phase_deg=0.0):
        """Assign a box or cylindrical feed gap between conductors with a real reference impedance."""
        self._validate_port(name, axis)
        port = DiscretePort(
            name, axis, gap, positive_real(impedance, "impedance"), *_drive(amplitude, phase_deg)
        )
        self._check_geometry_clearance(port.bounds)
        self._ports[name] = port
        self._mesh = self.mesh_data = self.result = None

    def solve_port_modes(self, *, port, frequency=None, backend="cpu",
                         tracking: bool | ModeTracking=False, reference=None, selection: ModeSelection | None=None):
        """Compute the selected port's 2D ModeSet for inspection before a driven solve.

        A circular or rectangular guide with an explicit fill ending flush at
        the conducting rim can be inspected on its interior mesh interface.
        Such a preview has metadata["port_has_backing"] set to False. Driving
        the guide requires a conducting end cap and a propagating launch mode.
        A microstrip port uses the board-side trace and can be driven without a cap.
        """
        if not isinstance(self._ports.get(port), WaveguidePort):
            raise ConfigurationError(f"Expected a waveguide port, got {port!r}.")
        config = resolve_tracking(tracking,reference)
        selection = resolve_selection(selection)
        if selection.direction != "forward":
            raise ConfigurationError("Port modes use the forward direction relative to the reference plane.")
        f = self.frequency if frequency is None else positive_real(frequency, "frequency")
        self._ensure_mesh(f)
        walls, metal = self._metal_faces()
        section = self._waveguide_section(self._ports[port], metal, walls, preview=True)
        if self._face_impedances and section.face is not None:
            # This port alone must not replace a whole explicit wall assignment.
            patch_facets(self._mesh, self._faces, np.setdiff1d(metal, section.face.find))
        # Let the 2D solver select Auto after it has assembled the port system.
        return section.solve_modes(f, self._properties(), backend,
                                   reference=reference, tracking=config, selection=selection)

    def _port_tracking(self, tracking, reference):
        if reference is not None:
            if not isinstance(reference, Mapping) or any(
                not isinstance(self._ports.get(name), WaveguidePort) for name in reference):
                raise ConfigurationError("reference must map named waveguide ports to port mode sets.")
        return resolve_tracking(tracking,reference)

    def set_excitation(self, *, port, amplitude, phase_deg=0.0):
        """Set the incident power-wave magnitude in sqrt(W) and phase in degrees."""
        if port not in self._ports:
            raise ConfigurationError(f"Unknown port {port!r}.")
        amplitude, phase_deg = _drive(amplitude, phase_deg)
        self._ports[port] = replace(self._ports[port], amplitude=amplitude, phase_deg=phase_deg)
        self.result = None

    def configure_s_parameter_convergence(self, *, tolerance=None, minimum_passes=3, consecutive_checks=1):
        """Stop physical adaptation on the maximum change in the complex port matrix."""
        minimum = positive_integer(minimum_passes, "minimum_passes", minimum=2)
        checks = positive_integer(consecutive_checks, "consecutive_checks")
        self._s_parameter_check = (None if tolerance is None else _SParameterConvergence(
            positive_real(tolerance, "tolerance"), minimum, checks))

    def mesh(self, preset: str | None=None, *, max_element_size=None, wavelength_elements=None, cad_point_size=None, element_order=2,
             geometry_order: int | str=2, quadrature_order=DEFAULT_QUADRATURE_ORDER, geometry_tolerance=None, resolve_skin_depth=False):
        preset = mesh_preset(preset, max_element_size=max_element_size, wavelength_elements=wavelength_elements)
        if wavelength_elements is not None:
            if max_element_size is not None:
                raise ConfigurationError("Choose wavelength_elements or max_element_size.")
            wavelength_elements = positive_real(wavelength_elements, "wavelength_elements")
        if cad_point_size is not None:
            cad_point_size = positive_real(cad_point_size, "cad_point_size")
        if self._adaptive_sizes is not None:
            return self._mesh_at(self._mesh_frequency, max_element_size, element_order, quadrature_order,
                                 self._wavelength_elements, self._cad_point_size, preset, geometry_tolerance, resolve_skin_depth, geometry_order)
        return self._mesh_at(self.frequency, max_element_size, element_order, quadrature_order,
                             wavelength_elements, cad_point_size, preset, geometry_tolerance, resolve_skin_depth, geometry_order)

    def _mesh_at(self, frequency, max_element_size, element_order, quadrature_order,
                 wavelength_elements, cad_point_size, preset=None, geometry_tolerance=None, resolve_skin_depth=False, geometry_order=2):
        element_order, quadrature_order = field_orders(element_order, quadrature_order, (1, 2))
        if not self._regions:
            raise GeometryError("Add antenna and feed geometry before meshing.")
        self._surface = self._nf2ff_surface()
        size = self._driven_mesh_size(C_0 / frequency, element_order, max_element_size, preset, wavelength_elements)
        point_size = size if preset and cad_point_size is None else cad_point_size
        material_aware = max_element_size is None
        refinements = list(self._refinements)
        # The TE11 pair is sensitive to the polygonal approximation of the rim.
        # Resolve the aperture locally, even with a coarse explicit volume size.
        for port in self._ports.values():
            if isinstance(port, WaveguidePort) and isinstance(port.cross_section, shapes.Circle):
                local = port.cross_section.radius / 6
                if local < size:
                    bounds = port.bounds.reshape(3, 2)
                    bounds["xyz".index(port.axis)] += [-local / 2, local / 2]
                    refinements.append((shapes.Box(bounds=bounds), local))
        physical, snapshot, faces = build_mesh(
            self._physical_ranges(self._pml_profiles),
            self._regions,
            size,
            interior_box=self._surface,
            refinements=refinements,
            adaptive_sizes=self._adaptive_sizes,
            material_aware=material_aware,
            cad_point_size=point_size,
            wavelength=C_0 / frequency, resolve_skin_depth=resolve_skin_depth,
            geometry_order=geometry_order,
            geometry_tolerance=size / 64 if preset and geometry_tolerance is None else geometry_tolerance,
            port_apertures=[p.bounds for p in self._ports.values() if isinstance(p, WaveguidePort)],
            port_cuts=[shapes.Sheet(shape=p.cross_section, axis=p.axis, position=p.position)
                       for p in self._microstrip_ports()],
            port_gaps={p.name: p.gap for p in self._ports.values() if isinstance(p, DiscretePort)},
        )
        if self._face_impedances:
            snapshot, faces = partition_faces(physical, snapshot, faces, self._regions, self._face_impedances)
        info = {**snapshot.info, "mesh_preset": preset, "cad_point_size": point_size}
        if self._fixed_ranges is None:
            info.update(domain_bounds=self.domain_bounds, physical_bounds=self.physical_bounds,
                        domain_frequency=self._domain_frequency, pml_distance=self.pml_distance)
        snapshot = replace(snapshot, info=info)
        self._attach_pml(physical, snapshot, faces, element_order, quadrature_order)
        self._physics_mesh_options = dict(geometry_order=snapshot.info["geometry_order"], geometry_tolerance=geometry_tolerance,
                                          resolve_skin_depth=resolve_skin_depth)
        self._mesh_auto_materials = material_aware
        self._mesh_preset = preset
        self._wavelength_elements, self._mesh_frequency = wavelength_elements, frequency
        self._cad_point_size = cad_point_size
        self._size, self.result = size, None
        return self.mesh_data

    def _ensure_mesh(self, max_frequency):
        if not self._ports:
            raise ConfigurationError("Add at least one waveguide or discrete port.")
        if self._mesh is None or (self._mesh_auto_materials and self._mesh_frequency < max_frequency):
            if self._mesh is not None:
                target = self._driven_mesh_size(C_0 / max_frequency, self._mesh_orders["element_order"],
                                                None, self._mesh_preset, self._wavelength_elements)
                if target >= self._size and not self._physics_mesh_options["resolve_skin_depth"]:
                    self._mesh_frequency = max_frequency
                    return
                from fem.common._mesh_sizing import nodal_size_targets
                self._adaptive_sizes = nodal_size_targets(self.mesh_data.coordinates, self.mesh_data.elements,
                                                         slice(0, 0), self._size)
            try:
                self._mesh_at(max_frequency, None if self._mesh_auto_materials else self._size,
                              wavelength_elements=self._wavelength_elements, cad_point_size=self._cad_point_size,
                              preset=self._mesh_preset, **self._physics_mesh_options, **self._mesh_orders)
            finally:
                self._adaptive_sizes = None

    def _metal_faces(self):
        wall_groups = [(wall_material(self._regions, self._face_impedances, key), f)
                       for key, f in self._faces.items() if is_wall(key)]
        metal = np.concatenate([f for _, f in wall_groups] or [np.empty(0, dtype=int)])
        return wall_groups, metal

    def _waveguide_section(self, port, conductors, wall_groups, *, preview=False):
        # A reference face replaces its cap condition. The edges inherit the
        # side-wall material from the faces that continue along the guide.
        axis = "xyz".index(port.axis)
        length = max(b - a for a, b in self._ranges)
        impedance_edges = {}
        for wall, faces in wall_groups:
            if wall == materials.PEC:
                continue
            vertices = self._mesh.p[axis, self._mesh.facets[:, faces]]
            side_faces = faces[np.ptp(vertices, axis=0) > length * 1e-9]
            edges = np.unique(self._mesh.f2e[:, side_faces])
            impedance_edges.update(
                (tuple(sorted(pair)), wall) for pair in self._mesh.edges[:, edges].T
            )
        metadata = self.mesh_data.metadata
        cut = None
        if port.microstrip:
            cut = self._faces.get(-1 - self._microstrip_ports().index(port))
        return port.section(
            self._mesh, tetrahedral_element(self._mesh_orders["element_order"]),
            conductors, length, metadata["element_tags"], metadata["physical_names"],
            impedance_edges, self._mesh_orders["quadrature_order"], preview=preview, cut=cut,
            geometry_order=self.mesh_data.info["geometry_order"],
        )

    def _prepare(self, max_frequency):
        self._ensure_mesh(max_frequency)
        basis = Basis(
            self._mesh, tetrahedral_element(self._mesh_orders["element_order"]),
            elements=np.arange(len(self.mesh_data.elements)), intorder=self._mesh_orders["quadrature_order"]
        )
        wall_groups, metal = self._metal_faces()
        conductors = metal.copy()
        sections = {}
        boundaries = dict(self.mesh_data.metadata["boundary_facets"])
        for port in self._ports.values():
            if isinstance(port, DiscretePort):
                if port.name in self.mesh_data.metadata.get("gaps_in_metal", ()):
                    raise GeometryError(f"Gap {port.name!r} must be filled with bulk material or vacuum.")
                cells = self.mesh_data.metadata["port_gap_cells"][port.name]
                sections[port.name] = port.voltage_trace(basis, metal, cells)
                continue
            section = self._waveguide_section(port, conductors, wall_groups)
            facets = section.face.find
            conductors = np.setdiff1d(conductors, facets)
            boundaries[f"port:{port.name}"] = self._mesh.facets[:, facets].T
            if section.rear is not None:
                boundaries[f"port_rear:{port.name}"] = self._mesh.facets[:, section.rear].T
            sections[port.name] = section
        pec = np.concatenate(
            [f for mat, f in wall_groups if mat == materials.PEC] or [np.empty(0, dtype=int)]
        )
        remaining = np.intersect1d(pec, conductors)
        boundaries["pec"] = self._mesh.facets[:, remaining].T
        boundaries["sibc"] = self._mesh.facets[:, np.setdiff1d(conductors, remaining)].T
        metadata = {**self.mesh_data.metadata, "boundary_facets": boundaries}
        if self._face_impedances:
            metadata["face_impedance_facets"] = patch_facets(self._mesh, self._faces, conductors)
        self.mesh_data = replace(self.mesh_data, metadata=metadata)
        fixed = basis.get_dofs(facets=np.union1d(remaining, self._pml_wall)).all()
        return basis, basis.complement_dofs(fixed), sections, conductors

    def _adapt_frequency(self, frequency, selected, max_refinements, adaptive_tolerance,
                         max_elements, max_dofs, pml_tolerance, pml_observable, max_pml_refinements,
                         tracking=None, reference=None):
        prepared = None
        check = self._s_parameter_check
        if adaptive_tolerance is None:
            adaptive_tolerance = check.tolerance if check is not None else .02

        def solve_once():
            nonlocal prepared, reference
            prepared = self._prepare(frequency)
            self.result = self._solve(frequency, selected, *prepared, estimate=True,
                                      reference=reference, tracking=tracking)
            if tracking is not None:
                reference = self.result.port_modes
            return self.result

        absorber = AbsorberCheck(adaptive_tolerance if pml_tolerance is None else pml_tolerance,
                                 pml_observable, max_pml_refinements)
        result = run_adaptive(self, solve_once, lambda result: self._estimate, self._refine_driven,
                              max_refinements=max_refinements, adaptive_tolerance=adaptive_tolerance,
                              max_elements=max_elements, max_dofs=max_dofs,
                              error_type=ConfigurationError, absorber=absorber,
                              physical_check=check)
        return result, prepared

    def solve(self, *, backend="auto", max_refinements=8, adaptive_tolerance=None,
              max_elements=None, max_dofs=None, pml_tolerance=None, pml_observable=None,
              max_pml_refinements=3, tracking: bool | ModeTracking=False, reference=None):
        """Adapt against all independent port excitations, then report their coherent superposition."""
        self.result, _ = self._adapt_frequency(
            self.frequency, backend, max_refinements, adaptive_tolerance,
            max_elements, max_dofs, pml_tolerance, pml_observable, max_pml_refinements,
            self._port_tracking(tracking, reference), reference
        )
        return self.result

    def sweep(self, *, frequencies, backend="auto", max_refinements=8, adaptive_tolerance=None,
              max_elements=None, max_dofs=None, pml_tolerance=None, pml_observable=None,
              max_pml_refinements=3, adaptation_frequencies=None, tracking: bool | ModeTracking=False, reference=None):
        """Adapt at representative frequencies and evaluate all ports on the final shared mesh."""
        tracking = self._port_tracking(tracking,reference)
        fs = real_array(frequencies, "frequencies")
        if fs.ndim != 1 or not len(fs) or (fs <= 0).any() or (np.diff(fs) <= 0).any():
            raise ConfigurationError("Sweep frequencies must be positive and strictly increasing.")
        selected = backend
        from fem.adaptivity.policy import validate_controls
        remaining, _ = validate_controls(max_refinements, adaptive_tolerance if adaptive_tolerance is not None else .02,
                                         ConfigurationError)
        samples = adaptation_samples(fs, adaptation_frequencies)
        adapted = []
        for index, frequency in enumerate(samples[:-1]):
            if remaining < 2:
                break
            budget = max(1, remaining // (len(samples) - index))
            self._ensure_mesh(fs[-1])
            preliminary, _ = self._adapt_frequency(frequency, selected, budget, adaptive_tolerance, max_elements,
                                                    max_dofs, pml_tolerance, pml_observable, max_pml_refinements,
                                                    tracking, reference)
            remaining -= len(preliminary.solve_info["adaptive_history"]) - 1
            max_pml_refinements -= sum(step["status"] == "pml_refine" for step in preliminary.solve_info["adaptive_history"])
            adapted.append(float(frequency))
        adapted.append(float(fs[-1]))
        lower = []
        for frequency in frequency_steps(fs, descending=tracking is not None):
            if frequency == fs[-1]:
                highest, prepared = self._adapt_frequency(
                    frequency, selected, remaining, adaptive_tolerance, max_elements, max_dofs,
                    pml_tolerance, pml_observable, max_pml_refinements, tracking, reference)
                highest.metadata["mesh_adaptation_frequency"] = frequency
                highest.metadata["mesh_adaptation_frequencies"] = adapted
            else:
                previous = lower[-1] if lower else highest
                case = self._solve(frequency, selected, *prepared,
                                   reference=previous.port_modes if tracking is not None else None, tracking=tracking)
                case.metadata["mesh_adaptation_frequency"] = highest.frequency
                case.metadata["mesh_adaptation_frequencies"] = adapted
                lower.append(case)
        if tracking is not None:
            lower.reverse()
        self.result = AntennaSweep((*lower, highest))
        return self.result

    def _properties(self):
        return [(1.0, 1.0)] + [
            bulk_values(m, form="scalar") if isinstance(m, materials.Material) else (1.0, 1.0)
            for _, m in self._regions
        ]

    def _solve(self, frequency, backend, basis, free, sections, conductors, *, estimate=False,
               reference=None, tracking=None):
        from time import perf_counter
        start = perf_counter()
        request = backend
        k = 2 * np.pi * frequency / C_0
        quadrature = self._mesh_orders["quadrature_order"]
        tags = self.mesh_data.metadata["element_tags"]
        props = self._properties()
        eps, mu = np.asarray(props, dtype=complex)[tags].T

        @BilinearForm(dtype=complex)
        def interior(u, v, w):
            return dot(curl(u), curl(v)) / mu[:, None] - k * k * eps[:, None] * dot(u, v)

        @BilinearForm(dtype=complex)
        def impedance(u, v, w):
            return 1j * k * (dot(u, v) - dot(u, w.n) * dot(v, w.n))

        matrix = asm(interior, basis) + shell_matrix(
            basis, len(tags), self._physical_ranges(self._pml_profiles), self._pml_profiles, k
        )
        natural_walls, wall_keys = [], []
        for key, facets in self._faces.items():
            if not is_wall(key):
                continue
            material = wall_material(self._regions, self._face_impedances, key)
            if material == materials.PEC:
                continue
            facets = np.intersect1d(facets, conductors)
            if not len(facets):
                continue
            ratio = ETA_0 / material.at_frequency(frequency=frequency)
            face = FacetBasis(self._mesh, basis.elem, facets=facets, intorder=quadrature)
            matrix += ratio * asm(impedance, face)
            natural_walls.append((facets, ratio))
            wall_keys.append(key)

        # The modal condition acts on the board side of each port cut only.
        # Terminate the independent exterior trace with vacuum admittance.
        rear_faces = []
        for port in self._microstrip_ports():
            rear = sections[port.name].rear
            face = FacetBasis(self._mesh, basis.elem, facets=rear, intorder=quadrature, dofs=basis.dofs)
            matrix += asm(impedance, face)
            rear_faces.append(face)

        ports = tuple(self._ports.values())
        plan = direct_plan(request, dofs=len(free), dimension=3, rhs=len(ports), nnz=matrix.nnz)
        backend = plan.backend
        rhs = np.zeros((basis.N, len(ports)), dtype=complex)
        outputs = {}
        port_modes, flux_operators = {}, {}
        loads, traces = [], []
        factor = 1j * k * ETA_0
        port_profiles = {}
        for col, port in enumerate(ports):
            section = sections[port.name]
            if isinstance(port, DiscretePort):
                voltage = section
                scale = np.sqrt(2 * port.impedance)
                loads.append((factor / port.impedance) * voltage)
                traces.append(voltage.T)
                rhs[:, col] = (2 * factor * scale / port.impedance) * voltage.toarray().ravel()
                outputs[port.name, port.mode] = voltage.T / scale
                continue
            port_backend = "cpu" if backend in ("hybrid", "gpu") else backend
            modes = section.solve_modes(frequency, props, port_backend,
                                        reference=reference.get(port.name) if reference is not None else None,
                                        tracking=tracking)
            if modes[port.mode - 1].metadata["classification"] != "propagating":
                raise ConfigurationError(
                    f"{port.name} mode {port.mode} is below cutoff at {frequency:g} Hz."
                )
            port_modes[port.name] = modes
            load, projector, flux, profiles = section.operators(modes)
            port_profiles[col] = profiles
            loads.append(factor * load)
            traces.append(projector)
            rhs[:, col] = 2 * factor * load[:, port.mode - 1].toarray().ravel()
            flux_operators[col] = projector, flux
            for rank, mode in enumerate(modes, 1):
                if mode.metadata["classification"] == "propagating":
                    outputs[port.name, rank] = projector[rank - 1, :]

        # Each port imposes a low-rank update L P E to the volume equation.
        # Introduce its modal amplitudes y = P E as unknowns. Eliminating y
        # recovers exactly the DtN/gap operator, without a dense clique across
        # every pair of port DOFs (especially expensive on a refined gap).
        load = hstack(loads, format="csr")[free]
        trace = vstack(traces, format="csc")[:, free]
        reduced = bmat([[matrix[free][:, free], load],
                        [-trace, eye(trace.shape[0])]], format="csr")
        reduced_rhs = np.vstack((rhs[free], np.zeros((trace.shape[0], len(ports)), dtype=complex)))
        # A closed PEC guide can isolate its ports completely from the exterior.
        # Source-free disconnected blocks have zero driven field, including in the PML.
        count, component = connected_components(reduced, directed=False)
        if count > 1:
            driven = np.any(reduced_rhs != 0, axis=1)
            active = np.isin(component, np.unique(component[driven]))
            reduced = reduced[active][:, active]
            reduced_rhs = reduced_rhs[active]
            free = free[active[:len(free)]]
        report_system(self, basis.mesh, quadrature, basis.N, len(free), backend, frequency=frequency,
                      physical_elements=len(tags), ports=len(ports), system_unknowns=reduced.shape[0])
        if backend == "cpu":
            solutions = splu(reduced.tocsc()).solve(reduced_rhs)
        else:
            solutions = accelerated_solve(reduced, reduced_rhs, backend)
        if not np.isfinite(solutions).all():
            raise SolverError(f"Nonfinite antenna solution at {frequency:g} Hz.")
        errors = check_linear_solution(reduced, solutions, reduced_rhs)
        solutions = solutions[:len(free)]
        incident = np.array([p.drive for p in ports])
        coeff = np.zeros(basis.N, dtype=complex)
        if estimate:
            combined = np.zeros(len(tags))
            worst = 0.
            worst_components = {}
            absorber = self._physical_ranges(self._pml_profiles), self._pml_profiles
            domain_report = {}
            cache = {} if len(ports) > 1 else None
            for excitation, column in enumerate(solutions.T):
                coeff[free] = column
                port_traces, gap_sources = [], []
                for col, port in enumerate(ports):
                    if isinstance(port, DiscretePort):
                        cells = self.mesh_data.metadata["port_gap_cells"][port.name]
                        axis = "xyz".index(port.axis)
                        span = np.diff(np.asarray(port.bounds).reshape(3, 2)[axis]).item()
                        area = basis.dx[cells].sum() / span
                        voltage = (sections[port.name].T @ coeff).item()
                        drive = 2 * np.sqrt(2 * port.impedance) if col == excitation else 0.
                        source = 1j * ETA_0 * (drive - voltage) / (port.impedance * area)
                        gap_sources.append((cells, axis, source))
                    else:
                        amplitudes = flux_operators[col][0] @ coeff
                        if col == excitation:
                            amplitudes[port.mode - 1] -= 2
                        prescribed = 1j * ETA_0 * np.einsum("m,mifq->ifq", amplitudes, port_profiles[col])
                        port_traces.append((sections[port.name].face, prescribed))
                indicators, residual, components, report = driven_residual(
                    basis, coeff, eps, 1 / mu, k, quadrature,
                    walls=natural_walls + [(face.find, 1.0) for face in rear_faces],
                    gap_sources=gap_sources, port_traces=port_traces, absorber=absorber, cache=cache,
                    marking_weights=self._marking_weights)
                for key, value in report.items():
                    domain_report[key] = max(value, domain_report.get(key, 0.))
                if not np.isfinite(residual):
                    raise SolverError("Nonfinite adaptive residual for an antenna port excitation.")
                combined = np.maximum(combined, indicators)
                if residual >= worst:
                    worst, worst_components = residual, components
            self._estimate = combined, worst, worst_components, domain_report
        coeff[free] = solutions @ incident
        channels = tuple((p.name, p.mode) for p in ports)
        modal_s = {}
        for key, projector in outputs.items():
            row = (projector[:, free] @ solutions).ravel()
            if key in channels:
                row[channels.index(key)] -= 1.0
            modal_s[key] = row
        accepted = 0.0
        for col, port in enumerate(ports):
            if isinstance(port, DiscretePort):
                b = modal_s[channels[col]] @ incident
                accepted += abs(incident[col]) ** 2 - abs(b) ** 2
            else:
                projector, flux = flux_operators[col]
                total = projector @ coeff
                inward = -total.copy()
                inward[port.mode - 1] += 2 * incident[col]
                accepted += np.vdot(inward, flux @ total).real
        electric = basis.interpolate(coeff)
        bulk_loss = _bulk_loss(electric, basis.dx, eps, mu, k)
        field, magnetic, current, current_vertices = _recover_fields(
            basis, coeff, mu, k, conductors, electric=electric, quadrature_order=quadrature
        )
        del electric
        surface = HuygensSurface.sample(self._mesh, basis.elem, self._surface, coeff, k, quadrature)
        losses = surface_losses(basis, coeff, quadrature, wall_keys, natural_walls, self._regions)
        if rear_faces:
            losses["port_rear_power_w"] = sum(float(trace_power(face, coeff, 1 / ETA_0).sum())
                                               for face in rear_faces)
        return AntennaResult(
            frequency,
            channels,
            incident,
            modal_s,
            surface,
            surface.radiated_power(),
            self.mesh_data,
            field,
            port_modes,
            self._mesh.facets[:, conductors].T,
            current,
            float(accepted),
            {
                **losses,
                "bulk_loss_w": bulk_loss,
                "backend": backend, "requested_backend": str(request), **plan.diagnostics(),
                "linear_backward_errors": errors, "solve_seconds": perf_counter() - start,
                "ndofs": basis.N, "element_order": self._mesh_orders["element_order"],
                "geometry_order": self.mesh_data.info["geometry_order"],
                "quadrature_order": quadrature,
                "reference_impedances": {
                    p.name: p.impedance for p in ports if isinstance(p, DiscretePort)
                },
                "method": DIRECT_SOLVE_METHODS[backend],
            },
            magnetic_field=magnetic,
            surface_current_vertices=current_vertices,
        )
