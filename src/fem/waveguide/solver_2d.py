"""Public two-dimensional full-vector finite-element mode solver.

The geometry is continuous until :meth:`ModeSolver2D.discretize` is called.
Placing an object does not rasterize it, and changing the scene invalidates the
mesh rather than modifying material arrays in place.

Fields use ``exp(+1j*omega*t - 1j*beta*z)`` throughout.  Consequently a
forward passive mode has ``Im(beta) <= 0`` and attenuation ``-Im(beta)``.
"""

from __future__ import annotations

from fem.common.progress import report_system
from fem.common.validation import positive_integer as _positive_integer
from fem.common.validation import positive_real as _positive_real
from fem.common.validation import finite_complex as _finite_complex
from fem.common import materials
from .scene import WaveguideScene2D

from fem.common.modal_sweep import ModalSolverMixin

from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
from typing import Any, Literal

from fem.common.discretization import DEFAULT_QUADRATURE_ORDER
import numpy as np
from fem.common._mesh_sizing import preset_edge, refined_size_targets
from fem.adaptivity._budget import check_candidate
from fem.common._cell_material import CellMaterial
from numpy.typing import ArrayLike, NDArray

from .assembly import (
    ModeFEMSystem2D,
    evaluate_material,
    assemble_mode_system_2d,
    solve_qep_candidates,
)
from .boundaries import (
    good_conductor_surface_impedance,
    validate_surface_impedance,
)
from fem.common.constants import C_0, ETA_0
from .exceptions import (
    BackendCapabilityError,
    ConfigurationError,
    NotDiscretizedError,
    SolverError,
    StaleDiscretizationError,
)
from .geometry import (
    BoundaryRegion,
    Circle,
    GeometryModel2D,
    MeshRefinement,
    PMLSpec,
    Polygon,
    Rectangle,
    Region,
    Shape2D,
)
from fem.common.diagonal import DiagonalMaterial, MaterialInput
from .meshing import FEMMesh2D, discretize_2d
from .results import Mode, ModeSet, SampledFields


ComplexArray = NDArray[np.complex128]
FloatArray = NDArray[np.float64]
Direction = Literal["forward", "backward", "all"]

_COMPONENT_ORDER = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")


def _optional_refinement_factor(value: Any, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        raise ConfigurationError(f"{name} must be in (0, 1] or None.")
    result = float(value)
    if not np.isfinite(result) or not 0.0 < result <= 1.0:
        raise ConfigurationError(f"{name} must be in (0, 1] or None.")
    return result


def _forward_root(value: complex) -> complex:
    """Choose the ``+z`` branch for the package's time convention."""

    root = complex(np.sqrt(complex(value)))
    tolerance = 64.0 * np.finfo(float).eps * max(1.0, abs(root))
    if root.real < -tolerance or (
        abs(root.real) <= tolerance and root.imag > tolerance
    ):
        root = -root
    return root


class ModeSolver2D(WaveguideScene2D, ModalSolverMixin):
    """Full-vector 2D FEM waveguide mode solver.

    Parameters are physical SI values.  A scalar ``x_range`` or ``y_range``
    denotes ``(0, extent)``; a pair denotes explicit lower and upper bounds.
    Geometry can be placed in any order before an explicit call to
    :meth:`mesh`.
    """

    _pml_axes = "xy"

    def __init__(self, *, frequency: float, x_range: float | Sequence[float], y_range: float | Sequence[float], background_material: materials.Material=materials.vacuum, boundary: materials.IdealBoundary=materials.PEC) -> None:
        self._init_scene(background_material=background_material)
        background_epsilon, background_mu = materials.bulk_values(background_material)
        if not isinstance(boundary, materials.IdealBoundary):
            raise ConfigurationError('boundary must be materials.PEC or materials.PMC.')
        boundary = boundary.kind
        self.frequency = _positive_real(frequency, "frequency")
        self.omega = 2.0 * np.pi * self.frequency
        self.k0 = self.omega / C_0

        self.geometry = GeometryModel2D(
            x_range,
            y_range,
            DiagonalMaterial(background_epsilon, background_mu),
        )
        self.geometry.set_outer_boundary(boundary)
        self.x_span = self.geometry.x_span
        self.y_span = self.geometry.y_span
        self.x_range = self.x_span
        self.y_range = self.y_span

        self._mesh_data: FEMMesh2D | None = None
        self._system: ModeFEMSystem2D | None = None
        self._discretized_revision: int | None = None
        self._result: ModeSet | None = None
        self._discretization_settings: dict[str, object] | None = None
        self._mode_reference = None
        self._symmetry_cache = None
        self._invalidate_solution()
        self.geometry.add_change_listener(self._geometry_changed)

    # ------------------------------------------------------------------
    # Continuous geometry
    # ------------------------------------------------------------------
    def _invalidate_solution(self) -> None:
        self._result = None
        self.modes: ModeSet | None = None
        self.eigenvalues: ComplexArray | None = None
        self.eigenvectors: ComplexArray | None = None
        self.coefficients: ComplexArray | None = None
        self.neff: ComplexArray | None = None
        self.beta: ComplexArray | None = None
        self.alpha: FloatArray | None = None
        for name in _COMPONENT_ORDER:
            setattr(self, name, None)

    def _invalidate_discretization(self) -> None:
        self._mesh_data = None
        self._system = None
        self._discretized_revision = None
        self._invalidate_solution()

    def _geometry_changed(self) -> None:
        self._mode_reference = None
        self._symmetry_cache = None
        self._invalidate_discretization()

    @staticmethod
    def _unused_subpixels(subpixels: int | None) -> None:
        if subpixels is None:
            return
        _positive_integer(subpixels, "subpixels")

    def _add_rectangle_impl(self, *, epsilon: MaterialInput, mu: MaterialInput, x_range: Sequence[float], y_range: Sequence[float], name: str | None=None) -> Region:
        """Place a conformingly meshed rectangular material region."""

        handle = self.geometry.add_region(
            Rectangle(tuple(x_range), tuple(y_range)),
            DiagonalMaterial(epsilon, mu),
            name=name,
        )
        self._geometry_changed()
        return handle

    def _add_circle_impl(self, *, epsilon: MaterialInput, mu: MaterialInput, center: Sequence[float], r1: float, r2: float | None=None, name: str | None=None) -> Region:
        """Place a circular or annular material region."""

        handle = self.geometry.add_region(
            Circle(tuple(center), r1, r2),  # type: ignore[arg-type]
            DiagonalMaterial(epsilon, mu),
            name=name,
        )
        self._geometry_changed()
        return handle

    def _add_polygon_impl(self, *, epsilon: MaterialInput, mu: MaterialInput, points: Sequence[Sequence[float]], name: str | None=None) -> Region:
        """Place an arbitrary simple polygon material region."""

        vertices = tuple((float(point[0]), float(point[1])) for point in points)
        handle = self.geometry.add_region(
            Polygon(vertices), DiagonalMaterial(epsilon, mu), name=name
        )
        self._geometry_changed()
        return handle

    def _add_triangle_impl(self, *, epsilon: MaterialInput, mu: MaterialInput, p1: Sequence[float], p2: Sequence[float], p3: Sequence[float], name: str | None=None) -> Region:
        """Place a triangular material region."""

        return self._add_polygon_impl(epsilon, mu, (p1, p2, p3), name=name)

    def add_mesh_refinement(self, *, shape: Shape2D, max_element_size: float, transition_width: float=0.0, name: str | None=None) -> MeshRefinement:
        """Place a local mesh-size control without changing the physics.

        ``shape`` may be a :class:`Rectangle`, :class:`Circle`, or
        :class:`Polygon`.  The shape becomes an exact OCC partition during
        :meth:`mesh`; it does not create a material or boundary object.
        """

        if isinstance(transition_width, (bool, np.bool_)):
            raise ConfigurationError(
                "transition_width must be finite and nonnegative."
            )
        handle = self.geometry.add_mesh_refinement(
            shape,
            _positive_real(max_element_size, "max_element_size"),
            transition_width=(
                0.0
                if transition_width == 0.0
                else _positive_real(transition_width, "transition_width")
            ),
            name=name,
        )
        self._geometry_changed()
        return handle

    def _add_wall(
        self,
        kind: str,
        x_range: Sequence[float],
        y_range: Sequence[float],
        *,
        components: Sequence[str] | str | None,
        name: str | None,
    ) -> BoundaryRegion:
        if components is not None:
            raise BackendCapabilityError(
                "Component-selective conductor masks are a Yee-grid feature; "
                "the FEM backend applies PEC/PMC trace conditions to the complete wall."
            )
        handle = self.geometry.add_boundary(
            Rectangle(tuple(x_range), tuple(y_range)), kind, name=name
        )
        self._geometry_changed()
        return handle

    def _add_pec_impl(self, *, x_range: Sequence[float] | None=None, y_range: Sequence[float] | None=None, shape: Shape2D | None=None, clip: bool=False, components: Sequence[str] | str | None=None, name: str | None=None) -> BoundaryRegion | None:
        """Add a PEC object, or select PEC for the outer wall.

        Supply either both rectangle ranges (metres), or ``shape`` as a
        Rectangle, Circle (including an annulus), or Polygon. With ``clip=True``,
        only the intersection of the object with the model bounds is removed.
        This permits a circular outer conductor to cover the rectangular model
        corners. Clipping defaults to False; out-of-bounds objects then raise
        GeometryError. With no object, select the outer PEC wall.
        """

        if shape is not None:
            if x_range is not None or y_range is not None:
                raise ConfigurationError("Provide shape or rectangle ranges, not both.")
            if components is not None:
                raise BackendCapabilityError("PEC shapes apply the complete tangential trace condition.")
            handle = self.geometry.add_boundary(shape, "pec", name=name, clip=clip)
            self._geometry_changed()
            return handle
        if clip:
            raise ConfigurationError("clip=True requires a PEC shape.")

        if x_range is None and y_range is None:
            if components is not None or name is not None:
                raise ConfigurationError(
                    "components/name apply only to an internal PEC rectangle."
                )
            self._set_outer_boundary_impl(kind="pec")
            return None
        if x_range is None or y_range is None:
            raise ConfigurationError(
                "Provide both x_range and y_range for an internal PEC object."
            )

        return self._add_wall(
            "pec", x_range, y_range, components=components, name=name
        )

    def _add_pmc_impl(self, *, x_range: Sequence[float] | None=None, y_range: Sequence[float] | None=None, components: Sequence[str] | str | None=None, name: str | None=None) -> BoundaryRegion | None:
        """Add an internal PMC object, or select PMC for the outer wall."""

        if x_range is None and y_range is None:
            if components is not None or name is not None:
                raise ConfigurationError(
                    "components/name apply only to an internal PMC rectangle."
                )
            self._set_outer_boundary_impl(kind="pmc")
            return None
        if x_range is None or y_range is None:
            raise ConfigurationError(
                "Provide both x_range and y_range for an internal PMC object."
            )

        return self._add_wall(
            "pmc", x_range, y_range, components=components, name=name
        )

    def _add_impedance_surface_impl(self, *, Zs: complex | None=None, preset: str | None=None, x_range: Sequence[float], y_range: Sequence[float], name: str | None=None) -> BoundaryRegion:
        """Add an opaque conductor whose exposed facets obey scalar SIBC.

        Supply exactly one of ``Zs`` (ohms) or a good-conductor metal
        ``preset`` such as ``"Cu"``.  Presets are evaluated at this solver's
        frequency using the package's ``exp(+j*omega*t)`` convention.
        """

        if (Zs is None) == (preset is None):
            raise ConfigurationError("Provide exactly one of Zs or preset.")
        impedance = (
            good_conductor_surface_impedance(preset, self.frequency)
            if preset is not None
            else validate_surface_impedance(Zs)  # type: ignore[arg-type]
        )
        handle = self.geometry.add_boundary(
            Rectangle(tuple(x_range), tuple(y_range)),
            "impedance",
            impedance=impedance,
            name=name,
        )
        self._geometry_changed()
        return handle



    def _set_outer_boundary_impl(self, *, kind: str) -> None:
        self.geometry.set_outer_boundary(kind)
        self._geometry_changed()

    def _remove_impl(
        self, handle: Region | BoundaryRegion | MeshRefinement | PMLSpec
    ) -> None:
        """Remove a placed object and invalidate any existing mesh."""

        if isinstance(handle, PMLSpec):
            try:
                self.geometry.pmls.remove(handle)
            except ValueError as exc:
                raise ConfigurationError(
                    "The PML handle does not belong to this solver."
                ) from exc
            self.geometry._changed()
        else:
            self.geometry.remove(handle)
        self._geometry_changed()

    # ------------------------------------------------------------------
    # Explicit discretization
    # ------------------------------------------------------------------
    @property
    def discretized(self) -> bool:
        return self._mesh_data is not None and self._system is not None

    @property
    def mesh_data(self):
        return self._mesh_data


    @property
    def native_mesh(self) -> Any:
        """Return the underlying scikit-fem triangular mesh."""

        return self.mesh_data.mesh

    @property
    def system(self) -> ModeFEMSystem2D:
        if self._system is None:
            raise NotDiscretizedError("Call mesh() before requesting the FEM system.")
        return self._system

    @property
    def result(self):
        return self._result


    def _background_refractive_index(self) -> float:
        item = self.geometry.background
        epsilon = np.asarray(item.eps_r, dtype=np.complex128)
        permeability = np.asarray(item.mu_r, dtype=np.complex128)
        return float(np.sqrt(np.max(np.abs(epsilon)) * np.max(np.abs(permeability))))

    def _mesh_impl(
        self,
        *,
        adaptive_sizes=None,
        geometry_tolerance: float | None = None,
        max_element_size: float | None = None,
        resolution: tuple[int, int] | None = None,
        preset: str | None = None,
        wavelength_elements: int = 4,
        material_aware: bool = True,
        interface_refinement: float | None = 0.7,
        interface_refinement_width: float | None = None,
        boundary_refinement: float | None = 0.5,
        boundary_refinement_width: float | None = None,
        element_order: int = 2,
        quadrature_order: int = DEFAULT_QUADRATURE_ORDER,
    ) -> FEMMesh2D:
        """Mesh the scene and assemble its analytic quadratic pencil.

        Material-aware sizing is enabled by default: higher local propagation
        wavenumber produces smaller elements while ``max_element_size`` stays
        a global characteristic-size target.  ``interface_refinement`` and
        ``boundary_refinement`` are optional size multipliers in ``(0, 1]``;
        ``None`` disables the corresponding distance field.  PEC, PMC, and
        impedance walls all participate in boundary sizing.
        """

        if preset is not None:
            span = min(np.ptp(self.x_span), np.ptp(self.y_span))
            wavelength = self.wavelength / max(self._background_refractive_index(), 1.)
            max_element_size = preset_edge(preset, wavelength, 2, element_order, span / 4)
        return self._discretize(
            max_element_size=max_element_size,
            resolution=resolution,
            wavelength_elements=wavelength_elements,
            material_aware=material_aware,
            interface_refinement=interface_refinement,
            interface_refinement_width=interface_refinement_width,
            boundary_refinement=boundary_refinement,
            boundary_refinement_width=boundary_refinement_width,
            element_order=element_order,
            quadrature_order=quadrature_order,
            refinement_scale=1.0,
            geometry_tolerance=geometry_tolerance,
            adaptive_sizes=adaptive_sizes,
        )

    def _discretize(
        self,
        *,
        max_element_size: float | None,
        resolution: tuple[int, int] | None,
        wavelength_elements: int,
        material_aware: bool,
        interface_refinement: float | None,
        interface_refinement_width: float | None,
        boundary_refinement: float | None,
        boundary_refinement_width: float | None,
        element_order: int,
        quadrature_order: int,
        refinement_scale: float,
        geometry_tolerance: float | None = None,
        adaptive_sizes=None,
    ) -> FEMMesh2D:

        wavelength_count = _positive_integer(
            wavelength_elements, "wavelength_elements", minimum=4
        )
        order = _positive_integer(element_order, "element_order")
        quadrature = _positive_integer(
            quadrature_order, "quadrature_order", minimum=2 * order
        )
        if not isinstance(material_aware, (bool, np.bool_)):
            raise ConfigurationError("material_aware must be a boolean.")
        interface_factor = _optional_refinement_factor(
            interface_refinement, "interface_refinement"
        )
        boundary_factor = _optional_refinement_factor(
            boundary_refinement, "boundary_refinement"
        )
        interface_width = (
            None
            if interface_refinement_width is None
            else _positive_real(
                interface_refinement_width, "interface_refinement_width"
            )
        )
        boundary_width = (
            None
            if boundary_refinement_width is None
            else _positive_real(
                boundary_refinement_width, "boundary_refinement_width"
            )
        )
        if interface_width is not None and interface_factor is None:
            raise ConfigurationError(
                "interface_refinement_width requires interface_refinement."
            )
        if boundary_width is not None and boundary_factor is None:
            raise ConfigurationError(
                "boundary_refinement_width requires boundary_refinement."
            )
        if max_element_size is not None:
            maximum = _positive_real(max_element_size, "max_element_size")
        elif resolution is None:
            width = self.x_span[1] - self.x_span[0]
            height = self.y_span[1] - self.y_span[0]
            wavelength_size = C_0 / self.frequency / (
                wavelength_count * max(self._background_refractive_index(), 1.0)
            )
            maximum = min(wavelength_size, min(width, height) / 4.0)
        else:
            maximum = None

        unsupported = [
            boundary
            for boundary in self.geometry.boundaries
            if boundary.kind not in ("pec", "pmc", "impedance")
        ]
        if unsupported:
            kinds = ", ".join(sorted({item.kind for item in unsupported}))
            raise ConfigurationError(
                f"Unsupported internal FEM boundary kind(s): {kinds}."
            )

        mesh_data = discretize_2d(
            self.geometry,
            adaptive_sizes=adaptive_sizes,
            geometry_tolerance=geometry_tolerance,
            max_element_size=maximum,
            resolution=resolution,
            element_order=order,
            material_aware=bool(material_aware),
            vacuum_wavenumber=self.k0,
            wavelength_elements=wavelength_count,
            interface_refinement=interface_factor,
            interface_refinement_width=interface_width,
            boundary_refinement=boundary_factor,
            boundary_refinement_width=boundary_width,
            _refinement_scale=refinement_scale,
        )
        check_candidate(self, mesh_data.mesh, order, mixed=True)
        system = self._assemble_mesh(mesh_data, order, quadrature)
        self._invalidate_solution()
        self._mesh_data = mesh_data
        self._system = system
        self._pml_strength_step = 0
        self._discretized_revision = self.geometry.revision
        self._discretization_settings = {
            "max_element_size": maximum,
            "geometry_tolerance": geometry_tolerance,
            "resolution": resolution,
            "wavelength_elements": wavelength_count,
            "material_aware": bool(material_aware),
            "interface_refinement": interface_factor,
            "interface_refinement_width": interface_width,
            "boundary_refinement": boundary_factor,
            "boundary_refinement_width": boundary_width,
            "element_order": order,
            "quadrature_order": quadrature,
            "refinement_scale": refinement_scale,
        }
        return mesh_data

    def _reassemble_frequency(self):
        self._system = self._assemble_mesh(self.mesh_data, self._discretization_settings["element_order"],
                                           self.system.quadrature_order, self._pml_strength_step)
        self._symmetry_cache = None

    def _assemble_mesh(self, mesh_data, order, quadrature, strength_step=0):
        pec_parts = [
            mesh_data.boundary_facets[name]
            for name in ("outer_pec", "pec")
            if name in mesh_data.boundary_facets
            and mesh_data.boundary_facets[name].size
        ]
        pec_facets = (
            np.unique(np.concatenate(pec_parts)).astype(np.int64, copy=False)
            if pec_parts
            else np.empty(0, dtype=np.int64)
        )
        impedance_boundaries: list[tuple[NDArray[np.int64], complex]] = []
        for boundary_region in self.geometry.boundaries:
            if boundary_region.kind != "impedance":
                continue
            if boundary_region.impedance is None:  # defensive geometry invariant
                raise ConfigurationError(
                    f"Impedance boundary {boundary_region.name!r} has no Zs value."
                )
            facets = mesh_data.boundary_facets.get(boundary_region.name)
            if facets is None or facets.size == 0:
                raise ConfigurationError(
                    f"Impedance boundary {boundary_region.name!r} has no exposed mesh facets."
                )
            impedance_boundaries.append(
                (
                    np.asarray(facets, dtype=np.int64),
                    validate_surface_impedance(boundary_region.impedance),
                )
            )
        evaluator = CellMaterial(self._material_geometry(strength_step), mesh_data.element_tags)
        return assemble_mode_system_2d(
            mesh_data.mesh,
            frequency=self.frequency,
            k0=self.k0,
            material_at=evaluator,
            boundary=self.geometry.outer_boundary,
            quadrature_order=quadrature,
            element_order=order,
            pec_facets=pec_facets,
            impedance_boundaries=impedance_boundaries,
        )

    def _solve_cross_section(self, mesh_data, material_at, num_modes, target, impedance_boundaries, quadrature_order):
        """Solve on an existing conforming port mesh without remeshing its trace."""
        self._mesh_data = mesh_data
        self._discretized_revision = self.geometry.revision
        self._system = assemble_mode_system_2d(
            mesh_data.mesh, frequency=self.frequency, k0=self.k0, material_at=material_at,
            pec_facets=mesh_data.boundary_facets["pec"], impedance_boundaries=impedance_boundaries,
            element_order=mesh_data.info.element_order, quadrature_order=quadrature_order,
        )
        return self._solve_once(neff_guess=target, num_modes=num_modes, backend="cpu",
                                dense_linearization_limit=120)

    def refine(self, factor: float = 2.0) -> FEMMesh2D:
        """Remesh with ``factor`` times the density and rebuild the system.

        All previous discretization options are retained.  Global,
        wavelength, interface, boundary, and explicit local size targets are
        scaled consistently; any previous modal solution is invalidated.
        """

        density_factor = _positive_real(factor, "refinement factor")
        if not np.isfinite(density_factor) or density_factor <= 1.0:
            raise ConfigurationError(
                "refinement factor must be finite and greater than one."
            )
        self._require_current_system()
        if self._discretization_settings is None:  # defensive invariant
            raise NotDiscretizedError("Call mesh() before refine().")
        settings = dict(self._discretization_settings)
        maximum = settings["max_element_size"]
        resolution = settings["resolution"]
        if maximum is not None:
            maximum = float(maximum) / density_factor
        if resolution is not None:
            resolution = tuple(
                int(np.ceil(int(value) * density_factor))
                for value in resolution  # type: ignore[union-attr]
            )
        wavelength_count = int(
            np.ceil(int(settings["wavelength_elements"]) * density_factor)
        )
        return self._discretize(
            max_element_size=maximum,
            resolution=resolution,  # type: ignore[arg-type]
            wavelength_elements=wavelength_count,
            material_aware=bool(settings["material_aware"]),
            interface_refinement=settings["interface_refinement"],  # type: ignore[arg-type]
            interface_refinement_width=settings["interface_refinement_width"],  # type: ignore[arg-type]
            boundary_refinement=settings["boundary_refinement"],  # type: ignore[arg-type]
            boundary_refinement_width=settings["boundary_refinement_width"],  # type: ignore[arg-type]
            element_order=int(settings["element_order"]),
            quadrature_order=int(settings["quadrature_order"]),
            adaptive_sizes=refined_size_targets(self.mesh_data, density_factor),
            geometry_tolerance=settings["geometry_tolerance"],
            refinement_scale=float(settings["refinement_scale"]) / density_factor,
        )

    def _require_current_system(self) -> ModeFEMSystem2D:
        if self._system is None or self._mesh_data is None:
            raise NotDiscretizedError(
                "The continuous scene has not been discretized; call mesh() before solve()."
            )
        if self._discretized_revision != self.geometry.revision:
            raise StaleDiscretizationError(
                "The geometry changed after discretization; call mesh() again."
            )
        return self._system

    # ------------------------------------------------------------------
    # Field reconstruction and eigenmode filtering
    # ------------------------------------------------------------------
    def _default_guess(self, system: ModeFEMSystem2D) -> complex:
        coordinates = system.basis.global_coordinates() / self.k0
        epsilon, mu = evaluate_material(
            (system.material_at.bulk if isinstance(system.material_at, CellMaterial) else system.material_at),
            coordinates[0], coordinates[1]
        )
        index_squared = epsilon * mu
        candidate = index_squared.reshape(3, -1)
        selected = candidate.ravel()[int(np.argmax(np.abs(candidate)))]
        return _forward_root(complex(selected))

    def _physical_integration_mask(self, coordinates: FloatArray) -> NDArray[np.bool_]:
        mask = np.ones(coordinates.shape[1:], dtype=bool)
        x, y = coordinates
        xmin, xmax = self.x_span
        ymin, ymax = self.y_span
        for pml in self.geometry.pmls:
            if pml.direction in ("x-", "x", "all"):
                mask &= x >= xmin + pml.thickness
            if pml.direction in ("x+", "x", "all"):
                mask &= x <= xmax - pml.thickness
            if pml.direction in ("y-", "y", "all"):
                mask &= y >= ymin + pml.thickness
            if pml.direction in ("y+", "y", "all"):
                mask &= y <= ymax - pml.thickness
        return mask

    def _field_data(
        self,
        system: ModeFEMSystem2D,
        full_vector: ComplexArray,
        neff: complex,
    ) -> dict[str, Any]:
        transverse, longitudinal = system.basis.interpolate(full_vector)
        et = np.asarray(transverse, dtype=np.complex128)
        ez = np.asarray(longitudinal, dtype=np.complex128)
        grad_ez = np.asarray(longitudinal.grad, dtype=np.complex128)
        curl_et = np.asarray(transverse.curl, dtype=np.complex128)

        coordinates = np.asarray(
            system.basis.global_coordinates() / self.k0, dtype=np.float64
        )
        epsilon, mu = evaluate_material(
            system.material_at, coordinates[0], coordinates[1]
        )
        inv_mu = 1.0 / mu
        if isinstance(system.material_at, CellMaterial):
            epsilon, mu = system.material_at.bulk(*coordinates)
        ex, ey = et[0], et[1]
        curl_x = grad_ez[1] + 1j * neff * ey
        curl_y = -1j * neff * ex - grad_ez[0]
        curl_z = curl_et
        hx = 1j / ETA_0 * inv_mu[0] * curl_x
        hy = 1j / ETA_0 * inv_mu[1] * curl_y
        hz = 1j / ETA_0 * inv_mu[2] * curl_z

        physical_weights = np.asarray(system.basis.dx / self.k0**2, dtype=float)
        physical_weights *= self._physical_integration_mask(coordinates)
        poynting = 0.5 * np.sum(
            physical_weights * (ex * np.conj(hy) - ey * np.conj(hx))
        )
        e_energy = np.sum(
            physical_weights
            * (
                np.abs(epsilon[0]) * np.abs(ex) ** 2
                + np.abs(epsilon[1]) * np.abs(ey) ** 2
                + np.abs(epsilon[2]) * np.abs(ez) ** 2
            )
        )
        h_energy = np.sum(
            physical_weights
            * ETA_0**2
            * (
                np.abs(mu[0]) * np.abs(hx) ** 2
                + np.abs(mu[1]) * np.abs(hy) ** 2
                + np.abs(mu[2]) * np.abs(hz) ** 2
            )
        )
        energy_like = float(max((e_energy + h_energy).real, 0.0))
        fields = np.stack((ex, ey, ez, hx, hy, hz), axis=-1)
        return {
            "coordinates": coordinates,
            "fields": np.asarray(fields, dtype=np.complex128),
            "epsilon": epsilon,
            "mu": mu,
            "power": complex(poynting),
            "energy_like": energy_like,
        }

    @staticmethod
    def _polarization(field_values: ComplexArray) -> str:
        electric = np.sum(np.abs(field_values[..., :3]) ** 2, axis=(0, 1))
        magnetic = np.sum(np.abs(field_values[..., 3:]) ** 2, axis=(0, 1))
        e_total = float(np.sum(electric))
        h_total = float(np.sum(magnetic))
        ez_fraction = 0.0 if e_total == 0.0 else float(electric[2] / e_total)
        hz_fraction = 0.0 if h_total == 0.0 else float(magnetic[2] / h_total)
        threshold = 1e-7
        if ez_fraction <= threshold:
            return "TE"
        if hz_fraction <= threshold:
            return "TM"
        return "hybrid"

    def _make_mode(
        self,
        system: ModeFEMSystem2D,
        reduced_vector: ComplexArray,
        neff: complex,
        residual: float,
        divergence_residual: float,
        *,
        propagation_ratio_tolerance: float,
        method: str,
        index: int,
        preserve_phase: bool = False,
    ) -> tuple[Mode, ComplexArray, str]:
        full = system.expand(reduced_vector)
        data = self._field_data(system, full, neff)
        complex_power = complex(data["power"])
        real_power = float(complex_power.real)
        propagating = (
            abs(complex_power) > np.finfo(float).tiny
            and abs(real_power) / abs(complex_power) >= propagation_ratio_tolerance
        )
        if propagating:
            scale = 1.0 / np.sqrt(abs(real_power))
            normalization = "unit-power"
            classification = "propagating"
            direction = "forward" if real_power > 0.0 else "backward"
        else:
            if data["energy_like"] <= np.finfo(float).tiny:
                raise SolverError("A FEM eigenvector has zero flux and zero energy-like norm.")
            scale = 1.0 / np.sqrt(float(data["energy_like"]))
            normalization = "energy-like"
            classification = "evanescent"
            tolerance = 1e-10 * max(1.0, abs(neff))
            if neff.imag < -tolerance:
                direction = "right-decaying"
            elif neff.imag > tolerance:
                direction = "left-decaying"
            else:
                direction = "indeterminate"

        full = np.asarray(full * scale, dtype=np.complex128)
        pivot = full[int(np.argmax(np.abs(full)))]
        if not preserve_phase and abs(pivot) > 0.0:
            full *= np.exp(-1j * np.angle(pivot))
        data = self._field_data(system, full, neff)
        values = np.asarray(data["fields"], dtype=np.complex128)
        sample_shape = values.shape[:-1]
        element_count = self.mesh_data.elements.shape[0]
        if len(sample_shape) != 2 or sample_shape[0] != element_count:
            raise SolverError(
                "The FEM field sampler did not preserve the mesh-element axis; "
                f"received sample shape {sample_shape!r} for {element_count} elements."
            )
        # scikit-fem orders quadrature samples as (element, quadrature point).
        # Keep that ownership after flattening so visualization can average on
        # each native triangle instead of constructing a global Delaunay mesh,
        # which would incorrectly bridge internal PEC/PMC holes.
        sample_element_indices = np.repeat(
            np.arange(element_count, dtype=np.int64), sample_shape[1]
        )
        coordinates = np.moveaxis(data["coordinates"], 0, -1).reshape(-1, 2)
        material_index = np.sqrt(
            np.max(np.abs(data["epsilon"] * data["mu"]), axis=0)
        ).reshape(-1)
        sampled = SampledFields(
            coordinates,
            values.reshape(-1, len(_COMPONENT_ORDER)),
            dimension=2,
            mesh_points=self.mesh_data.nodes,
            mesh_cells=self.mesh_data.elements,
            material=np.asarray(data["epsilon"][2]).reshape(-1),
            metadata={
                "component_order": _COMPONENT_ORDER,
                "sampling": "element-quadrature",
                "sample_element_indices": sample_element_indices,
                "element_quadrature_shape": sample_shape,
                "material_index": np.asarray(material_index, dtype=float),
                "time_convention": "exp(+1j*omega*t - 1j*beta*z)",
            },
        )
        polarization = self._polarization(values)
        mode = Mode(
            neff=complex(neff),
            beta=complex(self.k0 * neff),
            fields=sampled,
            index=index,
            polarization=polarization,
            eigenvalue=complex(neff),
            power=complex(data["power"]),
            normalization=normalization,
            residual=residual,
            divergence_residual=divergence_residual,
            metadata={
                "classification": classification,
                "direction": direction,
                "coefficient_vector": full,
                "eigensolver": method,
            },
        )
        return mode, full, direction

    @staticmethod
    def _direction_matches(direction: str, requested: Direction) -> bool:
        if requested == "all":
            return True
        if requested == "forward":
            return direction in ("forward", "right-decaying")
        return direction in ("backward", "left-decaying")

    def solve(self, *, neff_guess: complex | None=None, num_modes: int=4, direction: Direction='forward', eigensolver_tolerance: float=1e-10, residual_tolerance: float=1e-08, divergence_tolerance: float=1e-07, propagation_ratio_tolerance: float=0.001, dense_linearization_limit: int=700, backend: str="auto", max_refinements: int=2, adaptive_tolerance: float=0.05, max_elements: int | None=None, max_dofs: int | None=None, track_modes: bool=False, track_options: Mapping[str, Any] | None=None):
        """Solve modes, optionally identifying symmetry sectors and tracking fields.

        ``track_modes=True`` retains identities across solves/remeshing until
        the geometry changes, using automatic symmetry detection by default.
        Optional ``track_options`` overrides symmetry, degeneracy_tolerance,
        overlap_threshold, and symmetry_tolerance. Omitted keys use defaults.
        Basis rotations must pass the original residual and divergence checks.
        """
        from ._mode_identity import tracking_options
        tracking = tracking_options(track_modes, track_options)
        from fem.common.linalg import resolve_eigen_backend
        backend = resolve_eigen_backend(backend)
        from .adaptive import solve_2d
        options = {'neff_guess': neff_guess, 'num_modes': num_modes, 'direction': direction, 'eigensolver_tolerance': eigensolver_tolerance, 'residual_tolerance': residual_tolerance, 'divergence_tolerance': divergence_tolerance, 'propagation_ratio_tolerance': propagation_ratio_tolerance, 'dense_linearization_limit': dense_linearization_limit, 'backend': backend, 'track_modes': track_modes, **tracking}
        return self._finish_result(solve_2d(self, (), options, max_refinements, adaptive_tolerance, max_elements, max_dofs))


    def _solve_once(
        self,
        neff_guess: complex | None = None,
        num_modes: int | None = None,
        *,
        direction: Direction = "forward",
        eigensolver_tolerance: float = 1e-10,
        residual_tolerance: float = 1e-8,
        divergence_tolerance: float = 1e-7,
        propagation_ratio_tolerance: float = 1e-3,
        dense_linearization_limit: int = 700,
        backend: str = "auto",
        symmetry: str | None = None,
        degeneracy_tolerance: float = 1e-5,
        track_modes: bool = False,
        overlap_threshold: float = .5,
        symmetry_tolerance: float = .25,
    ) -> ModeSet:
        """Solve the assembled QEP and return validated full-vector modes."""

        system = self._require_current_system()
        from ._mode_identity import detect_symmetry, identify_modes
        _positive_real(degeneracy_tolerance, 'degeneracy_tolerance')
        if not isinstance(track_modes, (bool, np.bool_)):
            raise ConfigurationError('track_modes must be boolean.')
        group = detect_symmetry(self, symmetry)
        identify = symmetry is not None or track_modes
        reference_key = (self.geometry.revision, self.frequency, symmetry, direction)
        previous = self._mode_reference
        if not track_modes or previous is None or previous[0] != reference_key:
            previous = None
        else:
            previous = previous[1]
        requested = _positive_integer(
            num_modes, "num_modes"
        )
        if direction not in ("forward", "backward", "all"):
            raise ConfigurationError("direction must be 'forward', 'backward', or 'all'.")
        tolerances = (
            (eigensolver_tolerance, "eigensolver_tolerance"),
            (residual_tolerance, "residual_tolerance"),
            (divergence_tolerance, "divergence_tolerance"),
            (propagation_ratio_tolerance, "propagation_ratio_tolerance"),
        )
        for value, name in tolerances:
            _positive_real(value, name)
        dense_limit = _positive_integer(
            dense_linearization_limit, "dense_linearization_limit", minimum=4
        )
        raw_guess = neff_guess
        target = self._default_guess(system) if raw_guess is None else _finite_complex(
            raw_guess, "neff_guess"
        )
        report_system(self, system.basis.mesh, system.quadrature_order, system.full_size, system.ndofs, backend,
                      frequency=self.frequency, direction=direction, requested_modes=requested)
        candidate_count = max(4 * requested, requested + 12)
        values, vectors, method = solve_qep_candidates(
            system,
            target=target,
            candidate_count=candidate_count,
            tolerance=float(eigensolver_tolerance),
            dense_linearization_limit=dense_limit,
            backend=backend,
        )

        accepted: list[Mode] = []
        coefficients: list[ComplexArray] = []
        accepted_reduced: list[ComplexArray] = []
        rejected_residual = 0
        rejected_divergence = 0
        rejected_direction = 0
        for neff, raw_vector in zip(values, vectors.T, strict=True):
            if identify and len(accepted) >= requested:
                radius = abs(accepted[requested-1].neff-target)
                if abs(neff-target) > radius + degeneracy_tolerance*max(1., abs(neff)):
                    break
            vector_norm = float(np.linalg.norm(raw_vector))
            if not np.isfinite(neff) or vector_norm <= np.finfo(float).tiny:
                continue
            vector = np.asarray(raw_vector / vector_norm, dtype=np.complex128)
            residual = system.relative_residual(vector, complex(neff))
            if not np.isfinite(residual) or residual > residual_tolerance:
                rejected_residual += 1
                continue
            full = system.expand(vector)
            divergence = system.divergence_residual(full, complex(neff))
            if not np.isfinite(divergence) or divergence > divergence_tolerance:
                rejected_divergence += 1
                continue
            duplicate = False
            for previous_neff, previous_vector in zip(
                (item.neff for item in accepted), accepted_reduced, strict=True
            ):
                if abs(previous_neff - neff) > 1e-8 * max(1.0, abs(neff)):
                    continue
                overlap = abs(np.vdot(previous_vector, vector)) / (
                    np.linalg.norm(previous_vector) * np.linalg.norm(vector)
                )
                if overlap > 1.0 - 1e-8:
                    duplicate = True
                    break
            if duplicate:
                continue
            try:
                mode, coefficient, mode_direction = self._make_mode(
                    system,
                    vector,
                    complex(neff),
                    residual,
                    divergence,
                    propagation_ratio_tolerance=float(propagation_ratio_tolerance),
                    method=method,
                    index=len(accepted),
                )
            except SolverError:
                continue
            if not self._direction_matches(mode_direction, direction):
                rejected_direction += 1
                continue
            accepted.append(mode)
            coefficients.append(coefficient)
            accepted_reduced.append(vector)
            if len(accepted) == requested and not identify:
                break

        if len(accepted) < requested:
            raise SolverError(
                f"Requested {requested} {direction} FEM mode(s) near neff={target!r}, "
                f"but only {len(accepted)} passed validation. Rejected: "
                f"eigen-residual={rejected_residual}, Gauss-law={rejected_divergence}, "
                f"direction={rejected_direction}. Try a closer neff_guess, a finer mesh, "
                "or direction='all'."
            )

        identity_metadata = {}
        next_reference = None
        if identify:
            stable_values, stable_vectors, identities, next_reference = identify_modes(
                self, system, [mode.neff for mode in accepted], np.column_stack(accepted_reduced),
                symmetry=group, tolerance=float(degeneracy_tolerance),
                residual_tolerance=float(residual_tolerance), divergence_tolerance=float(divergence_tolerance),
                track=bool(track_modes), reference=previous,
                directions=[mode.metadata['direction'] for mode in accepted],
                overlap_threshold=overlap_threshold, symmetry_tolerance=symmetry_tolerance)
            accepted, coefficients, accepted_reduced = [], [], []
            for index, (value, vector, identity) in enumerate(zip(
                    stable_values[:requested], stable_vectors.T[:requested], identities[:requested], strict=True)):
                mode, coefficient, mode_direction = self._make_mode(
                    system, vector, value, system.relative_residual(vector, value),
                    system.divergence_residual(system.expand(vector), value),
                    propagation_ratio_tolerance=float(propagation_ratio_tolerance),
                    method=method, index=index, preserve_phase=True)
                if not self._direction_matches(mode_direction, direction):
                    raise SolverError('A modal subspace rotation changed the requested propagation direction.')
                data = self._field_data(system, coefficient, value)
                fields = data['fields']
                weights = system.basis.dx*self._physical_integration_mask(data['coordinates'])
                electric = np.sum(weights[..., None]*abs(fields[..., :3])**2, axis=(0, 1))
                magnetic = np.sum(weights[..., None]*abs(fields[..., 3:])**2, axis=(0, 1))
                identity.update(longitudinal_electric_fraction=float(electric[2]/max(electric.sum(), 1e-300)),
                                longitudinal_magnetic_fraction=float(magnetic[2]/max(magnetic.sum(), 1e-300)))
                accepted.append(replace(mode, metadata={**mode.metadata, **identity}))
                coefficients.append(coefficient)
                accepted_reduced.append(vector)
            selected_clusters = [item['degenerate_cluster'] for item in identities[:requested]]
            identity_metadata = dict(symmetry_group=group.name,
                symmetry_detection='sampled-continuous-scene' if symmetry is not None else 'disabled',
                degeneracy_tolerance=float(degeneracy_tolerance), track_modes=bool(track_modes),
                track_options=dict(symmetry=symmetry, degeneracy_tolerance=float(degeneracy_tolerance),
                                   overlap_threshold=overlap_threshold, symmetry_tolerance=symmetry_tolerance),
                identity_candidates=len(identities),
                truncated_degenerate_cluster=any(item['degenerate_cluster'] in selected_clusters
                                                 for item in identities[requested:]))
            # Keep only returned identities: unrequested look-ahead candidates
            # must not claim mode IDs or reorder a later refinement.
            next_reference = {**next_reference, 'samples': next_reference['samples'][:, :requested],
                'labels': next_reference['labels'][:requested],
                'polarizations': next_reference['polarizations'][:requested],
                'clusters': next_reference['clusters'][:requested],
                'mode_ids': next_reference['mode_ids'][:requested]}

        mesh_info = asdict(self.mesh_data.info)
        result = ModeSet(
            tuple(accepted),
            frequency=self.frequency,
            k0=self.k0,
            dimension=2,
            backend=backend,
            metadata={
                **identity_metadata,
                "method": method,
                "candidate_count": int(values.size),
                "neff_guess": target,
                "requested_direction": direction,
                "geometry_revision": self.geometry.revision,
                "mesh": mesh_info,
                "residual_tolerance": float(residual_tolerance),
                "divergence_tolerance": float(divergence_tolerance),
                "time_convention": "exp(+1j*omega*t - 1j*beta*z)",
            },
        )
        self._result = result
        if identify and track_modes:
            self._mode_reference = (reference_key, next_reference)
        elif not track_modes:
            self._mode_reference = None
        self.modes = result
        self.neff = result.neff
        self.beta = result.beta
        self.alpha = np.asarray([mode.alpha for mode in result], dtype=float)
        self.eigenvalues = -self.neff**2
        self.coefficients = np.column_stack(coefficients)
        self.eigenvectors = np.column_stack(accepted_reduced)
        for component in _COMPONENT_ORDER:
            setattr(
                self,
                component,
                np.column_stack([mode.component(component) for mode in result]),
            )
        return result

    def mesh(self, preset: str | None=None, *, geometry_tolerance: float | None=None, max_element_size: float | None=None, resolution: tuple[int, int] | None=None, wavelength_elements: int | None=None, material_aware: bool=True, interface_refinement: float | None=0.7, interface_refinement_width: float | None=None, boundary_refinement: float | None=0.5, boundary_refinement_width: float | None=None, element_order: int=2, quadrature_order: int=DEFAULT_QUADRATURE_ORDER):
        """Build the initial mesh; solve() may subsequently refine it."""
        settings = {'geometry_tolerance': geometry_tolerance, 'max_element_size': max_element_size, 'resolution': resolution, 'wavelength_elements': wavelength_elements, 'material_aware': material_aware, 'interface_refinement': interface_refinement, 'interface_refinement_width': interface_refinement_width, 'boundary_refinement': boundary_refinement, 'boundary_refinement_width': boundary_refinement_width, 'element_order': element_order, 'quadrature_order': quadrature_order}
        return self._initial_mesh(preset, settings)

    _physical_axes = ('x', 'y')


__all__ = ["ModeSolver2D"]
