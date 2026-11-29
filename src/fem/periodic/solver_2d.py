"""Public fixed-frequency 2D periodic finite-element mode solver."""

from __future__ import annotations

from fem.common.progress import report_system
from fem.common.validation import positive_real as _positive_real
from fem.common.validation import positive_integer as _positive_integer
from fem.common.validation import finite_complex as _finite_complex
from fem.common import materials
from .scene import PeriodicScene2D
from ._pml_decay import MAX_RMS_RATIO, face_bands, rms_ratio

from fem.common.modal_sweep import ModalSolverMixin

from collections.abc import Sequence
from typing import Any, Literal, TypeAlias

from fem.common.discretization import DEFAULT_QUADRATURE_ORDER, field_orders
from skfem import Basis
import numpy as np
from fem.common._mesh_sizing import preset_edge, refined_size_targets
from fem.adaptivity._budget import check_candidate
from fem.common._cell_material import CellMaterial
from numpy.typing import NDArray

from .assembly_2d import (
    PeriodicFEMSystem2D,
    assemble_periodic_system_2d,
    evaluate_material,
    solve_qep_candidates,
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
from .meshing_2d import FEMPeriodicMesh2D, _material_scale, discretize_periodic_2d
from .results import PeriodicMode, PeriodicModeSet, PeriodicSampledFields

ComplexArray: TypeAlias = NDArray[np.complex128]
FloatArray: TypeAlias = NDArray[np.float64]
Direction = Literal["forward", "backward", "all"]


class PeriodicModeSolver2D(PeriodicScene2D, ModalSolverMixin):
    """Solve complex Floquet propagation constants in one ``x-z`` unit cell."""

    _pml_axes = "x"

    def __init__(self, *, frequency: float, x_range: float | Sequence[float], z_range: float | Sequence[float], polarization: str='both', background_material: materials.Material=materials.vacuum, boundary: materials.IdealBoundary=materials.PEC) -> None:
        self._init_scene(background_material=background_material)
        background_epsilon, background_mu = materials.bulk_values(background_material)
        if not isinstance(boundary, materials.IdealBoundary):
            raise ConfigurationError('boundary must be materials.PEC or materials.PMC.')
        boundary = boundary.kind
        self.frequency = _positive_real(frequency, "frequency")
        self.omega = 2.0 * np.pi * self.frequency
        self.k0 = self.omega / C_0
        selected_polarization = str(polarization).strip().upper()
        if selected_polarization not in ("TE", "TM", "BOTH"):
            raise ConfigurationError("polarization must be 'TE', 'TM', or 'both'.")
        self.polarization = selected_polarization.lower()

        self.geometry = GeometryModel2D(
            x_range,
            z_range,
            DiagonalMaterial(background_epsilon, background_mu),
        )
        self.geometry.set_outer_boundary(boundary)
        self.x_span = self.geometry.x_span
        self.z_span = self.geometry.z_span
        self.x_range = self.x_span
        self.z_range = self.z_span
        self.period = self.z_span[1] - self.z_span[0]
        self.geometry.add_change_listener(self._geometry_changed)
        self._mesh_data: FEMPeriodicMesh2D | None = None
        self._systems: dict[str, PeriodicFEMSystem2D] = {}
        self._discretized_revision: int | None = None
        self._discretization_settings: dict[str, Any] | None = None
        self._result: PeriodicModeSet | None = None
        self._invalidate_solution()

    def _invalidate_solution(self) -> None:
        self._result = None
        self.modes: PeriodicModeSet | None = None
        self.neff: ComplexArray | None = None
        self.beta: ComplexArray | None = None
        self.gamma: ComplexArray | None = None
        self.gammas: ComplexArray | None = None
        self.eigenvalues: ComplexArray | None = None
        self.eigenvectors: ComplexArray | None = None
        self.coefficients: ComplexArray | None = None
        for component in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
            setattr(self, component, None)

    def _invalidate_discretization(self) -> None:
        self._mesh_data = None
        self._systems = {}
        self._discretized_revision = None
        self._invalidate_solution()

    def _geometry_changed(self) -> None:
        self._invalidate_discretization()

    # ------------------------------------------------------------------
    # Continuous geometry
    # ------------------------------------------------------------------
    def _add_rectangle_impl(self, *, epsilon: MaterialInput, mu: MaterialInput, x_range: Sequence[float], z_range: Sequence[float], name: str | None=None) -> Region:
        return self.geometry.add_region(
            Rectangle(tuple(x_range), tuple(z_range)),
            DiagonalMaterial(epsilon, mu),
            name=name,
        )

    def _add_circle_impl(self, *, epsilon: MaterialInput, mu: MaterialInput, center: Sequence[float], radius: float, inner_radius: float | None=None, name: str | None=None) -> Region:
        return self.geometry.add_region(
            Circle(tuple(center), radius, inner_radius),  # type: ignore[arg-type]
            DiagonalMaterial(epsilon, mu),
            name=name,
        )

    def _add_polygon_impl(self, *, epsilon: MaterialInput, mu: MaterialInput, points: Sequence[Sequence[float]], name: str | None=None) -> Region:
        vertices = tuple((float(point[0]), float(point[1])) for point in points)
        return self.geometry.add_region(Polygon(vertices), DiagonalMaterial(epsilon, mu), name=name)

    def _add_triangle_impl(self, *, epsilon: MaterialInput, mu: MaterialInput, p1: Sequence[float], p2: Sequence[float], p3: Sequence[float], name: str | None=None) -> Region:
        return self._add_polygon_impl(epsilon, mu, (p1, p2, p3), name=name)

    def add_mesh_refinement(self, *, shape: Shape2D, max_element_size: float, name: str | None=None) -> MeshRefinement:
        return self.geometry.add_mesh_refinement(
            shape, _positive_real(max_element_size, "max_element_size"), name=name
        )

    def _add_wall(
        self,
        kind: str,
        x_range: Sequence[float],
        z_range: Sequence[float],
        *,
        name: str | None,
        components: Sequence[str] | str | None,
    ) -> BoundaryRegion:
        if components is not None:
            raise BackendCapabilityError(
                "Component-selective conductor masks are not defined for the scalar FEM traces."
            )
        return self.geometry.add_boundary(
            Rectangle(tuple(x_range), tuple(z_range)), kind, name=name
        )

    def _add_pec_impl(self, *, x_range: Sequence[float] | None=None, z_range: Sequence[float] | None=None, components: Sequence[str] | str | None=None, name: str | None=None) -> BoundaryRegion | None:
        if x_range is None and z_range is None:
            if components is not None or name is not None:
                raise ConfigurationError("components/name apply only to internal PEC objects.")
            self._set_outer_boundary_impl(kind="pec")
            return None
        if x_range is None or z_range is None:
            raise ConfigurationError("Provide both x_range and z_range for an internal PEC.")
        return self._add_wall("pec", x_range, z_range, name=name, components=components)

    def _add_pmc_impl(self, *, x_range: Sequence[float] | None=None, z_range: Sequence[float] | None=None, components: Sequence[str] | str | None=None, name: str | None=None) -> BoundaryRegion | None:
        if x_range is None and z_range is None:
            if components is not None or name is not None:
                raise ConfigurationError("components/name apply only to internal PMC objects.")
            self._set_outer_boundary_impl(kind="pmc")
            return None
        if x_range is None or z_range is None:
            raise ConfigurationError("Provide both x_range and z_range for an internal PMC.")
        return self._add_wall("pmc", x_range, z_range, name=name, components=components)



    def _set_outer_boundary_impl(self, *, kind: str) -> None:
        self.geometry.set_outer_boundary(kind)

    def _remove_impl(self, handle: Region | BoundaryRegion | MeshRefinement | PMLSpec) -> None:
        self.geometry.remove(handle)

    # ------------------------------------------------------------------
    # Discretization
    # ------------------------------------------------------------------
    @property
    def discretized(self) -> bool:
        return self._mesh_data is not None and bool(self._systems)

    @property
    def mesh_data(self):
        return self._mesh_data


    @property
    def native_mesh(self) -> Any:
        return self.mesh_data.mesh

    @property
    def systems(self) -> dict[str, PeriodicFEMSystem2D]:
        self._require_current_systems()
        return dict(self._systems)

    @property
    def system(self) -> PeriodicFEMSystem2D:
        systems = self._require_current_systems()
        if len(systems) != 1:
            raise ConfigurationError("Both polarizations are assembled; use systems['TE'] or systems['TM'].")
        return next(iter(systems.values()))

    @property
    def result(self):
        return self._result


    def _background_index(self) -> float:
        return _material_scale(self.geometry.background)

    def _mesh_impl(
        self,
        *,
        geometry_tolerance: float | None = None,
        adaptive_sizes=None,
        max_element_size: float | None = None,
        resolution: tuple[int, int] | None = None,
        pml_layers: int = 3,
        preset: str | None = None,
        wavelength_elements: int = 4,
        element_order: int = 2,
        quadrature_order: int = DEFAULT_QUADRATURE_ORDER,
    ) -> FEMPeriodicMesh2D:
        wavelength_count = _positive_integer(wavelength_elements, "wavelength_elements", 4)
        order, quadrature = field_orders(element_order, quadrature_order, (1, 2))
        if max_element_size is not None and resolution is not None:
            raise ConfigurationError("Supply only one of max_element_size or resolution.")
        if resolution is not None:
            if len(resolution) != 2:
                raise ConfigurationError("resolution must be an (Nx, Nz) pair.")
            nx = _positive_integer(resolution[0], "resolution[0]", 2)
            nz = _positive_integer(resolution[1], "resolution[1]", 2)
            maximum = min((self.x_span[1] - self.x_span[0]) / (nx - 1), self.period / (nz - 1))
        elif max_element_size is not None:
            maximum = _positive_real(max_element_size, "max_element_size")
        else:
            wavelength = C_0 / self.frequency / max(self._background_index(), 1.0)
            span = max(self.x_span[1] - self.x_span[0], self.period)
            maximum = (min(wavelength / wavelength_count, span / 4) if preset is None
                       else preset_edge(preset, wavelength, 2, order, span / 4))

        mesh_data = discretize_periodic_2d(
            self.geometry,
            adaptive_sizes=adaptive_sizes,
            geometry_tolerance=geometry_tolerance,
            max_element_size=maximum,
            element_order=order,
            pml_layers=pml_layers,
        )
        check_candidate(self, mesh_data.mesh, order)
        systems = self._assemble_mesh(mesh_data, quadrature)
        # Commit only after meshing and every polarization assembly succeed.
        # A failed refinement should leave the previous solved model usable.
        self._invalidate_solution()
        self._mesh_data = mesh_data
        self._systems = systems
        self._pml_strength_step = 0
        self._discretized_revision = self.geometry.revision
        self._discretization_settings = {
            "max_element_size": maximum,
            "geometry_tolerance": geometry_tolerance,
            "pml_layers": pml_layers,
            "element_order": order,
            "quadrature_order": quadrature,
        }
        return mesh_data

    def _reassemble_frequency(self):
        self._systems = self._assemble_mesh(self.mesh_data, self._discretization_settings["quadrature_order"],
                                            self._pml_strength_step)

    def _assemble_mesh(self, mesh_data, quadrature, strength_step=0):
        polarizations = ("TE", "TM") if self.polarization == "both" else (self.polarization.upper(),)
        return {
            selected: assemble_periodic_system_2d(
                mesh_data,
                polarization=selected,  # type: ignore[arg-type]
                frequency=self.frequency,
                k0=self.k0,
                material_at=CellMaterial(self._material_geometry(strength_step), mesh_data.element_tags),
                quadrature_order=quadrature,
            )
            for selected in polarizations
        }

    def refine(self, factor: float = 2.0) -> FEMPeriodicMesh2D:
        if self._discretization_settings is None:
            raise NotDiscretizedError("Call mesh() before refine().")
        refinement = _positive_real(factor, "factor")
        if refinement <= 1.0:
            raise ConfigurationError("factor must be greater than one.")
        self._require_current_systems()
        pairs = np.column_stack((self.mesh_data.slave_nodes, self.mesh_data.master_nodes))
        return self._mesh_impl(
            adaptive_sizes=refined_size_targets(self.mesh_data, refinement, pairs),
            max_element_size=float(self._discretization_settings["max_element_size"]) / refinement,
            geometry_tolerance=self._discretization_settings["geometry_tolerance"],
            pml_layers=self._discretization_settings["pml_layers"],
            element_order=int(self._discretization_settings["element_order"]),
            quadrature_order=int(self._discretization_settings["quadrature_order"]),
        )

    def _require_current_systems(self) -> dict[str, PeriodicFEMSystem2D]:
        if self._mesh_data is None or not self._systems:
            raise NotDiscretizedError("Call mesh() before solve().")
        if self._discretized_revision != self.geometry.revision:
            raise StaleDiscretizationError("Geometry changed; call mesh() again.")
        return self._systems

    # ------------------------------------------------------------------
    # Fields, normalization, and filtering
    # ------------------------------------------------------------------
    def _default_guess(self) -> complex:
        values: list[complex] = []
        for material in (self.geometry.background, *(region.material for region in self.geometry.regions)):
            epsilon = np.asarray(material.eps_r)
            mu = np.asarray(material.mu_r)
            values.extend(np.sqrt(epsilon * mu))
        selected = values[int(np.argmax(np.abs(values)))]
        if selected.real < 0.0 or (abs(selected.real) <= 1e-14 and selected.imag > 0.0):
            selected = -selected
        return complex(selected)

    def _field_data(
        self,
        system: PeriodicFEMSystem2D,
        full: ComplexArray,
        neff: complex,
    ) -> dict[str, Any]:
        field = system.basis.interpolate(full)
        primary = np.asarray(field, dtype=np.complex128)
        gradient = np.asarray(field.grad, dtype=np.complex128)
        coordinates = np.asarray(system.basis.global_coordinates() / self.k0, dtype=np.float64)
        transformed_epsilon, transformed_mu = evaluate_material(
            system.material_at, coordinates[0], coordinates[1]
        )
        physical_epsilon, physical_mu = evaluate_material(
            system.material_at.bulk, coordinates[0], coordinates[1]
        )
        zeros = np.zeros_like(primary)
        if system.polarization == "TE":
            ex, ey, ez = zeros, primary, zeros
            hx = -1j / ETA_0 / transformed_mu[0] * (gradient[1] - 1j * neff * primary)
            hy = zeros
            hz = 1j / ETA_0 / transformed_mu[2] * gradient[0]
        else:
            hx, hy, hz = zeros, primary, zeros
            ex = 1j * ETA_0 / transformed_epsilon[0] * (gradient[1] - 1j * neff * primary)
            ey = zeros
            ez = -1j * ETA_0 / transformed_epsilon[2] * gradient[0]
        fields = np.stack((ex, ey, ez, hx, hy, hz), axis=-1)
        weights = np.asarray(system.basis.dx / self.k0**2, dtype=float)
        pml_mask = self.geometry.pml_mask(coordinates[0])
        physical_weights = weights * ~pml_mask
        poynting = 0.5 * np.sum(physical_weights * (ex * np.conj(hy) - ey * np.conj(hx))) / self.period
        density = (
            np.abs(physical_epsilon[0]) * np.abs(ex) ** 2
            + np.abs(physical_epsilon[1]) * np.abs(ey) ** 2
            + np.abs(physical_epsilon[2]) * np.abs(ez) ** 2
            + ETA_0**2
            * (
                np.abs(physical_mu[0]) * np.abs(hx) ** 2
                + np.abs(physical_mu[1]) * np.abs(hy) ** 2
                + np.abs(physical_mu[2]) * np.abs(hz) ** 2
            )
        )
        total_energy = float(np.sum(weights * density).real)
        physical_energy = float(np.sum(physical_weights * density).real)
        pml_fraction = 0.0 if total_energy <= 0.0 else max(0.0, min(1.0, 1.0 - physical_energy / total_energy))
        return {
            "coordinates": coordinates,
            "fields": fields,
            "epsilon": physical_epsilon,
            "power": complex(poynting),
            "energy": max(physical_energy, 0.0),
            "pml_fraction": pml_fraction,
        }

    def _barycentric_fields(
        self,
        system: PeriodicFEMSystem2D,
        full: ComplexArray,
        neff: complex,
    ) -> tuple[FloatArray, ComplexArray, ComplexArray, ComplexArray, FloatArray]:
        """Reconstruct one complex E/H sample at every triangle barycentre."""

        cells = np.asarray(system.mesh_data.mesh.t.T, dtype=np.int64)
        center = Basis(system.basis.mesh, system.basis.elem, dofs=system.basis.dofs,
                       quadrature=(np.full((2, 1), 1/3), np.array([.5])))
        sample = center.interpolate(full)
        primary = np.asarray(sample)[:, 0]
        gradient = sample.grad[:, :, 0].T
        coordinates = np.asarray(system.mesh_data.nodes[cells].mean(axis=1), dtype=np.float64)
        transformed_epsilon, transformed_mu = evaluate_material(
            system.material_at,
            coordinates[:, 0],
            coordinates[:, 1],
        )
        physical_epsilon, physical_mu = evaluate_material(
            system.material_at.bulk,
            coordinates[:, 0],
            coordinates[:, 1],
        )
        zeros = np.zeros_like(primary)
        if system.polarization == "TE":
            ex, ey, ez = zeros, primary, zeros
            hx = -1j / ETA_0 / transformed_mu[0] * (
                gradient[:, 1] - 1j * neff * primary
            )
            hy = zeros
            hz = 1j / ETA_0 / transformed_mu[2] * gradient[:, 0]
        else:
            hx, hy, hz = zeros, primary, zeros
            ex = 1j * ETA_0 / transformed_epsilon[0] * (
                gradient[:, 1] - 1j * neff * primary
            )
            ey = zeros
            ez = -1j * ETA_0 / transformed_epsilon[2] * gradient[:, 0]
        fields = np.column_stack((ex, ey, ez, hx, hy, hz))
        pml_fraction = self.geometry.pml_mask(coordinates[:, 0]).astype(np.float64)
        return (
            coordinates,
            np.asarray(fields, dtype=np.complex128),
            np.moveaxis(physical_epsilon, 0, -1),
            np.moveaxis(physical_mu, 0, -1),
            pml_fraction,
        )

    def _make_mode(
        self,
        system: PeriodicFEMSystem2D,
        reduced: ComplexArray,
        neff: complex,
        residual: float,
        method: str,
        index: int,
        propagation_ratio_tolerance: float,
        pml_bands=(),
    ) -> tuple[PeriodicMode, ComplexArray]:
        full = system.expand(reduced)
        data = self._field_data(system, full, neff)
        power = complex(data["power"])
        propagating = abs(power) > np.finfo(float).tiny and abs(power.real) / abs(power) >= propagation_ratio_tolerance
        if propagating:
            scale = 1.0 / np.sqrt(abs(power.real))
            normalization = "unit-longitudinal-power"
            direction = "forward" if power.real > 0.0 else "backward"
        else:
            if data["energy"] <= np.finfo(float).tiny:
                raise SolverError("An eigenvector has zero physical power and energy.")
            scale = 1.0 / np.sqrt(float(data["energy"]))
            normalization = "energy-like"
            tolerance = 1e-10 * max(1.0, abs(neff))
            direction = "right-decaying" if neff.imag < -tolerance else (
                "left-decaying" if neff.imag > tolerance else "indeterminate"
            )
        full = np.asarray(full * scale, dtype=np.complex128)
        pivot = full[int(np.argmax(np.abs(full)))]
        if abs(pivot) > 0.0:
            full *= np.exp(-1j * np.angle(pivot))
        data = self._field_data(system, full, neff)
        (
            coordinates,
            values,
            cell_epsilon,
            cell_mu,
            cell_pml_fraction,
        ) = self._barycentric_fields(system, full, neff)
        if values.shape != (self.mesh_data.info.elements, 6):
            raise SolverError("The field sampler did not preserve triangle ownership.")
        sample_owners = np.arange(self.mesh_data.info.elements, dtype=np.int64)
        sampled = PeriodicSampledFields(
            coordinates,
            values,
            dimension=2,
            mesh_points=self.mesh_data.nodes,
            mesh_cells=self.mesh_data.elements,
            sample_element_indices=sample_owners,
            material=cell_epsilon,
            metadata={
                "component_order": ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"),
                "sampling": "element-barycentre",
                "coordinate_order": ("x", "z"),
                "time_convention": "exp(+1j*omega*t - 1j*k0*neff*z)",
                "cell_epsilon_r": cell_epsilon,
                "cell_mu_r": cell_mu,
                "cell_pml_fraction": cell_pml_fraction,
                "element_order": self.mesh_data.info.element_order,
                "mesh_element_tags": self.mesh_data.element_tags,
                "periodic_node_pairs": np.column_stack(
                    (self.mesh_data.slave_nodes, self.mesh_data.master_nodes)
                ),
            },
        )
        mode = PeriodicMode(
            neff=neff,
            k0=self.k0,
            period=self.period,
            fields=sampled,
            coefficients=full,
            index=index,
            polarization=system.polarization,
            power=complex(data["power"]),
            direction=direction,
            normalization=normalization,
            residual=residual,
            pml_fraction=float(data["pml_fraction"]),
            metadata={"eigensolver": method, **({"pml_rms_ratio": float(rms_ratio(
                pml_bands, primary=data["fields"][..., 1 if system.polarization == "TE" else 4]))}
                if pml_bands else {})},
        )
        return mode, full

    @staticmethod
    def _direction_matches(direction: str, requested: Direction) -> bool:
        if requested == "all":
            return True
        if requested == "forward":
            return direction in ("forward", "right-decaying", "indeterminate")
        return direction in ("backward", "left-decaying")

    def solve(self, *, neff_guess: complex | None=None, num_modes: int=4, direction: Direction='forward', eigensolver: str="auto", backend: str="auto", eigensolver_tolerance: float=1e-10, residual_tolerance: float=1e-08, propagation_ratio_tolerance: float=0.001, max_pml_fraction: float | None=0.5, dense_linearization_limit: int=700, max_refinements: int=2, adaptive_tolerance: float=0.05, max_elements: int | None=None, max_dofs: int | None=None):
        """Solve and return modes with separate algebraic and adaptive controls."""
        from fem.common.linalg import resolve_eigen_backend
        backend = resolve_eigen_backend(backend)
        from .adaptive import solve_periodic
        options = {'neff_guess': neff_guess, 'num_modes': num_modes, 'direction': direction, 'eigensolver': eigensolver, 'backend': backend, 'eigensolver_tolerance': eigensolver_tolerance, 'residual_tolerance': residual_tolerance, 'propagation_ratio_tolerance': propagation_ratio_tolerance, 'max_pml_fraction': max_pml_fraction, 'dense_linearization_limit': dense_linearization_limit}
        return self._finish_result(solve_periodic(self, 2, (), options, max_refinements, adaptive_tolerance, max_elements, max_dofs))


    def _solve_once(
        self,
        neff_guess: complex | None = None,
        num_modes: int | None = None,
        *,
        direction: Direction = "forward",
        eigensolver: str | None = None,
        backend: str | None = None,
        eigensolver_tolerance: float = 1e-10,
        residual_tolerance: float = 1e-8,
        propagation_ratio_tolerance: float = 1e-3,
        max_pml_fraction: float | None = 0.5,
        dense_linearization_limit: int = 700,
    ) -> PeriodicModeSet:
        """Solve for validated modes nearest ``neff_guess``.

        ``max_pml_fraction`` rejects modes whose energy-like density is too
        concentrated in the transverse PML.  Pass ``None`` to disable this
        filter explicitly.
        """

        systems = self._require_current_systems()
        requested = _positive_integer(num_modes, "num_modes")
        if direction not in ("forward", "backward", "all"):
            raise ConfigurationError("direction must be 'forward', 'backward', or 'all'.")
        for value, name in (
            (eigensolver_tolerance, "eigensolver_tolerance"),
            (residual_tolerance, "residual_tolerance"),
            (propagation_ratio_tolerance, "propagation_ratio_tolerance"),
        ):
            _positive_real(value, name)
        if max_pml_fraction is None:
            pml_limit = None
        else:
            if isinstance(max_pml_fraction, (bool, np.bool_)):
                raise ConfigurationError("max_pml_fraction must lie in [0, 1] or be None.")
            pml_limit = float(max_pml_fraction)
            if not np.isfinite(pml_limit) or not 0.0 <= pml_limit <= 1.0:
                raise ConfigurationError("max_pml_fraction must lie in [0, 1] or be None.")
        target = self._default_guess() if neff_guess is None else _finite_complex(
            neff_guess, "neff_guess"
        )
        method = str(eigensolver).strip().lower()
        backend = str(backend).strip().lower()
        candidate_count = max(4 * requested, requested + 12)
        candidates: list[tuple[float, complex, ComplexArray, float, str, PeriodicFEMSystem2D]] = []
        for system in systems.values():
            report_system(self, system.basis.mesh, system.quadrature_order, system.full_size, system.ndofs,
                          backend, frequency=self.frequency, polarization=system.polarization,
                          direction=direction, requested_modes=requested)
            values, vectors, _, used_method = solve_qep_candidates(
                system,
                target=target,
                candidate_count=min(candidate_count, max(1, 2 * system.ndofs - 2)),
                tolerance=float(eigensolver_tolerance),
                eigensolver=method,
                backend=backend,
                dense_linearization_limit=_positive_integer(dense_linearization_limit, "dense_linearization_limit", 4),
            )
            for value, vector in zip(values, vectors.T, strict=True):
                candidates.append((abs(value - target), complex(value), np.asarray(vector), np.nan, used_method, system))
        candidates.sort(key=lambda item: item[0])
        pml_bands = face_bands(self, next(iter(systems.values())).basis)

        accepted: list[PeriodicMode] = []
        coefficients: list[ComplexArray] = []
        accepted_reduced: list[tuple[str, complex, ComplexArray]] = []
        rejected_residual = rejected_duplicate = rejected_energy = 0
        rejected_pml = rejected_direction = 0
        for _, neff, raw_vector, _, used_method, system in candidates:
            vector_norm = float(np.linalg.norm(raw_vector))
            if not np.isfinite(neff) or vector_norm <= np.finfo(float).tiny:
                continue
            vector = np.asarray(raw_vector / vector_norm, dtype=np.complex128)
            residual = system.relative_residual(vector, neff)
            if not np.isfinite(residual) or residual > residual_tolerance:
                rejected_residual += 1
                continue
            duplicate = False
            for previous_polarization, previous_value, previous_vector in accepted_reduced:
                if previous_polarization != system.polarization or abs(previous_value - neff) > 1e-8 * max(1.0, abs(neff)):
                    continue
                overlap = abs(np.vdot(previous_vector, vector)) / (
                    np.linalg.norm(previous_vector) * np.linalg.norm(vector)
                )
                if overlap > 1.0 - 1e-8:
                    duplicate = True
                    break
            if duplicate:
                rejected_duplicate += 1
                continue
            try:
                mode, full = self._make_mode(
                    system,
                    vector,
                    neff,
                    residual,
                    used_method,
                    len(accepted) + 1,
                    float(propagation_ratio_tolerance),
                    pml_bands,
                )
            except SolverError:
                rejected_energy += 1
                continue
            if pml_limit is not None and mode.pml_fraction > pml_limit:
                rejected_pml += 1
                continue
            if mode.metadata.get("pml_rms_ratio", 0.) > MAX_RMS_RATIO:
                rejected_pml += 1
                continue
            if not self._direction_matches(mode.direction, direction):
                rejected_direction += 1
                continue
            accepted.append(mode)
            coefficients.append(full)
            accepted_reduced.append((system.polarization, neff, vector))
            if len(accepted) == requested:
                break
        if len(accepted) < requested:
            raise SolverError(
                f"Only {len(accepted)} validated mode(s) were found; requested {requested}. "
                f"Rejected: QEP={rejected_residual}, duplicate={rejected_duplicate}, "
                f"energy={rejected_energy}, PML={rejected_pml}, "
                f"direction={rejected_direction}. Try direction='all', a closer "
                "neff_guess, a larger max_pml_fraction, or a finer mesh."
            )

        result = PeriodicModeSet(
            accepted,
            frequency=self.frequency,
            period=self.period,
            dimension=2,
            metadata={
                "eigensolver": method,
                "backend": backend,
                "requested_direction": direction,
                "geometry_revision": self.geometry.revision,
                "element_order": self.mesh_data.info.element_order,
                "mesh_element_tags": self.mesh_data.element_tags,
                "periodic_node_pairs": np.column_stack(
                    (self.mesh_data.slave_nodes, self.mesh_data.master_nodes)
                ),
                "physical_names": self.mesh_data.physical_names,
                "boundary_facets": {
                    name: np.asarray(self.mesh_data.mesh.facets[:, facets].T, dtype=np.int64)
                    for name, facets in self.mesh_data.boundary_facets.items()
                    if len(facets)
                },
            },
        )
        self._result = result
        self.modes = result
        self.neff = result.neff
        self.beta = result.beta
        self.gamma = result.gamma
        self.gammas = result.gamma
        self.eigenvalues = result.neff
        self.coefficients = np.stack(coefficients)
        self.eigenvectors = self.coefficients.T
        for component in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
            setattr(self, component, np.stack([mode.component(component) for mode in result]))
        return result

    def mesh(self, preset: str | None=None, *, geometry_tolerance: float | None=None, pml_layers: int=3, max_element_size: float | None=None, resolution: tuple[int, int] | None=None, wavelength_elements: int | None=None, element_order: int=2, quadrature_order: int=DEFAULT_QUADRATURE_ORDER):
        """Build the initial mesh; solve() may subsequently refine it."""
        settings = {'geometry_tolerance': geometry_tolerance, 'pml_layers': pml_layers, 'max_element_size': max_element_size, 'resolution': resolution, 'wavelength_elements': wavelength_elements, 'element_order': element_order, 'quadrature_order': quadrature_order}
        return self._initial_mesh(preset, settings)

    _physical_axes = ('x', 'z')


__all__ = ["PeriodicModeSolver2D"]
