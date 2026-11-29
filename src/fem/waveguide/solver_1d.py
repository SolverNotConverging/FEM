"""One-dimensional finite-element waveguide mode solver.

The public phasor convention is

``E(x, z, t) = Re{E(x) exp(+1j*omega*t - 1j*beta*z)}``.

For an x-stratified guide the Maxwell eigenproblem separates into scalar TE
(``E_y``) and TM (``H_y``) problems.  Both use continuous Lagrange line
elements on a mesh which conforms to every material, boundary, and PML
interface.  The two spectra are merged before the requested modes are
returned, so ``num_modes`` means the total number of modes rather than a
number per polarization.
"""

from __future__ import annotations

from fem.common.progress import report_system
from fem.common.validation import finite_complex
from fem.common.validation import positive_integer as _positive_integer
from fem.common.validation import positive_real as _finite_positive
from fem.common import materials
from .scene import WaveguideScene1D

from fem.common.modal_sweep import ModalSolverMixin

from dataclasses import dataclass
from typing import Literal, Sequence

from fem.common.discretization import DEFAULT_QUADRATURE_ORDER
import numpy as np
from fem.common._cell_material import CellMaterial
from fem.adaptivity._budget import check_candidate
from numpy.typing import NDArray
from scipy import linalg
from scipy.sparse import coo_matrix, csc_matrix, csr_matrix
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigs, splu

from fem.common._mesh_sizing import preset_edge
from fem.common.constants import C_0, EPSILON_0, MU_0
from .exceptions import (
    BackendCapabilityError,
    ConfigurationError,
    GeometryError,
    NotDiscretizedError,
    SolverError,
    StaleDiscretizationError,
)
from .geometry import (
    BoundaryRegion,
    GeometryModel1D,
    Interval,
    PMLSpec,
    Region,
)
from fem.common.diagonal import DiagonalMaterial, MaterialInput
from .meshing import FEMMesh1D, discretize_1d
from .results import Mode, ModeSet, SampledFields


ComplexArray = NDArray[np.complex128]
FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
Polarization = Literal["TE", "TM"]


@dataclass(frozen=True, slots=True)
class _PolarizationSystem:
    """Reduced generalized eigenproblem ``A u = neff**2 B u``."""

    polarization: Polarization
    A: csr_matrix
    B: csr_matrix
    physical_B: csr_matrix
    free_nodes: IntArray
    active_elements: NDArray[np.bool_]


@dataclass(frozen=True, slots=True)
class _Candidate:
    polarization: Polarization
    eigenvalue: complex
    neff: complex
    vector: ComplexArray
    residual: float


def _passive_material(material: DiagonalMaterial, context: str) -> None:
    """Reject gain while documenting the package's constitutive sign."""

    values = (*material.eps_r, *material.mu_r)
    tolerance = 64.0 * np.finfo(float).eps * max(1.0, *(abs(item) for item in values))
    if any(item.imag > tolerance for item in values):
        raise ConfigurationError(
            f"{context} is active under the +j*omega*t convention. "
            "Passive epsilon and mu must have non-positive imaginary parts."
        )
    if any(abs(item) <= np.finfo(float).tiny for item in material.eps_r):
        raise ConfigurationError("epsilon entries must be nonzero in the 1D FEM backend.")


class ModeSolver1D(WaveguideScene1D, ModalSolverMixin):
    """FEM-native mode solver for an x-stratified cross-section.

    Geometry is recorded continuously by the ``add_*`` methods.  Call
    :meth:`mesh` only after object placement, then call :meth:`solve`.

    Parameters
    ----------
    frequency:
        Frequency in hertz.
    x_range:
        Either a positive physical width (domain ``0..width``) or an explicit
        ``(minimum, maximum)`` pair in metres.
    """

    _pml_axes = "x"

    def __init__(self, *, frequency: float, x_range: float | Sequence[float], background_material: materials.Material=materials.vacuum) -> None:
        self._init_scene(background_material=background_material)
        background_epsilon, background_mu = materials.bulk_values(background_material)
        self.frequency = _finite_positive(frequency, "frequency")
        self.omega = 2.0 * np.pi * self.frequency
        self.k0 = self.omega / C_0

        background = DiagonalMaterial(background_epsilon, background_mu)
        _passive_material(background, "background material")
        self.geometry = GeometryModel1D(x_range, background)
        self.model = self.geometry
        self.x_span = self.geometry.x_span
        self.x_range = self.x_span

        self.mesh_data: FEMMesh1D | None = None
        self._result: ModeSet | None = None
        self._quadrature_order = DEFAULT_QUADRATURE_ORDER
        self._discretization_settings: dict[str, object] | None = None
        self._clear_result_views()
        self.geometry.add_change_listener(self._geometry_changed)

    def _clear_result_views(self) -> None:
        self._result = None
        self.modes = None
        self.neff = None
        self.beta = None
        self.eigenvalues = None
        self.neff_TE = None
        self.neff_TM = None
        for name in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
            if hasattr(self, name):
                delattr(self, name)

    def _geometry_changed(self) -> None:
        self.mesh_data = None
        self._clear_result_views()

    def _add_layer_impl(self, *, epsilon: MaterialInput, mu: MaterialInput, x_range: Sequence[float], name: str | None=None) -> Region:
        """Place a material interval and return its geometry handle.

        Later regions take precedence in overlap areas.  Material interfaces
        are inserted into the mesh exactly during :meth:`mesh`.
        """

        material = DiagonalMaterial(epsilon, mu)
        _passive_material(material, "layer material")
        handle = self.geometry.add_region(Interval(tuple(x_range)), material, name=name)
        self._geometry_changed()
        return handle

    @staticmethod
    def _validate_components(components: object | None) -> None:
        if components is None:
            return
        if isinstance(components, str):
            selected = {components.lower()}
        else:
            try:
                selected = {str(item).lower() for item in components}  # type: ignore[union-attr]
            except TypeError as exc:
                raise ConfigurationError("components must be a component sequence.") from exc
        if selected != {"xx", "yy", "zz"}:
            raise BackendCapabilityError(
                "Component-selective PEC/PMC regions are not part of the scalar 1D FEM formulation."
            )

    def _add_boundary(
        self,
        kind: Literal["pec", "pmc"],
        x_range: Sequence[float] | None,
        *,
        components: object | None,
        name: str | None,
    ) -> BoundaryRegion | None:
        self._validate_components(components)
        if x_range is None:
            self.geometry.set_outer_boundary(kind)
            self._geometry_changed()
            return None
        interval = Interval(tuple(x_range))
        if interval.x[0] < self.x_span[0] or interval.x[1] > self.x_span[1]:
            raise GeometryError("Boundary region lies outside the solver domain.")
        handle = self.geometry.add_boundary(interval, kind, name=name)
        self._geometry_changed()
        return handle

    def _add_pec_impl(self, *, x_range: Sequence[float] | None=None, components: object | None=None, name: str | None=None) -> BoundaryRegion | None:
        """Add an opaque PEC interval, or set both outer walls to PEC."""

        return self._add_boundary("pec", x_range, components=components, name=name)

    def _add_pmc_impl(self, *, x_range: Sequence[float] | None=None, components: object | None=None, name: str | None=None) -> BoundaryRegion | None:
        """Add an opaque PMC interval, or set both outer walls to PMC."""

        return self._add_boundary("pmc", x_range, components=components, name=name)

    def _add_impedance_surface_impl(self, *, Zs: complex | None=None, preset: str | None=None, x_range: Sequence[float], name: str | None=None) -> BoundaryRegion:
        """Record a scalar impedance object.

        Geometry and meshing support the object now; assembly intentionally
        raises a capability error until the orientation-dependent 1D Robin
        form is validated for both polarizations.
        """

        if preset is not None:
            raise BackendCapabilityError(
                "Named surface-impedance presets are not yet available in fem.waveguide."
            )
        if Zs is None:
            raise ConfigurationError("Supply Zs when preset is not specified.")
        impedance = complex(Zs)
        if not np.isfinite((impedance.real, impedance.imag)).all() or impedance.real < 0.0:
            raise ConfigurationError("Zs must be finite with nonnegative real part.")
        interval = Interval(tuple(x_range))
        if interval.x[0] < self.x_span[0] or interval.x[1] > self.x_span[1]:
            raise GeometryError("Impedance region lies outside the solver domain.")
        handle = self.geometry.add_boundary(
            interval,
            "impedance",
            impedance=impedance,
            name=name,
        )
        self._geometry_changed()
        return handle



    def _set_outer_boundary_impl(self, *, kind: str) -> None:
        """Set both transverse truncation walls to ``'pec'`` or ``'pmc'``."""

        self.geometry.set_outer_boundary(kind)
        self._geometry_changed()

    def _remove_impl(self, handle: Region | BoundaryRegion | PMLSpec) -> None:
        """Remove a previously returned geometry handle."""

        if isinstance(handle, PMLSpec):
            try:
                self.geometry.pmls.remove(handle)
            except ValueError as exc:
                raise GeometryError("The PML handle does not belong to this solver.") from exc
            self.geometry._changed()
        else:
            self.geometry.remove(handle)
        self._geometry_changed()

    @property
    def discretized(self) -> bool:
        """Whether a current, geometry-matching mesh is available."""

        return self.mesh_data is not None and self.mesh_data.geometry_revision == self.geometry.revision

    @property
    def result(self):
        return self._result


    @property
    def native_mesh(self) -> object:
        """Return the underlying scikit-fem line mesh."""

        return self._require_mesh().mesh

    def _mesh_impl(
        self,
        max_element_size: float | None = None,
        *,
        resolution: int | None = None,
        preset: str | None = None,
        wavelength_elements: int = 4,
        material_aware: bool = True,
        element_order: int = 2,
        quadrature_order: int = DEFAULT_QUADRATURE_ORDER,
    ) -> FEMMesh1D:
        """Create an interface-conforming line mesh.

        By default, element density follows the local material wavenumber:
        intervals with a larger conservative material-index estimate receive
        smaller elements.  ``wavelength_elements`` additionally sets the minimum
        number of elements per shortest local material wavelength.  Set
        ``material_aware=False`` to use a spatially uniform target size.
        """

        quadrature = _positive_integer(
            quadrature_order, "quadrature_order", minimum=2 * _positive_integer(element_order, "element_order")
        )
        wavelength_count = _positive_integer(
            wavelength_elements, "wavelength_elements", minimum=4
        )
        if not isinstance(material_aware, (bool, np.bool_)):
            raise ConfigurationError("material_aware must be a boolean.")
        if preset is not None:
            # Keep the normal line mesh's 24-interval geometry target.
            max_element_size = preset_edge(preset, self.wavelength, 1, element_order, np.ptp(self.x_span) / 24)
        mesh = discretize_1d(
            self.geometry,
            resolution=resolution,
            max_element_size=max_element_size,
            element_order=element_order,
            vacuum_wavenumber=self.k0,
            wavelength_elements=wavelength_count,
            material_aware=bool(material_aware),
        )
        check_candidate(self, mesh.mesh, element_order)
        self.mesh_data = mesh
        self._quadrature_order = quadrature
        self._discretization_settings = {
            "max_element_size": max_element_size,
            "resolution": resolution,
            "wavelength_elements": wavelength_count,
            "material_aware": bool(material_aware),
            "element_order": element_order,
            "quadrature_order": quadrature,
        }
        self._clear_result_views()
        return mesh

    def _reassemble_frequency(self):
        # The line solver assembles its operators inside each eigensolve.
        self._clear_result_views()

    def refine(self, factor: float = 2.0) -> FEMMesh1D:
        """Remesh the current geometry with ``factor`` times the density.

        Refinement scales every active size control, preserves material-aware
        grading and exact interfaces, and invalidates any previously solved
        modes.  Repeated calls refine relative to the most recent mesh.
        """

        density_factor = _finite_positive(factor, "refinement factor")
        if not np.isfinite(density_factor) or density_factor <= 1.0:
            raise ConfigurationError(
                "refinement factor must be finite and greater than one."
            )
        self._require_mesh()
        if self._discretization_settings is None:  # defensive invariant
            raise NotDiscretizedError("Call mesh() before refine().")

        settings = dict(self._discretization_settings)
        resolution = settings["resolution"]
        maximum = settings["max_element_size"]
        if resolution is None and maximum is None:
            resolution = int(np.ceil(24 * density_factor))
        elif resolution is not None:
            resolution = int(np.ceil(int(resolution) * density_factor))
        if maximum is not None:
            maximum = float(maximum) / density_factor

        wavelength_elements = int(
            np.ceil(int(settings["wavelength_elements"]) * density_factor)
        )
        return self._mesh_impl(
            max_element_size=maximum,
            resolution=resolution,
            wavelength_elements=wavelength_elements,
            material_aware=bool(settings["material_aware"]),
            element_order=int(settings["element_order"]),
            quadrature_order=int(settings["quadrature_order"]),
        )

    def _require_mesh(self) -> FEMMesh1D:
        if self.mesh_data is None:
            raise NotDiscretizedError(
                "Call mesh() after placing all geometry and before solve()."
            )
        if self.mesh_data.geometry_revision != self.geometry.revision:
            raise StaleDiscretizationError(
                "Geometry changed after discretization; call mesh() again."
            )
        return self.mesh_data

    def _transformed_material_at(
        self, x: FloatArray
    ) -> tuple[ComplexArray, ComplexArray]:
        geometry = self._material_geometry()
        if self.mesh_data.element_tags is None:
            return geometry.transformed_material_at(x)
        return CellMaterial(geometry, self.mesh_data.element_tags).on_cells(x)

    def _boundary_masks(
        self, nodes: FloatArray
    ) -> tuple[NDArray[np.bool_], NDArray[np.bool_], NDArray[np.bool_]]:
        centres = 0.5 * (nodes[:-1] + nodes[1:])
        blocked = np.zeros(centres.size, dtype=bool)
        pec_nodes = np.zeros(nodes.size, dtype=bool)
        pmc_nodes = np.zeros(nodes.size, dtype=bool)
        tolerance = 128.0 * np.finfo(float).eps * max(
            1.0, abs(self.x_span[0]), abs(self.x_span[1])
        )

        for boundary in self.geometry.boundaries:
            if boundary.kind == "impedance":
                raise BackendCapabilityError(
                    "1D FEM impedance-surface assembly is not implemented yet."
                )
            if boundary.kind not in {"pec", "pmc"}:
                raise ConfigurationError(f"Unknown boundary kind {boundary.kind!r}.")
            interval = boundary.shape
            if not isinstance(interval, Interval):
                raise ConfigurationError("1D boundaries must use Interval geometry.")
            mask = (centres > interval.x[0] - tolerance) & (
                centres < interval.x[1] + tolerance
            )
            blocked |= mask
            endpoint_mask = np.isclose(nodes, interval.x[0], rtol=0.0, atol=tolerance)
            endpoint_mask |= np.isclose(nodes, interval.x[1], rtol=0.0, atol=tolerance)
            if boundary.kind == "pec":
                pec_nodes |= endpoint_mask
            else:
                pmc_nodes |= endpoint_mask

        if np.all(blocked):
            raise SolverError("Boundary objects remove the complete 1D solve domain.")
        return blocked, pec_nodes, pmc_nodes

    def _assemble_systems(self) -> tuple[_PolarizationSystem, _PolarizationSystem]:
        mesh = self._require_mesh()
        nodes = np.asarray(mesh.nodes, dtype=float)
        widths_xi = self.k0 * np.diff(nodes)
        # Gauss points integrate the varying transformation-optics coefficients
        # inside PML elements.  Midpoint material sampling is insufficient even
        # for the P1 mass form, whose shape-function products are quadratic.
        points, weights = np.polynomial.legendre.leggauss(
            (self._quadrature_order + 2) // 2
        )
        t = (points + 1) / 2
        quadratic = mesh.info.element_order == 2
        if quadratic:
            shapes = np.stack(((1 - t) * (1 - 2*t), t * (2*t - 1), 4*t*(1 - t)))
            derivatives = np.stack((4*t - 3, 4*t - 1, 4 - 8*t))
        else:
            shapes = np.stack((1 - t, t))
            derivatives = np.stack((-np.ones_like(t), np.ones_like(t)))
        coordinates = nodes[:-1, None] + np.diff(nodes)[:, None] * t
        eps, mu = self._transformed_material_at(coordinates)
        if np.any(np.abs(eps) <= np.finfo(float).tiny) or np.any(
            np.abs(mu) <= np.finfo(float).tiny
        ):
            raise ConfigurationError("epsilon and mu must be nonzero throughout the mesh.")

        blocked, pec_nodes, pmc_nodes = self._boundary_masks(nodes)
        active_elements = ~blocked
        active_nodes = np.zeros(nodes.size, dtype=bool)
        active_indices = np.flatnonzero(active_elements)
        physical = self._non_pml_elements((nodes[:-1] + nodes[1:]) / 2)[active_indices]
        active_nodes[active_indices] = True
        active_nodes[active_indices + 1] = True

        dofs = np.column_stack((active_indices, active_indices + 1))
        if quadratic:
            dofs = np.column_stack((dofs, nodes.size + active_indices))
            active_nodes = np.concatenate((active_nodes, active_elements))
        rows = np.repeat(dofs, dofs.shape[1], axis=1).ravel()
        columns = np.tile(dofs, (1, dofs.shape[1])).ravel()
        h = widths_xi[active_indices]
        mass_weights = np.einsum("q,iq,jq->qij", weights / 2.0, shapes, shapes)
        gradient_weights = np.einsum("q,iq,jq->qij", weights / 2, derivatives, derivatives)

        systems: list[_PolarizationSystem] = []
        for polarization in ("TE", "TM"):
            if polarization == "TE":
                mass_a = eps[1]
                stiffness = 1.0 / mu[2]
                mass_b = 1.0 / mu[0]
                constrained = pec_nodes.copy()
                if self.geometry.outer_boundary == "pec":
                    constrained[[0, -1]] = True
            else:
                mass_a = mu[1]
                stiffness = 1.0 / eps[2]
                mass_b = 1.0 / eps[0]
                constrained = pmc_nodes.copy()
                if self.geometry.outer_boundary == "pmc":
                    constrained[[0, -1]] = True

            local_a = h[:, None, None] * np.einsum(
                "eq,qij->eij", mass_a[active_indices], mass_weights
            )
            local_a -= np.einsum("eq,qij->eij", stiffness[active_indices], gradient_weights) / h[:, None, None]
            local_b = h[:, None, None] * np.einsum(
                "eq,qij->eij", mass_b[active_indices], mass_weights
            )

            if quadratic:
                constrained = np.pad(constrained, (0, len(active_elements)))
            free = np.flatnonzero(active_nodes & ~constrained).astype(np.int64)
            if free.size < 2:
                raise SolverError(
                    f"The {polarization} problem has fewer than two unconstrained nodal DOFs."
                )
            shape = (len(active_nodes), len(active_nodes))
            full_a = coo_matrix((local_a.ravel(), (rows, columns)), shape=shape).tocsr()
            full_b = coo_matrix((local_b.ravel(), (rows, columns)), shape=shape).tocsr()
            reduced_b = full_b[free][:, free].tocsr()
            physical_b = reduced_b
            if not np.all(physical):
                physical_local = local_b * physical[:, None, None]
                physical_full = coo_matrix((physical_local.ravel(), (rows, columns)), shape=shape).tocsr()
                physical_b = physical_full[free][:, free].tocsr()
            systems.append(
                _PolarizationSystem(
                    polarization=polarization,
                    A=full_a[free][:, free].tocsr(),
                    B=reduced_b,
                    physical_B=physical_b,
                    free_nodes=free,
                    active_elements=np.array(active_elements, copy=True),
                )
            )
        return systems[0], systems[1]

    @staticmethod
    def _select_neff(eigenvalue: complex, admittance: complex) -> complex:
        root = complex(np.sqrt(complex(eigenvalue)))
        tolerance = 1e-12 * max(1.0, abs(root))
        # Real longitudinal power is proportional to Re(n * u† B_physical u)
        # for both scalar polarizations. The reciprocal partner reverses it.
        flux = root * admittance
        resolved = abs(flux.real) > 1e-10 * abs(flux)
        if (resolved and flux.real < 0) or (not resolved and root.imag > 0):
            root = -root
        real = 0.0 if abs(root.real) <= tolerance else root.real
        imag = 0.0 if abs(root.imag) <= tolerance else root.imag
        return complex(real, imag)

    @staticmethod
    def _eigen_residual(
        system: _PolarizationSystem,
        eigenvalue: complex,
        vector: ComplexArray,
    ) -> float:
        left = system.A @ vector
        right = complex(eigenvalue) * (system.B @ vector)
        denominator = float(np.linalg.norm(left) + np.linalg.norm(right))
        residual = left - right
        return float(np.linalg.norm(residual) if denominator == 0.0 else np.linalg.norm(residual) / denominator)

    def _eigenpairs(
        self,
        system: _PolarizationSystem,
        sigma: complex,
        requested: int,
        tolerance: float,
        dense_limit: int,
        backend: str = "auto",
    ) -> tuple[ComplexArray, ComplexArray, str]:
        size = system.A.shape[0]
        candidate_count = min(size, max(2 * requested + 6, 10))
        if backend in ("gpu", "hybrid"):
            from fem.common.linalg import generalized_eigenpairs
            return generalized_eigenpairs(system.A, system.B, target=sigma,
                count=candidate_count, tolerance=tolerance, backend=backend)
        use_dense = size <= dense_limit or candidate_count >= size - 1
        if use_dense:
            try:
                values, vectors = linalg.eig(
                    system.A.toarray(),
                    system.B.toarray(),
                    check_finite=False,
                )
                method = "dense-generalized"
            except linalg.LinAlgError as exc:
                # Some LAPACK GGEV builds fail to converge for the complex-
                # symmetric mass matrices produced by transformation-optics
                # PMLs even though shift-invert remains well conditioned.
                if size <= 3:
                    raise SolverError(
                        f"Dense {system.polarization} eigenproblem failed and "
                        "is too small for sparse fallback."
                    ) from exc
                use_dense = False
        if not use_dense:
            count = min(candidate_count, size - 2)
            # Avoid an exactly singular factorization when the requested shift
            # lands on a mode (the homogeneous TEM case does this routinely).
            # An offset near machine precision leaves the factorization so ill
            # conditioned that otherwise accurate neighbouring eigenvectors
            # can fail the residual filter; 1e-6 is still negligible on the
            # dimensionless neff**2 scale while keeping shift-invert stable.
            shift = complex(sigma) + 1e-6j * max(1.0, abs(sigma))
            rng = np.random.default_rng(20260828)
            initial = rng.standard_normal(size) + 1j * rng.standard_normal(size)
            try:
                factor = splu(csc_matrix(system.A - shift * system.B))

                def apply_shift_invert(vector: ComplexArray) -> ComplexArray:
                    return np.asarray(
                        factor.solve(system.B @ vector), dtype=np.complex128
                    )

                operator = LinearOperator(
                    (size, size), matvec=apply_shift_invert, dtype=np.complex128
                )
                theta, vectors = eigs(
                    operator,
                    k=count,
                    which="LM",
                    v0=initial,
                    tol=tolerance,
                    maxiter=max(3000, 20 * size),
                )
            except ArpackNoConvergence as exc:
                if exc.eigenvalues is None or exc.eigenvectors is None:
                    raise SolverError(
                        f"Sparse {system.polarization} mode iteration did not converge."
                    ) from exc
                theta = exc.eigenvalues
                vectors = exc.eigenvectors
            except (RuntimeError, ValueError) as exc:
                raise SolverError(
                    f"Sparse {system.polarization} eigenproblem failed near neff**2={sigma!r}."
                ) from exc
            valid = np.abs(theta) > np.finfo(float).eps
            values = shift + 1.0 / theta[valid]
            vectors = vectors[:, valid]
            method = "sparse-shift-invert"

        finite = np.isfinite(values)
        values = np.asarray(values[finite], dtype=np.complex128)
        vectors = np.asarray(vectors[:, finite], dtype=np.complex128)
        order = np.argsort(np.abs(values - sigma))
        return values[order], vectors[:, order], method

    def _default_neff_guess(self, active_elements: NDArray[np.bool_]) -> complex:
        mesh = self._require_mesh()
        centres = 0.5 * (mesh.nodes[:-1] + mesh.nodes[1:])
        eps, mu = self.geometry.material_at(centres)
        estimates = np.concatenate(
            (
                eps[1, active_elements] * mu[0, active_elements],
                mu[1, active_elements] * eps[0, active_elements],
            )
        )
        if estimates.size == 0:
            raise SolverError("No active material elements remain.")
        admittances = np.concatenate((1 / mu[0, active_elements], 1 / eps[0, active_elements]))
        roots = np.asarray([self._select_neff(value, admittance)
                            for value, admittance in zip(estimates, admittances, strict=True)])
        return complex(roots[int(np.argmax(np.abs(roots)))])

    def _is_lossless_closed_model(self) -> bool:
        """Whether exact generalized eigenvalues should be real."""

        if self.geometry.pmls:
            return False
        materials = [
            self.geometry.background,
            *(region.material for region in self.geometry.regions),
        ]
        return all(
            value.imag == 0.0
            for material in materials
            for value in (*material.eps_r, *material.mu_r)
        )

    def _mode_fields(
        self,
        candidate: _Candidate,
        system: _PolarizationSystem,
        index: int,
    ) -> Mode:
        mesh = self._require_mesh()
        nodes = np.asarray(mesh.nodes, dtype=float)
        cells = np.column_stack(
            (np.arange(nodes.size - 1, dtype=np.int64), np.arange(1, nodes.size, dtype=np.int64))
        )
        centres = 0.5 * (nodes[:-1] + nodes[1:])
        widths = np.diff(nodes)
        eps_transformed, mu_transformed = self._transformed_material_at(centres)
        eps_physical, mu_physical = self.geometry.material_at(centres)
        material_index = np.sqrt(
            np.max(np.abs(eps_physical * mu_physical), axis=0)
        )

        quadratic = mesh.info.element_order == 2
        coefficients = np.zeros(nodes.size + (len(widths) if quadratic else 0), dtype=np.complex128)
        coefficients[system.free_nodes] = candidate.vector
        nodal = coefficients[:nodes.size]
        primary = coefficients[nodes.size:].copy() if quadratic else 0.5 * (nodal[:-1] + nodal[1:])
        derivative = np.diff(nodal) / widths
        primary[~system.active_elements] = 0.0
        derivative[~system.active_elements] = 0.0

        zeros = np.zeros(centres.size, dtype=np.complex128)
        beta = self.k0 * candidate.neff
        if candidate.polarization == "TE":
            ex, ey, ez = zeros.copy(), primary, zeros.copy()
            hx = -beta * ey / (self.omega * MU_0 * mu_transformed[0])
            hy = zeros.copy()
            hz = 1j * derivative / (self.omega * MU_0 * mu_transformed[2])
            longitudinal_flux = -ey * np.conj(hx)
        else:
            hx, hy, hz = zeros.copy(), primary, zeros.copy()
            ex = beta * hy / (self.omega * EPSILON_0 * eps_transformed[0])
            ey = zeros.copy()
            ez = -1j * derivative / (self.omega * EPSILON_0 * eps_transformed[2])
            longitudinal_flux = ex * np.conj(hy)

        physical_cells = system.active_elements & self._non_pml_elements(centres)
        primary_density = np.abs(primary)**2
        complex_power = 0.5 * np.sum(widths[physical_cells] * longitudinal_flux[physical_cells])
        if quadratic:
            xi, weights = np.polynomial.legendre.leggauss((self._quadrature_order + 2) // 2)
            x = centres[:, None] + widths[:, None] * xi / 2
            eq, mq = self._transformed_material_at(x)
            # Evaluate the quadratic primary and transverse power at Gauss points.
            uq = (primary[:, None] * (1 - xi**2) + nodal[:-1, None] * xi*(xi - 1)/2
                  + nodal[1:, None] * xi*(xi + 1)/2)
            magnitude = abs(uq)**2
            primary_density = magnitude @ (weights / 2)
            admittance = (np.conj(beta / (self.omega * MU_0 * mq[0])) if candidate.polarization == "TE"
                          else beta / (self.omega * EPSILON_0 * eq[0]))
            flux_integral = (magnitude * admittance) @ (weights / 2)
            complex_power = .5 * np.sum(widths[physical_cells] * flux_integral[physical_cells])
        real_power = float(np.real(complex_power))
        power_scale = max(float(np.max(np.abs(primary))), np.finfo(float).tiny)
        if real_power > 1e-12 * power_scale**2 * max(self.x_range[1] - self.x_range[0], np.finfo(float).tiny):
            scale = 1.0 / np.sqrt(real_power)
            normalization = "unit-power"
        else:
            norm = float(np.sqrt(np.sum(widths[system.active_elements] * primary_density[system.active_elements])))
            if norm <= np.finfo(float).tiny:
                raise SolverError("An eigenvector has zero physical norm.")
            scale = 1.0 / norm
            normalization = "l2"

        phase_source = primary
        pivot = phase_source[int(np.argmax(np.abs(phase_source)))]
        phase = 1.0 + 0.0j if abs(pivot) == 0.0 else np.exp(-1j * np.angle(pivot))
        factor = scale * phase
        values = {
            "Ex": np.asarray(ex * factor, dtype=np.complex128),
            "Ey": np.asarray(ey * factor, dtype=np.complex128),
            "Ez": np.asarray(ez * factor, dtype=np.complex128),
            "Hx": np.asarray(hx * factor, dtype=np.complex128),
            "Hy": np.asarray(hy * factor, dtype=np.complex128),
            "Hz": np.asarray(hz * factor, dtype=np.complex128),
        }
        normalized_power = float(real_power * abs(scale) ** 2)
        sampled = SampledFields(
            coordinates=centres[:, np.newaxis],
            values=values,
            dimension=1,
            mesh_points=nodes[:, np.newaxis],
            mesh_cells=cells,
            material=np.asarray(eps_physical[1], dtype=np.complex128),
            metadata={
                "x_nodes": np.array(nodes, copy=True),
                "active_elements": np.array(system.active_elements, copy=True),
                "material_index": np.asarray(material_index, dtype=float),
                "phasor_convention": "exp(+1j*omega*t - 1j*beta*z)",
            },
        )
        return Mode(
            neff=candidate.neff,
            beta=complex(beta),
            fields=sampled,
            index=index,
            polarization=candidate.polarization,
            eigenvalue=candidate.eigenvalue,
            power=normalized_power,
            normalization=normalization,
            residual=candidate.residual,
            divergence_residual=0.0 if candidate.polarization == "TE" else None,
            metadata={
                "nodal_primary": np.asarray(nodal * factor),
                "midpoint_primary": np.asarray(primary * factor),
                "attenuation": float(-np.imag(beta)),
                "complex_power_before_normalization": complex(complex_power),
            },
        )

    def _non_pml_elements(self, centres: FloatArray) -> NDArray[np.bool_]:
        result = np.ones(centres.size, dtype=bool)
        xmin, xmax = self.x_span
        for pml in self.geometry.pmls:
            if pml.direction in {"x-", "x", "all"}:
                result &= centres >= xmin + pml.thickness
            if pml.direction in {"x+", "x", "all"}:
                result &= centres <= xmax - pml.thickness
        return result

    def solve(self, *, neff_guess: complex | None=None, num_modes: int=4, direction: Literal["forward"]="forward", eigensolver_tolerance: float=1e-10, residual_tolerance: float=1e-07, dense_limit: int=450, backend: str="auto", max_refinements: int=2, adaptive_tolerance: float=0.05, max_elements: int | None=None, max_dofs: int | None=None):
        """Solve and return modes with separate algebraic and adaptive controls."""
        if direction != "forward":
            raise ConfigurationError("The 1D scalar solver selects the forward square-root branch.")
        from fem.common.linalg import resolve_eigen_backend
        backend = resolve_eigen_backend(backend)
        from .adaptive import solve_1d
        options = {'neff_guess': neff_guess, 'num_modes': num_modes, 'tol': eigensolver_tolerance, 'residual_tolerance': residual_tolerance, 'dense_limit': dense_limit, 'backend': backend}
        return self._finish_result(solve_1d(self, (), options, max_refinements, adaptive_tolerance, max_elements, max_dofs))


    def _solve_once(
        self,
        neff_guess: complex | None = None,
        num_modes: int | None = None,
        *,
        tol: float = 1e-10,
        residual_tolerance: float = 1e-7,
        dense_limit: int = 450,
        backend: str = "auto",
    ) -> ModeSet:
        """Solve, merge, normalize, and return the requested TE/TM modes."""

        requested = _positive_integer(num_modes, "num_modes")
        tolerance = _finite_positive(tol, "tol")
        residual_limit = _finite_positive(residual_tolerance, "residual_tolerance")
        dense_threshold = _positive_integer(dense_limit, "dense_limit", minimum=2)
        from fem.common.linalg import resolve_eigen_backend
        backend = resolve_eigen_backend(backend)
        te_system, tm_system = self._assemble_systems()

        supplied_guess = None if neff_guess is None else finite_complex(neff_guess, "neff_guess")
        if supplied_guess is None:
            guess = self._default_neff_guess(te_system.active_elements)
        else:
            guess = complex(supplied_guess)
            if not np.isfinite((guess.real, guess.imag)).all():
                raise ConfigurationError("neff_guess must be finite.")
        sigma = guess**2

        candidates: list[_Candidate] = []
        methods: dict[str, str] = {}
        rejected = 0
        mesh = self.mesh_data.mesh
        field_dofs = mesh.nvertices + (self.mesh_data.info.element_order - 1) * mesh.nelements
        for system in (te_system, tm_system):
            report_system(self, mesh, self._quadrature_order, field_dofs, system.free_nodes.size, backend,
                          frequency=self.frequency, polarization=system.polarization, requested_modes=requested)
            values, vectors, method = self._eigenpairs(
                system,
                sigma,
                requested,
                tolerance,
                dense_threshold,
                backend,
            )
            methods[system.polarization] = method
            for eigenvalue, vector in zip(values, vectors.T, strict=True):
                eigenvalue = complex(eigenvalue)
                if self._is_lossless_closed_model() and abs(eigenvalue.imag) <= (
                    1e-8 * max(1.0, abs(eigenvalue.real))
                ):
                    eigenvalue = complex(eigenvalue.real)
                norm = float(np.linalg.norm(vector))
                if norm <= np.finfo(float).tiny:
                    continue
                normalized = np.asarray(vector / norm, dtype=np.complex128)
                residual = self._eigen_residual(system, eigenvalue, normalized)
                if not np.isfinite(residual) or residual > residual_limit:
                    rejected += 1
                    continue
                candidates.append(
                    _Candidate(
                        polarization=system.polarization,
                        eigenvalue=eigenvalue,
                        neff=self._select_neff(eigenvalue, np.vdot(normalized, system.physical_B @ normalized)),
                        vector=normalized,
                        residual=residual,
                    )
                )

        candidates.sort(
            key=lambda item: (
                abs(item.neff - guess),
                0 if item.polarization == "TM" else 1,
                -item.neff.real,
            )
        )
        selected = candidates[:requested]
        if len(selected) < requested:
            raise SolverError(
                f"Requested {requested} modes near neff={guess!r}, but only "
                f"{len(selected)} passed the residual tolerance; rejected={rejected}."
            )

        system_by_polarization = {"TE": te_system, "TM": tm_system}
        mode_objects = tuple(
            self._mode_fields(
                candidate,
                system_by_polarization[candidate.polarization],
                index,
            )
            for index, candidate in enumerate(selected)
        )
        solution = ModeSet(
            mode_objects,
            frequency=self.frequency,
            k0=self.k0,
            dimension=1,
            backend=backend,
            metadata={
                "methods": methods,
                "requested_direction": "forward",
                "neff_guess": guess,
                "mesh_info": self._require_mesh().info,
                "quadrature_order": self._quadrature_order,
                "phasor_convention": "exp(+1j*omega*t - 1j*beta*z)",
            },
        )
        self._result = solution
        self.modes = solution
        self.neff = np.asarray([mode.neff for mode in solution], dtype=np.complex128)
        self.beta = np.asarray([mode.beta for mode in solution], dtype=np.complex128)
        self.eigenvalues = np.asarray(
            [mode.eigenvalue for mode in solution], dtype=np.complex128
        )
        for polarization in ("TE", "TM"):
            subset = [mode for mode in solution if mode.polarization == polarization]
            setattr(
                self,
                f"neff_{polarization}",
                np.asarray([mode.neff for mode in subset], dtype=np.complex128),
            )
        for component in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
            setattr(
                self,
                component,
                np.column_stack([mode.fields.values[component] for mode in solution]),
            )
        return solution

    def mesh(self, preset: str | None=None, *, max_element_size: float | None=None, resolution: int | None=None, wavelength_elements: int | None=None, material_aware: bool=True, element_order: int=2, quadrature_order: int=DEFAULT_QUADRATURE_ORDER):
        """Build the initial mesh; solve() may subsequently refine it."""
        settings = {'max_element_size': max_element_size, 'resolution': resolution, 'wavelength_elements': wavelength_elements, 'material_aware': material_aware, 'element_order': element_order, 'quadrature_order': quadrature_order}
        return self._initial_mesh(preset, settings)

    _physical_axes = ('x',)


__all__ = ["ModeSolver1D"]
