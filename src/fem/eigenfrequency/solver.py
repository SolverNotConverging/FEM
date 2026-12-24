"""Fixed-Bloch-phase Maxwell eigenfrequencies for rectangular cells."""

from dataclasses import replace
import sys
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse.linalg import norm as sparse_norm
from tqdm.auto import tqdm

from fem.common import materials
from fem.common._modal_pml import matched_subspace_overlaps, weighted_field_samples
from fem.tracking.api import ModeTracking, resolve_tracking
from fem.tracking.sweep import track_cases
from fem.common.constants import C_0
from fem.common.contracts import mesh_snapshot
from fem.common.diagonal import DiagonalMaterial
from fem.common.eigen_validation import PencilScale
from fem.common.errors import ConfigurationError, NoResultError, SolverError
from fem.common.linalg import accelerated_solve, generalized_eigenpairs, eigen_plan
from fem.common.pml import PMLSpec
from fem.common.progress import report_system
from fem.common.validation import finite_real, positive_integer, positive_real, real_array
from fem.periodic.geometry import GeometryModel2D, GeometryModel3D
from fem.periodic.meshing_2d import discretize_periodic_2d
from fem.periodic.meshing_3d import discretize_3d
from fem.periodic.scene import PeriodicScene2D, PeriodicScene3D
from ._assembly import MaxwellSystem
from ._constraints import seam_nodes
from ._refinement import frequency_changes, mesh_match
from .results import EigenfrequencyMode, EigenfrequencyModes, EigenfrequencySweep, sample_geometry


def _format_kpoint(phases):
    return "(" + ", ".join(f"{k:g}" for k in phases / (2 * np.pi)) + ")"


class _InsufficientModes(SolverError):
    """The current mesh did not yield enough accepted finite poles."""


class _EigenfrequencySolver:
    def _initialize(self, geometry, background, boundary, axes):
        self._init_scene(background_material=background)
        self.geometry = geometry
        self.set_boundary(material=boundary)
        try:
            self._periodic_axes = tuple(axes)
        except TypeError as exc:
            raise ConfigurationError("periodic_axes must be a sequence of axis names.") from exc
        if any(a not in self._physical_axes for a in self.periodic_axes) or len(
            set(self.periodic_axes)
        ) != len(self.periodic_axes):
            raise ConfigurationError(
                f"periodic_axes must contain distinct axes from {self._physical_axes}."
            )
        self._axis_indices = tuple(self._physical_axes.index(axis) for axis in self.periodic_axes)
        widths = []
        for axis in self._physical_axes:
            span = getattr(geometry, axis + "_span")
            setattr(self, axis + "_range", span)
            widths.append(span[1] - span[0])
        self._length = max(widths)
        self._profiles = {}
        self._automatic_sides = set()
        self._mesh_settings = {}
        self._invalidate()
        geometry.add_change_listener(self._invalidate)

    @property
    def periodic_axes(self):
        return self._periodic_axes

    def show(self, *, block=True):
        if self.result is None:
            raise NoResultError("Solve the eigenfrequency problem before opening its viewer.")
        return self.result.show(block=block)

    def _invalidate(self):
        self.mesh_data = None
        self.result = None
        self._systems = {}
        self._snapshot = None
        self._sample_geometry = None

    def add_pml(self, *, thickness, direction="all", sigma_max=None, order=3):
        """Place a polynomial PML inside the selected nonperiodic box faces."""
        free_axes = tuple(a for a in self._physical_axes if a not in self.periodic_axes)
        sides = PMLSpec.sides_for_direction(direction, free_axes)
        if not sides:
            raise ConfigurationError("PML requires at least one nonperiodic face.")
        profile = PMLSpec(
            thickness,
            order,
            1.0 if sigma_max is None else positive_real(sigma_max, "sigma_max"),
            direction,
        )
        profiles = dict(self._profiles)
        for side in sides:
            if side in profiles:
                raise ConfigurationError(f"The {side} face already has a PML.")
            profiles[side] = profile
        for axis in free_axes:
            lo, hi = getattr(self, axis + "_range")
            if sum(p.thickness for s, p in profiles.items() if s[0] == axis) >= hi - lo:
                raise ConfigurationError(f"PML layers consume the entire {axis} span.")
        self._profiles = profiles
        if sigma_max is None:
            self._automatic_sides.update(sides)
        self._invalidate()
        return profile

    def mesh(self, *, max_element_size=None, element_order=1, geometry_order: int | str=2):
        from fem.common.discretization import geometry_degree
        geometry_order = geometry_degree(geometry_order)
        order = positive_integer(element_order, "element_order")
        if order not in (1, 2):
            raise ConfigurationError("element_order must be 1 or 2.")
        size = (
            self._length / 8
            if max_element_size is None
            else positive_real(max_element_size, "max_element_size")
        )
        data = self._discretize(size, order, geometry_order)
        self._mesh_settings = dict(max_element_size=size, element_order=order, geometry_order=geometry_order)
        return data

    def _discretize(self, size, order, geometry_order):
        for profile in self._profiles.values():
            size = min(size, profile.thickness / 4)
        discretize = discretize_periodic_2d if len(self._physical_axes) == 2 else discretize_3d
        data = discretize(
            self.geometry,
            max_element_size=size,
            element_order=order,
            periodic_axes=self._axis_indices,
            geometry_order=geometry_order,
        )
        pairs = seam_nodes(data, self._axis_indices)
        snapshot = mesh_snapshot(data, axes=self._physical_axes)
        snapshot = replace(
            snapshot, metadata={**snapshot.metadata, "context": self._scene_context()}
        )
        self._invalidate()
        self.mesh_data, self._pairs, self._snapshot = data, pairs, snapshot
        self._sample_geometry = sample_geometry(snapshot)
        return data

    def _phases(self, kpoint, phase_rad):
        if phase_rad is not None:
            if (
                kpoint is not None
                or not isinstance(phase_rad, dict)
                or set(phase_rad) != set(self.periodic_axes)
            ):
                raise ConfigurationError(
                    "Supply either kpoint or phase_rad keyed by each periodic axis."
                )
            return np.array([finite_real(phase_rad[a], "phase_rad") for a in self.periodic_axes])
        if kpoint is None:
            return np.zeros(len(self.periodic_axes))
        kpoint = real_array(kpoint, "kpoint")
        if kpoint.shape != (len(self.periodic_axes),):
            raise ConfigurationError("Supply one reduced kpoint coordinate per periodic axis.")
        return 2 * np.pi * kpoint

    def _system(self, pol, target, strength):
        key = (pol, target if self._automatic_sides else None, strength)
        if key not in self._systems:
            profiles = {}
            for side, profile in self._profiles.items():
                sigma = profile.sigma_max
                if side in self._automatic_sides:
                    if target is None:
                        raise ConfigurationError(
                            "Automatic PML strength requires target_frequency in Hz."
                        )
                    sigma = (
                        -(profile.order + 1)
                        * np.log(1e-6)
                        * C_0
                        / (4 * np.pi * target * profile.thickness)
                    )
                profiles[side] = replace(profile, sigma_max=sigma * strength)
            self._systems[key] = MaxwellSystem(self, pol, self._pairs, profiles)
        return self._systems[key]

    def _lossless(self):
        media = [self.geometry.background, *(r.material for r in self.geometry.regions)]
        return not self._profiles and all(
            np.isreal(m.eps_r).all()
            and np.isreal(m.mu_r).all()
            and np.min(np.real(m.eps_r)) > 0
            and np.min(np.real(m.mu_r)) > 0
            for m in media
        )

    def _solve_modes(self, phases, target, count, tolerance, backend, strength):
        modes = []
        rejected = []
        scale = C_0 / (2 * np.pi * self._length)
        target_value = -0.1 if target is None else (target / scale) ** 2
        lossless = self._lossless()
        gamma = np.allclose(np.exp(1j * phases), 1, rtol=0, atol=1e-14)
        for pol in self._polarizations:
            system = self._system(pol, target, strength)
            a, b, p, k, m = system.pencil(phases)
            if p.shape[1] < 2:
                raise SolverError("Too few independent field unknowns. Refine the mesh.")
            report_system(
                self,
                system.basis.mesh,
                system.quadrature_order,
                system.basis.N,
                p.shape[1],
                backend,
                polarization=pol,
                requested_modes=count,
                system_dofs=a.shape[0],
                target_frequency=f"{target:g} Hz" if target is not None else "lowest",
                periodic_axes=",".join(self.periodic_axes) or None,
                kpoint=_format_kpoint(phases) if self.periodic_axes else None,
                pml_strength_scale=strength if self._profiles else None,
            )
            # Translate the spectrum by one so the CUDA Ritz residual remains
            # well-scaled for the zero-frequency acoustic branches at Gamma.
            values, vectors, method = generalized_eigenpairs(
                a + b,
                b,
                target=target_value + 1,
                count=min(count + 5, a.shape[0] - 2),
                tolerance=tolerance,
                backend=backend,
            )
            if lossless and system.vector and backend in ("hybrid", "gpu"):
                # The translated CUDA pencil can be converged while the
                # physical transverse pair still carries higher-band leakage.
                # One block inverse iteration on the mixed system restores
                # both the weak Gauss constraint and a small curl residual.
                near_null = abs(values - 1) < 1e-5
                if np.any(near_null):
                    vectors[:, near_null] = accelerated_solve(
                        a + 0.1 * b,
                        b @ vectors[:, near_null],
                        backend,
                    )
            static_modes = 0
            pencil_scale = PencilScale.from_matrices(k, m)
            gauss = a[p.shape[1] :, : p.shape[1]] if system.vector else None
            gauss_scale = sparse_norm(gauss) if system.vector else 0.0
            accepted_vectors = []
            accepted = 0
            residual_limit = max(1e-7, 30 * tolerance)
            for index in np.argsort(abs(values - 1 - target_value)):
                value = values[index] - 1
                v = vectors[: p.shape[1], index].copy()
                record = dict(polarization=pol, eigenvalue=complex(value))
                norm = np.linalg.norm(v)
                if not np.isfinite(value) or not np.isfinite(norm) or norm < 1e-10:
                    rejected.append(dict(record, reason="invalid eigenpair"))
                    continue
                v /= norm
                if gamma and abs(value) < 1e-10:
                    if not self.periodic_axes:
                        continue
                    # At the fully periodic 3D origin, the propagating limit
                    # has two transverse branches and a static longitudinal field.
                    if len(self.periodic_axes) == 3 and static_modes >= 2:
                        continue
                    value = 0j
                # Recover a mass-orthogonal basis within each repeated lossless
                # eigenspace. Never rotate lossy or PML modes in this metric.
                if lossless:
                    for prior, vector, mass_vector in accepted_vectors:
                        if abs(prior - value) <= 1e-10 * max(1.0, abs(value)):
                            v -= vector * np.vdot(mass_vector, v)
                    if np.linalg.norm(v) < 1e-8:
                        rejected.append(dict(record, reason="dependent eigenvector"))
                        continue
                kv, mv = k @ v, m @ v
                norm = np.linalg.norm(v)
                diagnostics = pencil_scale.residuals(kv, mv, value, norm)
                if lossless:
                    mass = float(np.vdot(v, mv).real)
                    if mass <= 0 or not np.isfinite(mass):
                        rejected.append(dict(record, reason="nonpositive field mass"))
                        continue
                    # A Rayleigh refinement must not turn a mismatched higher
                    # eigenvector into a plausible substitute for this branch.
                    near_zero = abs(value) < 1e-2 and (value != 0 or not gamma)
                    if near_zero and diagnostics["residual"] <= residual_limit:
                        value = system.lossless_rayleigh(p @ v, mass)
                        diagnostics = pencil_scale.residuals(kv, mv, value, norm)
                residual = diagnostics["residual"]
                if gauss_scale:
                    diagnostics["gauss_residual"] = float(
                        np.linalg.norm(gauss @ v) / (gauss_scale * norm)
                    )
                if not (
                    residual <= residual_limit
                    and diagnostics.get("gauss_residual", 0.0) <= residual_limit
                ):
                    rejected.append(dict(record, reason="physical residual", **diagnostics))
                    continue
                frequency = complex(scale * np.sqrt(complex(value)))
                if lossless:
                    if abs(frequency.imag) > max(1.0, frequency.real) * 1e-7:
                        rejected.append(dict(record, reason="nonreal lossless frequency"))
                        continue
                    frequency = complex(frequency.real)
                    accepted_vectors.append((value, v / np.sqrt(mass), mv / np.sqrt(mass)))
                if value == 0:
                    static_modes += 1
                fields, fraction = system.fields(p @ v, frequency)
                mode = EigenfrequencyMode(frequency, pol, residual, fields, fraction)
                modes.append((mode, diagnostics))
                accepted += 1
                if accepted >= count and not self._profiles and target is None:
                    break
        modes.sort(key=lambda pair: abs(pair[0].frequency - (target or 0)))
        if lossless and len(modes) >= count:
            # A valid higher mode cannot establish that the requested branch
            # was recovered. Retry via the refinement budget or fail explicitly.
            limit = abs(modes[count - 1][0].frequency - (target or 0))
            for item in rejected:
                raw = scale * np.sqrt(item["eigenvalue"])
                if np.isfinite(raw) and abs(raw - (target or 0)) < limit * (1 - 1e-8):
                    raise _InsufficientModes(
                        f"Unresolved {item['polarization']} branch near {raw:.8g} Hz "
                        f"({item['reason']}). Refine the mesh or adjust the target."
                    )
        return modes, method, rejected

    def _check_pml(self, modes, other, tolerance, system):
        # Pair resonances by frequency and polarization. Keep only poles whose
        # oscillation AND decay rate survive a change of complex stretch.
        if not modes or not other:
            return []
        old = np.array([mode.frequency for mode in modes])
        new = np.array([mode.frequency for mode in other])
        scale = np.maximum(abs(old), 1.0)
        cost = abs(old[:, None] - new) / scale[:, None]
        for row, mode in enumerate(modes):
            for column, candidate in enumerate(other):
                if mode.polarization != candidate.polarization:
                    cost[row, column] = 1e20
        physical = ~system.in_pml[:, 0]
        weights = system.basis.dx.sum(axis=1)
        first = weighted_field_samples(modes, physical, weights)
        second = weighted_field_samples(other, physical, weights)
        overlaps = np.minimum(1.0, abs(first.conj().T @ second))
        rows, cols = linear_sum_assignment(cost + tolerance * (1 - overlaps))
        matched = matched_subspace_overlaps(old[rows], new[cols], first[:, rows], second[:, cols])
        stable = []
        for i, j, overlap in zip(rows, cols, matched, strict=True):
            if overlap < 0.9:
                continue
            change = new[j] - old[i]
            if cost[i, j] < tolerance and abs(change.imag) <= max(
                tolerance * abs(old[i].imag), 1e-12 * scale[i]
            ):
                stable.append(replace(modes[i], pml_frequency_change=change))
        return stable

    def _solve_once(self, phases, count, target, tol, selected, check_pml, ptol):
        pairs, method, rejected = self._solve_modes(phases, target, count, tol, selected, 1.0)
        modes = [mode for mode, _ in pairs]
        diagnostics = [report for _, report in pairs]
        if self._profiles and check_pml:
            alternate, _, _ = self._solve_modes(phases, target, count, tol, selected, 1.35)
            other = [mode for mode, _ in alternate]
            system = self._system(self._polarizations[0], target, 1.0)
            modes = self._check_pml(modes, other, ptol, system)
            by_field = {id(mode.fields): report for mode, report in pairs}
            diagnostics = [by_field[id(mode.fields)] for mode in modes]
        if len(modes) < count:
            raise _InsufficientModes(
                f"Found {len(modes)} accepted modes of {count} requested. "
                "Refine the mesh, adjust the target, or check the PML convergence."
            )
        profiles = self._system(self._polarizations[0], target, 1.0).profiles
        info = dict(
            pml_profiles={
                side: dict(thickness=p.thickness, order=p.order, sigma_max=p.sigma_max)
                for side, p in profiles.items()
            },
            method=method,
            backend=str(selected),
            mode_diagnostics=tuple(diagnostics[:count]),
            rejected_candidates=tuple(rejected),
            residual_tolerance=max(1e-7, 30 * tol),
            mesh_settings=dict(self._mesh_settings),
            effective_max_element_size=self.mesh_data.info.requested_maximum_edge,
            element_order=self.mesh_data.info.element_order,
            geometry_order=self.mesh_data.info.geometry_order,
            quadrature_order=self._system(self._polarizations[0], target, 1.0).quadrature_order,
            periodic_axes=self.periodic_axes,
            target_frequency=target,
            pml_checked=bool(self._profiles and check_pml),
        )
        return EigenfrequencyModes(
            tuple(modes[:count]), self._snapshot, tuple(phases / (2 * np.pi)), info
        )

    def _run(
        self,
        phases,
        *,
        sweep,
        num_modes,
        target_frequency,
        backend,
        eigensolver_tolerance,
        check_pml,
        pml_tolerance,
        max_refinements,
        adaptive_tolerance,
        refinement_policy="first",
    ):
        count = positive_integer(num_modes, "num_modes")
        target = (
            None
            if target_frequency is None
            else positive_real(target_frequency, "target_frequency")
        )
        tol = positive_real(eigensolver_tolerance, "eigensolver_tolerance")
        ptol = positive_real(pml_tolerance, "pml_tolerance")
        budget = positive_integer(max_refinements, "max_refinements", 0)
        convergence = positive_real(adaptive_tolerance, "adaptive_tolerance")
        if not isinstance(check_pml, bool):
            raise ConfigurationError("check_pml must be a boolean.")
        if refinement_policy not in ("first", "all"):
            raise ConfigurationError("refinement_policy must be 'first' or 'all'.")
        if self._automatic_sides and target is None:
            raise ConfigurationError("Automatic PML strength requires target_frequency in Hz.")
        if self.mesh_data is None:
            self.mesh(**self._mesh_settings)

        def solve_point(phase):
            started = perf_counter()
            system = self._system(self._polarizations[0], target, 1.0)
            plan = eigen_plan(
                backend,
                dofs=system.basis.N,
                dimension=len(self._physical_axes),
                modes=count + 5,
                nnz=system.k.nnz + system.m.nnz,
            )
            case = self._solve_once(phase, count, target, tol, plan.backend, check_pml, ptol)
            return replace(
                case,
                solve_info=dict(
                    case.solve_info,
                    requested_backend=str(backend), **plan.diagnostics(),
                    ndofs=system.basis.N,
                    solve_seconds=perf_counter() - started,
                ),
            )

        first_only = sweep and refinement_policy == "first"
        if first_only:
            budget = min(budget, 1)
        previous = None
        for step in range(budget + 1):
            if step:
                info = self.mesh_data.info
                self._discretize(info.requested_maximum_edge / 2, info.element_order, info.geometry_order)
            samples = phases[:1] if first_only and step < budget else phases
            cases = []
            try:
                with tqdm(
                    total=len(samples), desc="Bloch sweep", unit="kpt", disable=not sweep
                ) as bar:
                    for phase in samples:
                        bar.set_postfix_str(f"k={_format_kpoint(phase)}")
                        cases.append(solve_point(phase))
                        bar.update()
            except _InsufficientModes as exc:
                if step == budget:
                    raise
                tqdm.write(
                    f"{type(self).__name__}  refining mesh after insufficient modes: {exc}",
                    file=sys.stderr,
                )
                previous = None
                continue
            if previous is not None:
                match = mesh_match(previous[0].mesh_data, cases[0].mesh_data)
            for index, case in enumerate(cases):
                report = dict(mesh_converged=None)
                if previous is not None and index < len(previous):
                    report = frequency_changes(previous[index], case, match, convergence)
                reason = "fixed_mesh" if not budget else "refinement_limit"
                if report["mesh_converged"]:
                    reason = "converged"
                elif first_only and index:
                    reason = "shared_mesh"
                cases[index] = replace(
                    case,
                    solve_info=dict(
                        case.solve_info,
                        mesh_refinements=step,
                        refinement_policy=refinement_policy if sweep else "single",
                        max_refinements=budget,
                        adaptive_tolerance=convergence,
                        stopping_reason=reason,
                        **report,
                    ),
                )
            converged = all(
                case.solve_info["mesh_converged"] for case in (cases[:1] if first_only else cases)
            )
            if budget:
                status = (
                    "converged"
                    if converged
                    else "refinement limit reached"
                    if step == budget
                    else "refining mesh"
                )
                tqdm.write(
                    f"{type(self).__name__}  refinement {step}/{budget}  "
                    f"frequency_tolerance={convergence:g}  {status}",
                    file=sys.stderr,
                )
            if converged or step == budget:
                return tuple(cases)
            previous = cases

    def solve(
        self,
        *,
        num_modes=4,
        target_frequency=None,
        kpoint=None,
        phase_rad=None,
        backend="auto",
        eigensolver_tolerance=1e-9,
        check_pml=True,
        pml_tolerance=0.05,
        max_refinements=0,
        adaptive_tolerance=0.02,
        tracking: bool | ModeTracking=False,
        reference=None,
    ):
        """Solve for physical complex frequencies in Hz at one Bloch phase."""
        phases = self._phases(kpoint, phase_rad)
        config = resolve_tracking(tracking,reference)
        (case,) = self._run(
            (phases,),
            sweep=False,
            num_modes=num_modes,
            target_frequency=target_frequency,
            backend=backend,
            eigensolver_tolerance=eigensolver_tolerance,
            check_pml=check_pml,
            pml_tolerance=pml_tolerance,
            max_refinements=max_refinements,
            adaptive_tolerance=adaptive_tolerance,
        )
        self.result = track_cases(self, [case], config, reference)[0] if config else case
        for i, mode in enumerate(self.result):
            tqdm.write(
                f"mode={i}  polarization={mode.polarization}  frequency={mode.frequency:.8g} Hz  "
                f"Q={mode.quality_factor:.6g}  residual={mode.residual:.3g}",
                file=sys.stderr,
            )
        return self.result

    def sweep(
        self,
        *,
        kpoints,
        num_modes=4,
        target_frequency=None,
        backend="auto",
        eigensolver_tolerance=1e-9,
        check_pml=True,
        pml_tolerance=0.05,
        max_refinements=0,
        adaptive_tolerance=0.02,
        refinement_policy="first",
        tracking: bool | ModeTracking=False,
        reference=None,
    ):
        """Use a common mesh, refining once at the first point or verifying every point."""
        config = resolve_tracking(tracking,reference)
        points = real_array(kpoints, "kpoints")
        if points.ndim != 2 or points.shape[1] != len(self.periodic_axes) or not len(points):
            raise ConfigurationError(
                "kpoints must be a nonempty matrix with one column per periodic axis."
            )
        cases = self._run(
            2 * np.pi * points,
            sweep=True,
            refinement_policy=refinement_policy,
            num_modes=num_modes,
            target_frequency=target_frequency,
            backend=backend,
            eigensolver_tolerance=eigensolver_tolerance,
            check_pml=check_pml,
            pml_tolerance=pml_tolerance,
            max_refinements=max_refinements,
            adaptive_tolerance=adaptive_tolerance,
        )
        if config is not None:
            cases = track_cases(self, cases, config, reference)
        self.result = EigenfrequencySweep(cases, self._lossless() and target_frequency is None)
        frequencies = self.result.frequencies.real
        tqdm.write(
            f"{type(self).__name__}  wavevectors={len(cases)}  modes_per_wavevector={len(cases[0])}  "
            f"method={cases[0].solve_info['method']}  "
            f"real_frequency_range=[{frequencies.min():.8g}, {frequencies.max():.8g}] Hz",
            file=sys.stderr,
        )
        return self.result


class EigenfrequencySolver2D(_EigenfrequencySolver, PeriodicScene2D):
    """Scalar Ey (TE) and Hy (TM) eigenfrequencies in the x-z plane."""

    def __init__(
        self,
        *,
        x_range,
        z_range,
        periodic_axes=(),
        polarization="both",
        background_material=materials.vacuum,
        boundary=materials.PEC,
    ):
        pol = str(polarization).upper()
        if pol not in ("TE", "TM", "BOTH"):
            raise ConfigurationError("polarization must be TE, TM or both.")
        self._polarizations = ("TE", "TM") if pol == "BOTH" else (pol,)
        medium = DiagonalMaterial(*materials.bulk_values(background_material))
        geometry = GeometryModel2D(x_range, z_range, medium)
        self._initialize(geometry, background_material, boundary, periodic_axes)


class EigenfrequencySolver3D(_EigenfrequencySolver, PeriodicScene3D):
    """Full-vector H(curl) Maxwell eigenfrequencies on a tetrahedral mesh."""

    def __init__(
        self,
        *,
        x_range,
        y_range,
        z_range,
        periodic_axes=(),
        background_material=materials.vacuum,
        boundary=materials.PEC,
    ):
        self._polarizations = ("vector",)
        medium = DiagonalMaterial(*materials.bulk_values(background_material))
        geometry = GeometryModel3D(x_range, y_range, z_range, medium)
        self._initialize(geometry, background_material, boundary, periodic_axes)
