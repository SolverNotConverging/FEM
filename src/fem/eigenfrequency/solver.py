"""Fixed-Bloch-phase Maxwell eigenfrequencies for rectangular cells."""

from dataclasses import replace
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse.linalg import norm as sparse_norm
from tqdm.auto import tqdm

from fem.common import materials
from fem.common._modal_pml import matched_subspace_overlaps, weighted_field_samples
from fem.common.constants import C_0
from fem.common.contracts import mesh_snapshot
from fem.common.diagonal import DiagonalMaterial
from fem.common.errors import ConfigurationError, NoResultError, SolverError
from fem.common.linalg import generalized_eigenpairs, resolve_eigen_backend
from fem.common.pml import PMLSpec
from fem.common.progress import report_system
from fem.common.validation import finite_real, positive_integer, positive_real, real_array
from fem.periodic.geometry import GeometryModel2D, GeometryModel3D
from fem.periodic.meshing_2d import discretize_periodic_2d
from fem.periodic.meshing_3d import discretize_3d
from fem.periodic.scene import PeriodicScene2D, PeriodicScene3D
from ._assembly import MaxwellSystem
from ._constraints import seam_nodes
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

    def mesh(self, *, max_element_size=None, element_order=1):
        order = positive_integer(element_order, "element_order")
        if order not in (1, 2):
            raise ConfigurationError("element_order must be 1 or 2.")
        size = (
            self._length / 8
            if max_element_size is None
            else positive_real(max_element_size, "max_element_size")
        )
        for profile in self._profiles.values():
            size = min(size, profile.thickness / 4)
        discretize = discretize_periodic_2d if len(self._physical_axes) == 2 else discretize_3d
        data = discretize(
            self.geometry,
            max_element_size=size,
            element_order=order,
            periodic_axes=self._axis_indices,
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
            static_modes = 0
            accepted = 0
            for index in np.argsort(abs(values - 1 - target_value)):
                value = values[index] - 1
                v = vectors[: p.shape[1], index]
                if np.linalg.norm(v) < 1e-10:
                    continue
                kv, mv = k @ v, m @ v
                residual_scale = np.linalg.norm(kv) + abs(value) * np.linalg.norm(mv)
                if gamma and abs(value) < 1e-10:
                    if not self.periodic_axes:
                        continue
                    # At the fully periodic 3D origin, the propagating limit
                    # has two transverse branches and a static longitudinal field.
                    if len(self.periodic_axes) == 3 and static_modes >= 2:
                        continue
                    static_modes += 1
                    value = 0j
                    residual_scale = sparse_norm(k) * np.linalg.norm(v)
                residual = np.linalg.norm(kv - value * mv) / max(
                    residual_scale, np.finfo(float).tiny
                )
                if residual > max(1e-7, 30 * tolerance):
                    continue
                frequency = complex(scale * np.sqrt(complex(value)))
                if lossless:
                    if abs(frequency.imag) > max(1.0, frequency.real) * 1e-7:
                        continue
                    frequency = complex(frequency.real)
                fields, fraction = system.fields(p @ v, frequency)
                modes.append(EigenfrequencyMode(frequency, pol, residual, fields, fraction))
                accepted += 1
                if accepted >= count and not self._profiles and target is None:
                    break
        modes.sort(key=lambda mode: abs(mode.frequency - (target or 0)))
        return modes, method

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
        modes, method = self._solve_modes(phases, target, count, tol, selected, 1.0)
        if self._profiles and check_pml:
            other, _ = self._solve_modes(phases, target, count, tol, selected, 1.35)
            system = self._system(self._polarizations[0], target, 1.0)
            modes = self._check_pml(modes, other, ptol, system)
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
        if self._automatic_sides and target is None:
            raise ConfigurationError("Automatic PML strength requires target_frequency in Hz.")
        selected = resolve_eigen_backend(backend)
        if self.mesh_data is None:
            self.mesh()

        def solve_point(phase):
            return self._solve_once(phase, count, target, tol, selected, check_pml, ptol)

        if not sweep:
            return (self._refine_at(phases[0], solve_point, budget, convergence),)

        cases = []
        with tqdm(total=len(phases), desc="Bloch sweep", unit="kpt") as bar:
            bar.set_postfix_str(f"k={_format_kpoint(phases[0])}")
            first = self._refine_at(phases[0], solve_point, min(budget, 1), convergence)
            cases.append(first)
            bar.update()
            for phase in phases[1:]:
                bar.set_postfix_str(f"k={_format_kpoint(phase)}")
                case = solve_point(phase)
                case.solve_info.update(
                    mesh_refinements=first.solve_info["mesh_refinements"], mesh_converged=None
                )
                cases.append(case)
                bar.update()
        return tuple(cases)

    def _refine_at(self, phase, solve_point, budget, tolerance):
        previous = None
        for step in range(budget + 1):
            if step:
                info = self.mesh_data.info
                self.mesh(
                    max_element_size=info.requested_maximum_edge / 2,
                    element_order=info.element_order,
                )
            try:
                case = solve_point(phase)
            except _InsufficientModes as exc:
                if step == budget:
                    raise
                tqdm.write(
                    f"{type(self).__name__}  refining mesh after insufficient modes: {exc}",
                    file=sys.stderr,
                )
                previous = None
                continue
            converged = (
                self._frequencies_converged(previous, case, tolerance)
                if previous is not None
                else None
            )
            case.solve_info.update(mesh_refinements=step, mesh_converged=converged)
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
                    f"frequency_tolerance={tolerance:g}  {status}",
                    file=sys.stderr,
                )
            if converged or step == budget:
                return case
            previous = case

    @staticmethod
    def _frequencies_converged(old, new, tolerance):
        delta = new.frequencies[None, :] - old.frequencies[:, None]
        scale = np.maximum(abs(old.frequencies), 1.0)
        cost = abs(delta) / scale[:, None]
        for i, left in enumerate(old):
            for j, right in enumerate(new):
                if left.polarization != right.polarization:
                    cost[i, j] = np.inf
        try:
            rows, cols = linear_sum_assignment(cost)
        except ValueError:
            return False
        return bool(
            np.all(cost[rows, cols] <= tolerance)
            and np.all(
                abs(delta[rows, cols].imag)
                <= np.maximum(tolerance * abs(old.frequencies.imag), 1e-12 * scale)
            )
        )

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
    ):
        """Solve for physical complex frequencies in Hz at one Bloch phase."""
        phases = self._phases(kpoint, phase_rad)
        (self.result,) = self._run(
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
    ):
        """Solve wavevectors in input order, optionally refining once at the first point."""
        points = real_array(kpoints, "kpoints")
        if points.ndim != 2 or points.shape[1] != len(self.periodic_axes) or not len(points):
            raise ConfigurationError(
                "kpoints must be a nonempty matrix with one column per periodic axis."
            )
        cases = self._run(
            2 * np.pi * points,
            sweep=True,
            num_modes=num_modes,
            target_frequency=target_frequency,
            backend=backend,
            eigensolver_tolerance=eigensolver_tolerance,
            check_pml=check_pml,
            pml_tolerance=pml_tolerance,
            max_refinements=max_refinements,
            adaptive_tolerance=adaptive_tolerance,
        )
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
