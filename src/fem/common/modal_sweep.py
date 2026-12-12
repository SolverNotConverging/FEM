"""Frequency sweeps of guided and Bloch modes on one physical mesh."""
from copy import copy
from dataclasses import replace
from typing import Literal

import numpy as np

from fem.adaptivity.marking import RFAdaptivityMixin
from ._mesh_sizing import mesh_preset, preset_density, refined_size_targets
from .constants import C_0
from .contracts import ElectromagneticSolverMixin
from .errors import ConfigurationError
from .progress import adaptation_samples, frequency_steps
from .pml import PMLSpec
from .validation import positive_real, real_array
from fem.tracking.api import ModeSelection, ModeTracking, resolve_tracking


class ModalSolverMixin(RFAdaptivityMixin, ElectromagneticSolverMixin):
    _mode_weights = None
    _pml_strength_step = 0

    def add_pml(self, *, thickness: float | Literal["auto"] = "auto", order: int = 3,
                sigma_max: float | Literal["auto"] | None = None, direction: str = "all",
                target_reflection: float = 1e-4, neff_relative_tolerance: float = .01,
                neff_absolute_tolerance: float = 1e-5, max_pml_checks: int = 3) -> PMLSpec:
        """Add a transverse PML. Automatic strength checks matched complex effective indices at solve time."""
        if sigma_max is None:
            sigma_max = "auto" if isinstance(thickness, str) and thickness == "auto" else 5.
        if not (isinstance(sigma_max, str) and sigma_max == "auto"):
            return super().add_pml(thickness=thickness, order=order, sigma_max=sigma_max, direction=direction)
        from ._modal_pml import automatic_profile
        spec = automatic_profile(self, thickness, order, self._pml_direction(direction), target_reflection,
                                 neff_relative_tolerance, neff_absolute_tolerance, max_pml_checks)
        return self._add_pml_spec(spec)

    def _material_geometry(self, strength_step=None):
        from ._modal_pml import material_geometry
        return material_geometry(self, strength_step)

    def _solve_modal_mesh(self, **options):
        from ._modal_pml import checked_solve
        return checked_solve(self, options)

    def _solve_modes(self, runner, options, adaptation, *, frequency, tracking, reference, selection,
                     periodic_dimension=None):
        """Solve at an optional new frequency without changing the owner's discretization."""
        from fem.tracking.sweep import track_cases, report_native, sync_reference
        full_vector = hasattr(self, "_mode_reference")
        config = resolve_tracking(tracking, reference, waveguide=full_vector)
        frequency = self.frequency if frequency is None else positive_real(frequency, "frequency")
        owner = self if frequency == self.frequency else self._frequency_case(frequency)
        if reference is not None and owner is self:
            owner = copy(self)
            owner._gpu_resident_session = owner._gpu_resident_estimate = None
        if full_vector and reference is not None:
            owner._mode_reference = None
        if full_vector and config is not None:
            order = owner.mesh_data.info.element_order if owner.mesh_data is not None else 2
            options.update(track_modes=True, symmetry=config.symmetry,
                           degeneracy_tolerance=config.gap(order),
                           estimate_mesh_gap=config.degeneracy_tolerance == "auto",
                           overlap_threshold=config.overlap_threshold,
                           symmetry_tolerance=config.symmetry_tolerance,
                           phase_alignment=config.phase_alignment)
        options["selection"] = selection
        prefix = (owner,) if periodic_dimension is None else (owner, periodic_dimension)
        result = owner._finish_result(runner(*prefix, (), options, *adaptation))
        if config is not None:
            if full_vector and reference is None:
                result = report_native(owner,result)
            else:
                result, = track_cases(owner, [result], config, reference)
                if full_vector:
                    sync_reference(owner, result)
        if owner is not self and frequency == self.frequency:
            self._publish_solution(owner)
        if frequency == self.frequency:
            self.modes = result
        self._result = result
        return result

    def configure_mode_refinement(self, weights=None):
        """Set relative error weights in returned mode order. Zero excludes a mode from adaptation."""
        if weights is None:
            self._mode_weights = None
            return
        values = real_array(weights, "weights")
        if values.ndim != 1 or not values.size or np.any(values < 0) or not np.any(values > 0):
            raise ConfigurationError("weights must be a nonempty vector of nonnegative values with a positive entry.")
        self._mode_weights = tuple(values / values.max())

    def _refinement_weights(self, count):
        if self._mode_weights is None:
            return (1.,) * count
        if len(self._mode_weights) != count:
            raise ConfigurationError(f"Expected one refinement weight for each of the {count} returned modes.")
        return self._mode_weights

    def _initial_mesh(self, preset, settings):
        preset = mesh_preset(preset, max_element_size=settings["max_element_size"],
                             resolution=settings.get("resolution"), wavelength_elements=settings["wavelength_elements"])
        options = dict(settings)
        dimension = len(self._physical_axes)
        if options["wavelength_elements"] is None:
            options["wavelength_elements"] = 4
        if preset is not None:
            options["preset"] = preset
            if dimension < 3:
                # The line and triangle meshers use integer wavelength divisors.
                options["wavelength_elements"] = preset_density(preset, dimension, options["element_order"])
        mesh = self._mesh_impl(**options)
        self._mesh_settings = dict(settings, preset=preset)
        self._mesh_preset = preset
        self._result = None
        return mesh

    def _frequency_case(self, frequency, *, resize=True):
        case = copy(self)
        case._gpu_resident_session = case._gpu_resident_estimate = None
        case._pml_strength_step = 0
        # Frequency is immutable for the public solver. Each working copy owns
        # its frequency-dependent operators but shares the physical mesh.
        object.__setattr__(case, "frequency", float(frequency))
        case.omega = 2 * np.pi * frequency
        case.k0 = case.omega / C_0
        case.geometry = copy(self.geometry)
        impedances = {native.name: record.material.at_frequency(frequency=frequency)
                      for record, native in self._objects.values()
                      if getattr(native, "kind", None) == "impedance"}
        case.geometry.boundaries = [
            replace(boundary, impedance=impedances[boundary.name])
            if boundary.name in impedances else boundary for boundary in self.geometry.boundaries
        ]
        if case.mesh_data is not None:
            if resize and frequency > self.frequency and getattr(self, "_mesh_preset", None) and case._resize_for_wavelength():
                return case
            case._reassemble_frequency()
        return case

    def _resize_for_wavelength(self):
        """Keep accepted local resolution and tighten only for a shorter wavelength."""
        mesh = self.mesh_data
        dim = len(self._physical_axes)
        line = dim == 1
        points = mesh.nodes
        vertices = (np.column_stack((points[:-1], points[1:]))[:, :, None]
                    if line else points[mesh.elements])
        eps, mu = self.geometry.material_at(*vertices.mean(axis=1).T)
        index = np.sqrt(np.max(np.abs(eps), axis=0) * np.max(np.abs(mu), axis=0))
        if not self._mesh_settings.get("material_aware", True):
            index = index.max() if line else 1.
        density = preset_density(self._mesh_preset, dim, mesh.info.element_order)
        target = self.wavelength / (density * np.maximum(index, 1.))
        diameter = np.maximum.reduce([np.linalg.norm(vertices[:, i] - vertices[:, j], axis=1)
                                      for i in range(dim + 1) for j in range(i)])
        if np.all(diameter <= target * (1 + 1e-12)):
            return False
        if line:
            from skfem import MeshLine
            parts = np.ceil(diameter / target - 1e-12).astype(int).clip(min=1)
            parent = np.repeat(np.arange(len(parts)), parts)
            offset = np.arange(len(parent)) - np.repeat(np.cumsum(parts) - parts, parts)
            nodes = np.append(points[parent] + offset * diameter[parent] / parts[parent], points[-1])
            widths = np.diff(nodes)
            info = replace(mesh.info, nodes=len(nodes), elements=len(widths),
                           maximum_edge=widths.max(), minimum_edge=widths.min(),
                           requested_maximum_edge=min(mesh.info.requested_maximum_edge, self.wavelength / density))
            tags = None if mesh.element_tags is None else mesh.element_tags[parent]
            self.mesh_data = replace(mesh, nodes=nodes, mesh=MeshLine(nodes), info=info, element_tags=tags)
            self._discretization_settings = dict(self._discretization_settings, resolution=None,
                                                 max_element_size=info.minimum_edge)
            self._reassemble_frequency()
        else:
            pairs = getattr(mesh, "periodic_node_pairs", ())
            if hasattr(mesh, "slave_nodes"):
                pairs = np.column_stack((mesh.slave_nodes, mesh.master_nodes))
            coords, sizes = refined_size_targets(mesh, 1., pairs)
            options = dict(self._mesh_settings, adaptive_sizes=(coords, sizes))
            options["wavelength_elements"] = density if dim < 3 else 4
            self._mesh_impl(**options)
        return True

    def _publish_solution(self, accepted):
        """Adopt an accepted discretization at this frequency, never an owner's caches."""
        from fem.adaptivity._state import DISCRETIZATION
        for field in DISCRETIZATION:
            if field in vars(accepted):
                setattr(self, field, vars(accepted)[field])
        self._gpu_resident_session = self._gpu_resident_estimate = None
        self._symmetry_cache = None

    def sweep(self, *, frequencies, max_refinements=2, adaptive_tolerance=0.05, adaptation_frequencies=None,
              tracking: bool | ModeTracking=False, reference=None, selection: ModeSelection | None=None, **solve_options):
        """Solve on the final mesh. Optional field tracking preserves native result order."""
        from fem.tracking.sweep import track_cases, sync_reference
        full_vector = hasattr(self, "_mode_reference")
        config = resolve_tracking(tracking, reference, waveguide=full_vector)
        solve_options["selection"] = selection
        if full_vector:
            solve_options["tracking"] = config or False
        fs = real_array(frequencies, "frequencies")
        if fs.ndim != 1 or not len(fs) or np.any(fs <= 0) or np.any(np.diff(fs) <= 0):
            raise ConfigurationError("Sweep frequencies must be positive and strictly increasing.")
        # The high-frequency case runs first. Publish only after every case
        # succeeds, so a later failure leaves the owner's previous solve usable.
        high = copy(self) if self.frequency == fs[-1] else self._frequency_case(fs[-1])
        high._gpu_resident_session = high._gpu_resident_estimate = None
        high._symmetry_cache = None
        if full_vector and reference is not None:
            high._mode_reference = None
        from fem.adaptivity.policy import validate_controls
        remaining, _ = validate_controls(max_refinements, adaptive_tolerance, ConfigurationError)
        samples = adaptation_samples(fs, adaptation_frequencies)
        adapted = []
        for index, frequency in enumerate(samples[:-1]):
            if remaining < 2:
                break
            budget = max(1, remaining // (len(samples) - index))
            if high.mesh_data is None:
                high.mesh(**getattr(high, "_mesh_settings", {}))
            case = high._frequency_case(frequency, resize=False)
            preliminary = case.solve(max_refinements=budget, adaptive_tolerance=adaptive_tolerance, **solve_options)
            remaining -= len(preliminary.solve_info["adaptive_history"]) - 1
            high = case._frequency_case(fs[-1], resize=False)
            adapted.append(float(frequency))
        adapted.append(float(fs[-1]))
        results = []
        for frequency in frequency_steps(fs):
            if frequency == high.frequency:
                last = high.solve(max_refinements=remaining, adaptive_tolerance=adaptive_tolerance,
                                  **solve_options)
            else:
                case = high._frequency_case(frequency)
                modes = case.solve(max_refinements=0, adaptive_tolerance=adaptive_tolerance, **solve_options)
                results.append(case._finish_result(replace(modes, metadata={
                    **modes.metadata, "mesh_adaptation_frequency": high.frequency, "mesh_adaptation_frequencies": adapted,
                })))
        results.append(high._finish_result(replace(last, metadata={
            **last.metadata, "mesh_adaptation_frequency": high.frequency, "mesh_adaptation_frequencies": adapted,
        })))
        if config is not None:
            results = track_cases(high, results, config, reference)
            high.modes = results[-1]
            if full_vector:
                sync_reference(high, results[-1])
        from fem.periodic.results import PeriodicModeSet
        if isinstance(last, PeriodicModeSet):
            from fem.periodic.result_api import PeriodicSweepResult
            sweep = PeriodicSweepResult.from_results(results)
        else:
            from fem.waveguide.result_api import WaveguideSweepResult
            sweep = WaveguideSweepResult(results)
        if self.frequency == high.frequency:
            self._publish_solution(high)
        self._result = sweep
        return sweep
