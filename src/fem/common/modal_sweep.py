"""Frequency sweeps of guided and Bloch modes on one physical mesh."""
from copy import copy
from dataclasses import replace

import numpy as np

from fem.adaptivity.marking import RFAdaptivityMixin
from ._mesh_sizing import mesh_preset, preset_density
from .constants import C_0
from .contracts import ElectromagneticSolverMixin
from .errors import ConfigurationError
from .progress import frequency_steps
from .validation import real_array


class ModalSolverMixin(RFAdaptivityMixin, ElectromagneticSolverMixin):
    _mode_weights = None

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

    def _frequency_case(self, frequency):
        case = copy(self)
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
        if frequency > self.frequency and getattr(self, "_mesh_preset", None):
            case.mesh(**self._mesh_settings)
        elif case.mesh_data is not None:
            case._reassemble_frequency()
        return case

    def sweep(self, *, frequencies, max_refinements=2, adaptive_tolerance=0.05, **solve_options):
        """Yield mode sets in increasing frequency order, adapting only at the highest frequency."""
        fs = real_array(frequencies, "frequencies")
        if fs.ndim != 1 or not len(fs) or np.any(fs <= 0) or np.any(np.diff(fs) <= 0):
            raise ConfigurationError("Sweep frequencies must be positive and strictly increasing.")
        high = self if self.frequency == fs[-1] else self._frequency_case(fs[-1])
        for frequency in frequency_steps(fs):
            if frequency == high.frequency:
                last = high.solve(max_refinements=max_refinements, adaptive_tolerance=adaptive_tolerance,
                                  **solve_options)
            else:
                case = high._frequency_case(frequency)
                modes = case.solve(max_refinements=0, adaptive_tolerance=adaptive_tolerance, **solve_options)
                yield case._finish_result(replace(modes, metadata={
                    **modes.metadata, "mesh_adaptation_frequency": high.frequency,
                }))
        yield high._finish_result(replace(last, metadata={
            **last.metadata, "mesh_adaptation_frequency": high.frequency,
        }))
