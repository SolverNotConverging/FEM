"""Surface-impedance utilities for FEM boundary facets."""

from __future__ import annotations

import numpy as np

from .exceptions import ConfigurationError


def validate_surface_impedance(value: complex | float) -> complex:
    if isinstance(value, (bool, np.bool_, str, bytes)) or not np.isscalar(value):
        raise ConfigurationError("surface impedance must be a scalar in ohms.")
    try:
        impedance = complex(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ConfigurationError("surface impedance must be a scalar in ohms.") from exc
    if not np.isfinite(impedance) or impedance == 0.0:
        raise ConfigurationError("surface impedance must be finite and nonzero.")
    if impedance.real < 0.0:
        raise ConfigurationError("passive surface impedance must have a nonnegative real part.")
    return impedance


__all__ = ["validate_surface_impedance"]
