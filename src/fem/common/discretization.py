"""Numerical integration defaults shared by the finite-element solvers."""

from .errors import ConfigurationError
from .validation import positive_integer


# Degree five integrates quadratic mass forms and has positive simplex weights.
DEFAULT_QUADRATURE_ORDER = 5


def geometry_degree(value):
    """Normalize Q1, Q2 and Q3 labels to the polynomial degree of the coordinate map."""
    if isinstance(value, str) and value.upper() in ("Q1", "Q2", "Q3"):
        return int(value[1])
    degree = positive_integer(value, "geometry_order")
    if degree > 3:
        raise ConfigurationError("geometry_order must be 1, 2 or 3 (Q1, Q2 or Q3).")
    return degree


def field_orders(element_order, quadrature_order, supported):
    element = positive_integer(element_order, "element_order")
    if element not in supported:
        raise ConfigurationError(f"Supported element_order values for this solver are {supported}.")
    quadrature = positive_integer(quadrature_order, "quadrature_order", minimum=2 * element)
    return element, quadrature
