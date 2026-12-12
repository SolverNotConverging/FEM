"""Residuals of the unshifted physical pencil, including near null spaces."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse.linalg import norm as sparse_norm


@dataclass(frozen=True, slots=True)
class PencilScale:
    """Frobenius norms shared by all candidates of A v = lambda B v."""

    a: float
    b: float

    @classmethod
    def from_matrices(cls, a, b):
        return cls(float(sparse_norm(a)), float(sparse_norm(b)))

    def residuals(self, av, bv, value, vector_norm):
        """Return the screened residual, raw action ratio and normwise backward error.

        At a null space both actions vanish. Dividing by them amplifies assembly
        and matvec roundoff without bound. Floor the denominator at sqrt(eps)
        times the operator scale. For a default relative tolerance of 1e-7 this
        permits about seven machine epsilons of normwise error near zero.
        """
        norm = np.linalg.norm
        error = float(norm(av - value * bv))
        action = float(norm(av) + abs(value) * norm(bv))
        scale = float((self.a + abs(value) * self.b) * vector_norm)
        if not np.isfinite([error, action, scale]).all() or scale == 0:
            return dict(residual=np.inf, action_residual=np.inf, backward_error=np.inf)
        return dict(
            residual=error / max(action, np.sqrt(np.finfo(float).eps) * scale),
            action_residual=error / action if action else 0.0,
            backward_error=error / scale,
        )
