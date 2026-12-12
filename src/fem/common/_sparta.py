"""Optional SPARTA sparse factors for ARM64 CPUs and Apple Metal."""
from contextlib import contextmanager
from functools import lru_cache
from os import getpid

import numpy as np
from scipy.sparse import csc_matrix


@contextmanager
def factorized(matrix, backend):
    import sparta

    matrix = csc_matrix(matrix)
    # SPARTA's default absolute symmetry tolerance can misclassify small
    # physical coefficients. Factor the full matrix when the entries differ.
    path = sparta.Path.LU if (matrix != matrix.T).nnz else sparta.Path.AUTO
    with sparta.analyze(matrix, path=path, force_cpu=backend == "sparta-cpu",
                        refinement_rtol=1e-10) as factor:
        factor.factorize()

        def solve(rhs):
            return factor.solve_many(rhs) if np.ndim(rhs) == 2 else factor.solve(rhs)

        yield solve


def solve_sparse(matrix, rhs, backend):
    with factorized(matrix, backend) as solve:
        return solve(rhs)


@lru_cache(maxsize=8)
def _successful_probe(backend, pid):
    rhs = np.array([2 + 3j])
    result = solve_sparse(csc_matrix(rhs.reshape(1, 1)), rhs, backend)
    if not np.allclose(result, 1.0):
        raise RuntimeError("SPARTA returned an incorrect readiness solution.")


def is_available(backend):
    try:
        _successful_probe(backend, getpid())
        return True
    except Exception:
        return False
