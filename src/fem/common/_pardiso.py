"""Bind oneMKL PARDISO from the optional PyPardiso runtime."""

from contextlib import contextmanager
import ctypes as ct
from fnmatch import fnmatch
from functools import cache
from importlib.metadata import distribution
import os
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from .errors import SolverError


def _library_path():
    distribution("pypardiso")
    if override := os.environ.get("PYPARDISO_MKL_RT"):
        return Path(override).resolve()
    mkl = distribution("mkl")
    pattern = "mkl_rt*.dll" if os.name == "nt" else "libmkl_rt.so*"
    for entry in mkl.files or ():
        if fnmatch(entry.name, pattern):
            path = Path(mkl.locate_file(entry)).resolve()
            if path.is_file():
                return path
    raise ImportError("Could not locate the oneMKL runtime installed by PyPardiso.")


@cache
def _pardiso_function():
    path = _library_path()
    dll_directory = os.add_dll_directory(str(path.parent)) if os.name == "nt" else None
    try:
        function = ct.CDLL(str(path)).pardiso_64
        integer = ct.POINTER(ct.c_int64)
        pointer = ct.c_void_p
        function.argtypes = [pointer, integer, integer, integer, integer, integer,
                             pointer, integer, integer, integer, integer, integer,
                             integer, pointer, pointer, integer]
        function.restype = None
    except (AttributeError, OSError):
        if dll_directory is not None:
            dll_directory.close()
        raise
    # MKL may load companion DLLs during the solve. Retain the directory handle.
    return function, dll_directory


class _PardisoSystem:
    def __init__(self, matrix, dtype):
        matrix = csr_matrix(matrix, dtype=dtype)
        self.size = matrix.shape[0]
        if not self.size or matrix.shape[1] != self.size:
            raise ValueError("PARDISO requires a nonempty square matrix.")
        if not matrix.has_canonical_format:
            matrix = matrix.copy()
            matrix.sum_duplicates()
        if np.any(matrix.indptr[1:] == matrix.indptr[:-1]):
            raise SolverError("MKL PARDISO received a sparse matrix with an empty row.")
        self.function, self.dll_directory = _pardiso_function()
        self.dtype = dtype
        self.handles = (ct.c_void_p * 64)()
        self.params = (ct.c_int64 * 64)()  # MKL defaults, including one-based CSR.
        self.matrix_type = 13 if dtype is np.complex128 else 11
        self.data = np.ascontiguousarray(matrix.data)
        self.rows = np.add(matrix.indptr, 1, dtype=np.int64)
        self.columns = np.add(matrix.indices, 1, dtype=np.int64)
        self.permutation = np.zeros(self.size, dtype=np.int64)
        self.started = False

    def execute(self, phase, rhs=None, solution=None, nrhs=1):
        integer, ref = ct.c_int64, ct.byref
        integer_pointer = ct.POINTER(integer)
        error = integer()
        self.started = phase != -1
        self.function(self.handles, ref(integer(1)), ref(integer(1)),
                      ref(integer(self.matrix_type)), ref(integer(phase)), ref(integer(self.size)),
                      self.data.ctypes.data, self.rows.ctypes.data_as(integer_pointer),
                      self.columns.ctypes.data_as(integer_pointer),
                      self.permutation.ctypes.data_as(integer_pointer), ref(integer(nrhs)),
                      self.params, ref(integer(0)), rhs, solution, ref(error))
        return error.value

    def solve(self, rhs, phase=33):
        if phase == 33 and not self.started:
            raise SolverError("The MKL PARDISO factorization has been released.")
        rhs = np.asarray(rhs)
        if rhs.ndim not in (1, 2) or rhs.shape[0] != self.size or not rhs.size:
            raise ValueError("PARDISO requires a vector or a matrix of right-hand-side columns.")
        if self.dtype is np.float64 and np.iscomplexobj(rhs):
            raise ValueError("A real PARDISO factorization requires real right-hand sides.")
        rhs = np.asfortranarray(rhs, dtype=self.dtype)
        solution = np.empty_like(rhs)
        status = self.execute(phase, rhs.ctypes.data, solution.ctypes.data,
                              rhs.shape[1] if rhs.ndim == 2 else 1)
        if status:
            raise SolverError(f"MKL PARDISO sparse solve failed with error {status}.")
        return solution


@contextmanager
def _system(matrix, dtype):
    system = _PardisoSystem(matrix, dtype)
    try:
        yield system
    except BaseException:
        if system.started:
            system.execute(-1)
        raise
    else:
        if system.started:
            status = system.execute(-1)
            if status:
                raise SolverError(f"MKL PARDISO could not release its factorization (error {status}).")


def solve_sparse(matrix, rhs):
    """Factor and solve a real or complex system with one or more RHS columns."""
    dtype = np.complex128 if np.iscomplexobj(matrix) or np.iscomplexobj(rhs) else np.float64
    with _system(matrix, dtype) as system:
        return system.solve(rhs, phase=13)


@contextmanager
def factorized(matrix):
    """Yield a solve function backed by one reusable sparse factorization."""
    dtype = np.complex128 if np.iscomplexobj(matrix) else np.float64
    with _system(matrix, dtype) as system:
        status = system.execute(12)
        if status:
            raise SolverError(f"MKL PARDISO factorization failed with error {status}.")
        yield system.solve


@cache
def _successful_probe(pid):
    result = solve_sparse(csr_matrix([[2 + 3j]]), np.array([2 + 3j]))
    if not np.allclose(result, 1.0):
        raise SolverError("PARDISO returned an incorrect readiness solution.")


def is_available():
    """Check that the optional runtime can solve a complex system."""
    try:
        _successful_probe(os.getpid())
        return True
    except (ImportError, AttributeError, OSError, SolverError):
        return False
