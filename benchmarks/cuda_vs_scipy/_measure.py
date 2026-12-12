"""Synchronized instrumentation for the sequential paired benchmark only."""
from contextlib import ExitStack, contextmanager
import ctypes as ct
import importlib
import sys
from time import perf_counter
from unittest.mock import patch

import cupy as cp
import numpy as np


def process_peak_bytes():
    """Peak resident memory for this process since startup, including earlier cases."""
    if sys.platform == "win32":
        class Counters(ct.Structure):
            _fields_ = [
                ("cb", ct.c_ulong), ("faults", ct.c_ulong),
                ("peak", ct.c_size_t), ("remaining", ct.c_size_t * 7),
            ]

        counters = Counters()
        if ct.windll.psapi.GetProcessMemoryInfo(
            ct.c_void_p(-1), ct.byref(counters), ct.sizeof(counters)
        ):
            return counters.peak
        return None
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def device_bytes():
    free, total = cp.cuda.runtime.memGetInfo()
    return total - free


@contextmanager
def instrument(config, backend):
    """Observe stage boundaries in a single public solve without reusing factors."""
    gpu = backend == "gpu"
    fem = config["package"] == "FEM"
    family = config["family"]
    stages = dict(eigen_seconds=0., process_peak_start_bytes=process_peak_bytes())
    if fem:
        stages.update(factor_seconds=0., iteration_seconds=0., prepare_seconds=0.)
    if gpu:
        used = device_bytes()
        stages.update(device_start_bytes=used, sampled_peak_device_bytes=used,
                      upload_seconds=0., download_seconds=0., upload_bytes=0, download_bytes=0)

    def synchronize():
        if gpu:
            cp.cuda.get_current_stream().synchronize()

    @contextmanager
    def timed(stage):
        synchronize()
        start = perf_counter()
        yield
        synchronize()
        stages[stage] += perf_counter() - start
        if gpu:
            stages["sampled_peak_device_bytes"] = max(stages["sampled_peak_device_bytes"], device_bytes())

    with ExitStack() as stack:
        def observe(owner, attribute, stage):
            original = getattr(owner, attribute)

            def call(*args, **kwargs):
                with timed(stage):
                    result = original(*args, **kwargs)
                if not fem:
                    a = args[0]
                    stages.update(dofs=a.shape[0], eigen_dimension=a.shape[0], nnz=a.nnz,
                                  candidates=kwargs["k"], ncv=kwargs.get("ncv"))
                return result

            stack.enter_context(patch.object(owner, attribute, call))

        def observe_transfer(attribute, source_type, direction):
            original = getattr(cp, attribute)

            def transfer(*args, **kwargs):
                if not args or not isinstance(args[0], source_type):
                    return original(*args, **kwargs)
                synchronize()
                start = perf_counter()
                result = original(*args, **kwargs)
                synchronize()
                stages[direction + "_seconds"] += perf_counter() - start
                stages[direction + "_bytes"] += result.nbytes
                return result

            stack.enter_context(patch.object(cp, attribute, transfer))

        if not fem:
            observe(importlib.import_module("fdfd.core.eigs"), "solve", "eigen_seconds")
        else:
            from fem.common import linalg
            if gpu:
                from fem.common._cudss import CudssFactor
                observe(CudssFactor, "__init__", "factor_seconds")
            else:
                observe(linalg, "splu", "factor_seconds")

            if family == "waveguide_2d":
                from fem.waveguide import assembly, solver_2d
                observe(solver_2d, "solve_qep_candidates", "eigen_seconds")
                observe(linalg if gpu else assembly, "_iterate" if gpu else "eigs", "iteration_seconds")
            elif gpu and family == "periodic_3d":
                from fem.periodic import _gpu_resident as resident
                observe(resident.ResidentSystem3D, "__init__", "prepare_seconds")
                observe(resident, "iterate_device", "iteration_seconds")
                original = resident.quadratic_operator

                @contextmanager
                def operator(*args, **kwargs):
                    with timed("eigen_seconds"), original(*args, **kwargs) as op:
                        yield op

                stack.enter_context(patch.object(resident, "quadratic_operator", operator))
            else:
                observe(linalg, "quadratic_eigenpairs", "eigen_seconds")
                observe(linalg, "_iterate", "iteration_seconds")

        if gpu:
            # Timings overlap enclosing stages. Only explicit array transfers
            # through these APIs are measured, including conversion costs.
            observe_transfer("array", np.ndarray, "upload")
            observe_transfer("asarray", np.ndarray, "upload")
            observe_transfer("asnumpy", cp.ndarray, "download")
        synchronize()
        started = perf_counter()
        yield stages
        synchronize()
        stages["public_seconds"] = perf_counter() - started

    stages["process_peak_bytes"] = process_peak_bytes()
    if gpu:
        stages["sampled_peak_device_bytes"] = max(stages["sampled_peak_device_bytes"], device_bytes())
    if fem:
        if min(stages["factor_seconds"], stages["iteration_seconds"]) <= 0:
            raise RuntimeError("Expected a fresh sparse factorization and iteration on every FEM solve")
        stages["recovery_and_control_seconds"] = (
            stages["public_seconds"] - stages["eigen_seconds"] - stages["prepare_seconds"]
        )
