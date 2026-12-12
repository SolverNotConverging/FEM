"""Cost and capability checks for automatic solver selection."""
from dataclasses import dataclass
from functools import lru_cache, wraps
from os import getpid


@dataclass(frozen=True, slots=True)
class Workload:
    dofs: int
    dimension: int | None
    modes: int | None = None
    ncv: int | None = None
    quadratic: bool = False
    rhs: int = 1
    nnz: int | None = None

    def prefer_host(self) -> bool:
        # Conservative starting points. 3D sparse factors have appreciably more
        # fill than 2D, and multi-port direct solves amortize the setup cost.
        threshold = 4096 if self.dimension == 3 else 16384
        if self.rhs > 1:
            threshold //= min(self.rhs, 4)
        return self.dofs < threshold

    def storage_floor(self) -> int:
        """Lower bound in bytes, excluding sparse factor fill and workspaces."""
        n = self.dofs * (2 if self.quadratic else 1)
        width = self.ncv or min(n, max(80, 4 * (self.modes or 0) + 8))
        vectors = (width + 1) if self.modes else (2 * self.rhs)
        return 16 * n * vectors + 20 * (self.nnz or 0)

    def fits_device(self) -> bool:
        import cupy as cp
        free, _ = cp.cuda.runtime.memGetInfo()
        # CuPy may retain reusable device allocations between sweep cases.
        return self.storage_floor() < free + cp.get_default_memory_pool().free_bytes()


@lru_cache(maxsize=64)
def _successful_probe(fn, pid, device, runtime):
    # Exceptions are never cached. CUDA context resets can explicitly invalidate.
    return fn()


def cuda_probe(fn):
    """Cache a successful no-argument capability check for this CUDA runtime."""
    @wraps(fn)
    def probe():
        import cupy as cp
        runtime = getattr(getattr(cp, "cuda", None), "runtime", None)
        if runtime is None:
            return fn()
        return _successful_probe(fn, getpid(), runtime.getDevice(), runtime.runtimeGetVersion())
    return probe


def refresh_capabilities():
    """Forget accelerator readiness after a device reset or runtime change."""
    from . import _pardiso, _sparta

    _successful_probe.cache_clear()
    _sparta._successful_probe.cache_clear()
    _pardiso._successful_probe.cache_clear()
