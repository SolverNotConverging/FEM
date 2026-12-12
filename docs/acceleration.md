# CPU and GPU acceleration

Pass `backend` to `solve()` or `sweep()`. Choose `auto` for a workload-based
decision, or require a specific implementation for repeatable comparisons.

| Request | Selection |
|---|---|
| `auto` | CPU for dense and small systems. For larger sparse problems, try Metal on Apple Silicon or CUDA elsewhere, then the CPU preferences below. |
| `cpu` | SPARTA CPU on ARM64 or PARDISO on x86-64 if available, otherwise SciPy. |
| `scipy` | SciPy SuperLU for sparse systems, LAPACK for dense eigenproblems. |
| `pardiso` | Require the oneMKL sparse direct solver. |
| `sparta-cpu`, `sparta-metal` | Require the corresponding SPARTA factorization. |
| `cuda-hybrid` or `hybrid` | Require cuDSS. For modal solves use GPU Arnoldi and CPU Ritz extraction. |
| `cuda-resident` | Require cuDSS with on-device Ritz extraction for modal solves. |
| `gpu` | Require SPARTA Metal on Apple Silicon or resident CUDA elsewhere. |

A dense QZ request accepts `auto`, `cpu` or `scipy`. Incompatible requests
raise `ConfigurationError`. A required accelerator that fails preflight raises
`BackendCapabilityError`. Once numerical work starts, errors propagate.

## Automatic selection

The initial sparse thresholds are 4,096 free unknowns in 3D and 16,384 in
lower dimensions. For direct solves divide the threshold by the number of
right-hand sides, capped at four. Below threshold, at most 1,024 unknowns use
SciPy and larger systems use the CPU preference. These are starting values
based on local measurements. Benchmark the target problem on the target host.

Before automatic CUDA selection, FEM compares free device memory with an
estimate for the sparse entries (where available) and the basis or right-hand
sides. A complex128 Arnoldi basis alone needs `16 N (ncv + 1)` bytes with the
linearized dimension `N`. Sparse fill and work buffers can require more.
Successful PARDISO and SPARTA checks are cached per process and solver.
CUDA readiness checks also distinguish the active device and runtime.
Call `fem.refresh_capabilities()` after resetting the device.
Use `fem info` for runtime probes and `result.solve_info` for the executed method.

## Install SPARTA support

On ARM64, install the optional extra with `python -m pip install -e ".[sparta]"`.
SPARTA accelerates the main electrostatic, scattering and antenna systems.
For multiport antennas it reuses one factorization across the excitation columns.
For waveguide, periodic and eigenfrequency modes it factors the shifted matrix once per shift.
SciPy ARPACK applies the inverse repeatedly through SPARTA while the Arnoldi
basis and field processing stay on the host. Explicit dense eigensolves use SciPy.

On an Apple Silicon Mac, exercise complex radiating eigenfrequencies on both
SPARTA CPU and Metal with the opt-in hardware regression:

```sh
FEM_TEST_SPARTA=1 uv run --extra sparta pytest -q tests/eigenfrequency -k sparta
```

## Install CUDA support

CUDA requires an NVIDIA GPU, a compatible driver and a CUDA 12 or 13 runtime.
From the checkout, install the extra that matches your runtime. It includes
CuPy and the cuDSS wheel.

```sh
python -m pip install -e ".[cuda12]"  # For CUDA 13, use ".[cuda13]".
```

FEM locates the installed cuDSS wheel automatically. To select a custom
library, set `CUDSS_LIBRARY` to the path to `libcudss.so` or `cudss64_0.dll`.

## Install PARDISO support

Install the `pardiso` extra from a checkout on x86-64 Linux or Windows.

```sh
python -m pip install -e ".[pardiso]"
```

The extra installs PyPardiso and the Intel oneMKL runtime. FEM calls oneMKL
through Python's `ctypes` for real and complex sparse solves.

## Modal eigensolvers

Cavity and Bloch eigenfrequency solves use the same complex sparse shift-invert
backend for lossy bulk materials and PML. In 3D the sparse system includes the
scalar divergence constraint. Each wavevector and PML strength has its own
factorization. The method used is recorded in the mode set's `solve_info`.

On the PARDISO and SciPy paths, SciPy ARPACK runs the sparse shift-invert iteration. PARDISO factors
the shifted matrix once and reuses the factors for each solve in that iteration.
SciPy SuperLU handles the factorization when PARDISO is unavailable. Dense CPU
eigensolves use SciPy LAPACK.

Hybrid retains the large Arnoldi basis, sparse products, orthogonalization,
normalization and original-pencil residual evaluation on GPU. Each Arnoldi step
reads a norm scalar; each restart transfers the small Hessenberg matrix and
residuals to CPU and refined Ritz coefficients back to GPU. SciPy handles the
small dense eigenvalue/SVD extraction. CUDA geev/SVD is required only by explicit
`gpu`. Resident GPU iteration transfers two status bytes per cycle and exports
converged eigenpairs for family-specific processing.

These paths serve 1D and 2D waveguides and 2D and 3D periodic modes. Periodic
dense QZ uses CPU. Mesh assembly also runs on CPU. For 3D periodic modes,
both CUDA backends additionally perform physical filtering and field
reconstruction on the GPU.

Quadratic problems factor the physical-size `Q(shift)` matrix through block
elimination, including singular mass blocks. Every solve performs fresh sparse
analysis/factorization; the factor is reused within Arnoldi and restarts.
Hybrid `ncv` defaults to `min(size, max(80, 4*count + 8))`; resident GPU uses
`min(size, max(96, 6*count + 16))`. `count` includes extra physical-mode candidates.
Explicit `ncv` is respected where the public solver exposes it. GPU/hybrid
`max_iterations` counts operator applications; the default permits thirteen
cycles. CPU keeps SciPy ARPACK iteration semantics. Only converged eigenpairs
pass the independent original-pencil checks.

## Resident 3D periodic solve

For `PeriodicModeSolver3D`, both CUDA backends preserve GPU physical filters,
fields, normalization and the Maxwell residual estimator. Explicit `gpu` uses CUDA Ritz;
`cuda-hybrid` and automatic CUDA solves use CPU Ritz extraction.

```python
modes = solver.solve(backend="gpu", num_modes=2,
                     ncv=96, eigensolver_tolerance=1e-8, max_refinements=0)
```

The explicit `gpu` path uses CUDA for the nonsymmetric Ritz eigenproblem (`cuSOLVER geev`),
batched refined-vector SVDs, Arnoldi normalization/orthogonalization, polynomial
and weak-Gauss checks, duplicate/direction/PML filtering, field reconstruction
and normalization, and the volume and trace residual estimator. Large numerical
arrays remain on device throughout these operations. No norm scalar is
downloaded inside each Arnoldi step; two status bytes are read per restart cycle.
The final accepted modes/fields are downloaded to preserve the existing NumPy,
plotting and HDF5 result APIs. Metadata `gpu_execution` records iteration work,
explicit application control-download bytes, setup time and final numerical
export size. These counts exclude vendor-library internal workspace/control.

Meshing, FE trace geometry and arbitrary Python material callbacks are prepared
on CPU. Static trace data/material samples and GPU operators are cached for the
current mesh and invalidated when geometry or mesh changes. Both interior and
periodic-seam traces are processed in batches. This caching/batching also removes
CPU work, so a comparison against the original hybrid path is not a measurement
of PCIe transfer cost alone. First-solve setup and warmed repeated solves should
be reported separately. Sparse analysis/factorization is fresh for every solve.
Changing the selected CUDA device also rebuilds its cached buffers. The resident
subspace default is `min(size, max(96, 6*count + 16))`; an explicit `ncv` is
respected. CPU refinement/remeshing remains outside the device numerical solve.

cuDSS performs symbolic analysis on the host and CUDA `geev` uses pinned
host workspace. Metadata reports `gpu_resident`, `gpu_postprocessing`,
`ritz_backend`, and hybrid scalar, Hessenberg and residual downloads.

The complete-solve comparison and cached CPU control both compare validated
physical modes and include the adaptive estimate with zero refinements.
[Resident GPU benchmark](https://github.com/SolverNotConverging/Electromagnetics-FEM/blob/main/benchmarks/resident_periodic_3d/README.md) ·
[Cached CPU benchmark](https://github.com/SolverNotConverging/Electromagnetics-FEM/blob/main/benchmarks/resident_cached_cpu/README.md)

## Direct linear solves

SPARTA, cuDSS and PARDISO accelerate factorization and substitution for electrostatics,
scattering and antennas. All three reuse one factorization across antenna port
excitations. cuDSS transfers and solves the excitation matrix in one batch. Assembly and field reconstruction run on CPU, along with antenna
port modes on CUDA and angular RCS evaluation. SPARTA also handles sparse port modes and scattering trace projections.
For scattering and antennas, `result.solve_info["method"]` reports `cudss-direct`,
`sparta-metal-direct`, `sparta-cpu-direct`, `pardiso-direct`, or `scipy-direct`.
The [scattering benchmark](https://github.com/SolverNotConverging/Electromagnetics-FEM/blob/main/benchmarks/scattering_cudss/README.md) compares CPU and
GPU fields, RCS and timings on the same mesh.

## Architecture compatibility

FEM distributes Python GPU operators and CUDA kernel source in the wheel.
CuPy compiles the Arnoldi and elementwise kernels for the active device at
runtime and calls NVIDIA sparse libraries. cuDSS supplies sparse factorization and solves. The
same pure-Python wheel can therefore run on different supported NVIDIA architectures;
install the matching CuPy, CUDA toolkit and cuDSS build on each machine.

| GPU family | Compute capability | Runtime selection |
|---|---|---|
| Pascal | 6.x | CUDA 12 + `cuda12` extra + CUDA 12 cuDSS |
| Volta | 7.0 / 7.2 | CUDA 12 + `cuda12` extra + CUDA 12 cuDSS |
| Turing | 7.5 | CUDA 12 or 13, with matching CuPy and cuDSS |
| Ampere, Ada, Hopper | 8.x / 9.0 | CUDA 12 or 13, with matching CuPy and cuDSS |
| Blackwell | 10.x / 12.x | Prefer CUDA 13 and matching CuPy/cuDSS |
| Maxwell or older | Below 6.0 | SciPy CPU backend |

Check that the chosen toolkit, driver and cuDSS build support your GPU model.
FEM rejects pre-Pascal devices and Pascal/Volta with CUDA 13 before GPU allocation.
When `auto` selects CUDA for a modal solve, it uses hybrid Arnoldi. Explicit
`hybrid` reports an error if a required check fails. Resident CUDA also requires the Ritz readiness check.

## Verify a GPU installation

Run the qualification script using the environment that contains the installed
FEM package. It tests every visible device, compares complex direct solves with
SciPy, and checks generalized and quadratic eigenproblems against known roots:

```sh
python /path/to/FEM/scripts/qualify_cuda.py --output cuda-qualification.json
```

Use a new `CUPY_CACHE_DIR` to exercise runtime compilation. The JSON report records
the actual GPU, compute capability, CuPy/CUDA versions and numerical residuals.
To select a GPU in application code, use `with cupy.cuda.Device(index):` around
the solver call. Qualification checks devices individually; a single FEM solve
does not distribute its work across multiple GPUs.

## Upstream support references

- [NVIDIA cuDSS architecture and operating-system support](https://docs.nvidia.com/cuda/cudss/index.html)
- [NVIDIA CUDA 13 architecture transition](https://developer.nvidia.com/blog/navigating-gpu-architecture-support-a-guide-for-nvidia-cuda-developers)
- [CuPy runtime compilation and caching](https://docs.cupy.dev/en/stable/user_guide/performance.html)

## Measured CUDA versus SciPy performance

See the [RTX 4070 Laptop / i9 benchmark](https://github.com/SolverNotConverging/Electromagnetics-FEM/blob/main/benchmarks/cuda_vs_scipy/README.md) for
current eigenvalue-stage, complete-solve and first-mesh timings, numerical checks
and the recorded measurement data.
