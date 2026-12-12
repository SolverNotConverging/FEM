# Paired resident CUDA and SciPy modal timings

Use FEM's [CUDA environment](../../docs/acceleration.md) and run one job at a time.
This small check exercises all three FEM families without a sibling FDFD checkout.
Install `threadpoolctl` to inspect and limit the loaded BLAS/OpenMP pools. Without
it, the runner sets the same thread-count environment variables and leaves the
pool inventory empty.

```sh
python -m benchmarks.cuda_vs_scipy.cuda_vs_scipy --fem-only --repeats 3 --ids FEM_waveguide_2d_pec_48 FEM_periodic_2d_pec_48 FEM_periodic_3d_iris_pec_1.6 --output outputs/benchmarks/paired_fem
python -m benchmarks.cuda_vs_scipy.report_cuda_vs_scipy outputs/benchmarks/paired_fem
```

Omit `--ids` for every FEM size and material in `configurations()`. For the
combined suite, place FDFD next to this repository, omit `--fem-only` and use a
separate output directory. FDFD cases cover 2D waveguides and periodic cells.
The runner imports FDFD only when a selected case needs it.

## What a passing pair means

FEM requests `scipy` and `cuda-resident` explicitly. Every returned mode must
report the expected backend and eigensolver. The CPU uses SuperLU and ARPACK
(`sparse-shift-invert`). Resident 2D modes report `cudss-shift-invert` and 3D
reports `cuda-resident-refined-arnoldi`. FDFD checks its actual device and
method (`arpack` or `cuda-refined`). The runner checks finite effective indices,
matches modes by minimum total index difference, and requires relative differences
below 10⁻⁶ and finite residuals at most 10⁻⁸.

Each pair uses the same assembled mesh, mode count and tolerance, with adaptive
refinement disabled. Krylov settings follow solver defaults except for
`ncv=96` on FEM periodic 3D and FDFD periodic 2D. The 3D Gauss residual uses
the amplitude convention with `divergence_tolerance=1e-3`. Every solve performs
a fresh factorization. The runner exits with a failure if any selected case
fails. It checkpoints each sample to `results.json`. A restart skips completed
cases and reruns interrupted cases. Use a new directory when changing source,
environment, repeats, mode count or tolerance.

## Reading the measurements

* `environment.json` records software, source revisions and digest, device,
  thread pools and runtime probe time. The first solve per backend and mesh
  follows these probes. It can still include kernel compilation. Warm medians
  use subsequent alternating pairs. The first 3D CUDA solve includes resident
  geometry preparation, which later solves can reuse.
* `assembly_seconds` includes meshing. `public_seconds` times the complete
  premeshed solve. `eigen_seconds` includes operator setup, factorization,
  iteration and export. FEM also times SuperLU or cuDSS setup, Krylov iteration
  and resident geometry preparation. Recovery and control time is the balance
  of the public solve after the eigen stage and geometry preparation.
* GPU upload and download observations cover explicit NumPy/CuPy array crossings
  via `cupy.array`, `cupy.asarray` and `cupy.asnumpy`. They include conversion
  and synchronization, overlap the enclosing stages and can miss transfers
  internal to libraries. Instrumentation adds overhead.
* Process peak RSS is cumulative since launch. Device memory is total VRAM in
  use, sampled at solve and stage boundaries including after factorization.
  It includes CUDA pools and other processes and can miss transient peaks.
  Raw samples include starting values. Compare isolated runs for memory limits.
* The report writes `summary.csv`, `speedup.png` and `report.html` alongside
  the raw data. Speedup is CPU time divided by GPU time.

## Historical timings

Five representative configurations cover all solver families in the October timing suite. FEM revision `6ada998` and sibling FDFD `432878e` used identical per-backend meshes for each configuration, one requested mode, tolerance 10⁻⁹ and three alternating warm repeats after first use. Both refactorize on each solve. FEM periodic 3D uses first-order tetrahedra. Assembly is outside the complete-solve timer. The eigen timer includes factorization and mode extraction.

These 26 November timings were measured on the shared RTX 4070 Laptop. The old runner allowed automatic backend selection. These measurements predate the strict checks above.

| Solver | Family | Case | DOFs | Complete CPU (s) | Complete GPU (s) | Eigen CPU (s) | Eigen GPU (s) | Max relative index difference |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FEM | waveguide_2d | pec | 6,447 | 0.4229 | 8.671 | 0.299 | 8.404 | 5.38e-15 |
| FEM | periodic_2d | pec | 5,792 | 0.263 | 3.304 | 0.2039 | 3.012 | 3.56e-14 |
| FEM | periodic_3d | iris_pec | 8,774 | 1.654 | 3.524 | 1.03 | 3.189 | 7.08e-15 |
| FDFD | waveguide_2d | pec | 4,000 | 0.0252 | 0.9025 | 0.01868 | 0.8214 | 3.49e-14 |
| FDFD | periodic_2d | pec | 4,032 | 0.09909 | 1.178 | 0.09589 | 1.081 | 1.47e-13 |

![Complete-solve and eigenvalue-stage speedups](results/speedup.png)

All five configurations returned paired measurements. Each reported median aggregates three samples per backend. The small configurations in this table cover a limited DOF range; the raw samples show timing dispersion.

[Paired data](results/results.json) · [Summary](results/summary.csv) · [Environment](results/environment.json)

[Benchmark index](../README.md)
