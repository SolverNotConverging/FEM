# 2D waveguide · CPU and resident GPU

A 1 × 0.5 m PEC enclosure at 299.792458 MHz contains vacuum, dielectric εᵣ = 2 − 0.02i, a PEC post or a surface-impedance post (20 + 20i Ω). Posts occupy x = 0.56–0.68 m, y = 0.11–0.23 m. Five cases use first-order meshes and one requested mode at nominal resolutions 12 and 24.

Each configuration used a single assembled mesh with AMR off, an untimed warmup per backend, and three alternating pairs of complete sparse solves. Factorizations were rebuilt each time. One CPU BLAS thread was requested. The GPU shared the machine with a separate simulation for part of this sweep; the CSV includes the individual samples.

| Case | Resolution | Field DOFs | CPU median (s) | GPU median (s) | CPU / GPU | Max relative index difference |
| --- | --- | --- | --- | --- | --- | --- |
| pec | 12 | 471 | 0.02889 | 14.66 | 0.00197× | 1.28e-16 |
| pec | 24 | 1,715 | 0.0869 | 6.681 | 0.013× | 7.69e-16 |
| pec_lossy | 12 | 471 | 0.05313 | 10.99 | 0.00484× | 1.68e-16 |
| pec_lossy | 24 | 1,715 | 0.1159 | 11.35 | 0.0102× | 1.68e-16 |
| pec_post | 12 | 502 | 0.03571 | 1.383 | 0.0258× | 8.8e-16 |
| pec_post | 24 | 1,790 | 0.1013 | 1.388 | 0.073× | 1.01e-15 |
| pec_sibc | 12 | 518 | 0.04419 | 1.362 | 0.0324× | 1.29e-16 |
| pec_sibc | 24 | 1,822 | 0.1121 | 1.404 | 0.0798× | 5.52e-16 |
| pec_sibc_lossy | 12 | 518 | 0.04429 | 1.356 | 0.0327× | 1.78e-16 |
| pec_sibc_lossy | 24 | 1,822 | 0.2449 | 1.779 | 0.138× | 3.62e-16 |

![2D waveguide · CPU and resident GPU · speedups](results/speedup.png)

All 10 CPU/GPU comparisons passed the 10⁻⁶ relative-index tolerance. The largest observed difference was 1.01e-15. Speedups below one indicate shorter CPU wall time on these mesh sizes. These samples do not establish a large-mesh crossover.

[Per-repeat samples](results/samples.csv) · [Full summary](results/summary.csv) · [Environment](results/environment.json)

## Reproduce

```sh
python -m benchmarks.gpu_waveguide_2d.gpu_waveguide_2d --levels 12 24 --repeats 3 --output outputs/benchmarks/gpu_waveguide_2d
```

## Runner settings

`gpu_waveguide_2d.py` compares explicit CPU and GPU backends on the same
assembled mesh, with no adaptive remeshing. It requires the `cuda12` or `cuda13`
extra and a working cuDSS installation; it never silently falls back to CPU.

PowerShell example:

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python -m benchmarks.gpu_waveguide_2d.gpu_waveguide_2d --levels 12 24 48 80 160 --repeats 3
```

The five cases use a 1 m × 0.5 m PEC enclosure at 299.792458 MHz:

| Case | Interior |
| --- | --- |
| `pec` | Vacuum |
| `pec_lossy` | Uniform dielectric, relative epsilon = 2 − 0.02j |
| `pec_post` | Vacuum and an internal PEC rectangle |
| `pec_sibc` | Vacuum and an internal SIBC rectangle, Zs = 20 + 20j ohm |
| `pec_sibc_lossy` | Lossy dielectric and the SIBC rectangle |

The rectangle occupies x = 0.56–0.68 m, y = 0.11–0.23 m. SIBC applies
to its exposed facets; the exterior wall remains PEC. Uniform sizing disables
material and boundary refinement so the independent variable is mesh size.
Actual reduced physical DOF are reported; the companion eigenproblem is twice
that size. `--order 2` tests second-order elements; `--modes 4` tests a larger
requested mode set.

Reports in `outputs/benchmarks/gpu_waveguide_2d/` include every timed sample,
median/min/max public solve timings, mesh/assembly timing, CPU/GPU effective-index
agreement, residuals, an environment record and a speedup plot. Speedup means
CPU time / GPU time, so values above 1 favor GPU. The total-time estimate adds
the same measured mesh/assembly cost to each backend's median solve time.
Construction, imports, runtime startup and warmups are excluded. Meshing/assembly
is measured once per configuration. Each configuration gets an untimed solve
on each backend before the alternating measured runs; every solve refactorizes.
Sparse shift-invert is forced on CPU to avoid comparing dense QZ with sparse GPU.
CPU uses ARPACK; GPU uses device-resident refined Arnoldi. Mode reconstruction
and validation remain on CPU for both paths.
GPU timings include transfers, cuDSS setup, analysis, factorization and solves.
CPU/GPU mode sets are matched by minimum effective-index distance and must agree
within 1e-6 relative error; each returned mode also passes solver residual and
Gauss-law validation. This checks backend agreement, not mesh convergence.

[Benchmark index](../README.md)
