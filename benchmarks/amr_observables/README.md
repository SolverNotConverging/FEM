# Adaptive refinement across solvers

This study compares local adaptive refinement with uniform sizing on seven
problems. Each run records observable error, field DOFs, elapsed time, peak
resident memory, refinement backend and stopping reason.

| Case | Report |
| --- | --- |
| `narrow_gap` | [Eccentric capacitor](narrow_gap.md) |
| `inclusion` | [Dielectric cylinder scattering](inclusion.md) |
| `periodic_defect` | [Periodic dielectric insert](periodic_defect.md) |
| `leaky_mode` | [Complex mode of a stretched guide](leaky_mode.md) |
| `multiport` | [Two-port transmission](multiport.md) |
| `plate_1d` | [Charged interval](plate_1d.md) |
| `plate_3d` | [Charged cube](plate_3d.md) |

[Measurements](results/amr_observables.csv) · [Gmsh control](results/gmsh_control.csv) ·
[Charged plates](results/charged_plates.csv) · [Environment](results/environment.json)

## Reproduce

Run from the repository root. Use `--cases` to select the cases listed above.
Gmsh-only and directional MMG controls apply to the supported nonperiodic
multidimensional cases.

```sh
python -m benchmarks.amr_observables.amr_observables --levels 0 1 2 --anisotropic --output outputs/benchmarks/amr_observables/amr.csv
python -m benchmarks.amr_observables.amr_observables --levels 1 2 --gmsh-control --output outputs/benchmarks/amr_observables/gmsh.csv
python -m benchmarks.amr_observables.plot_amr_observables outputs/benchmarks/amr_observables/amr.csv outputs/benchmarks/amr_observables/gmsh.csv --output outputs/benchmarks/amr_observables/plots
```

[Benchmark index](../README.md)
