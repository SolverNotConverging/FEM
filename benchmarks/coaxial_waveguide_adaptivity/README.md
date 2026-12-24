# Coaxial TEM field convergence

A 1 GHz vacuum coax has PEC walls of radius 1 and 4 mm. First-order fields use quadratic (Q2) geometry on triangles with a nominal initial size of 1 mm. The exact TEM index is 1 and both fields vary as 1/r. The comparison integrates full-vector L² error using the mapped quadrature weights after phase alignment. Both solutions carry 1 W.

**Passed.** Five refinements reduced the electric-field error from 14.57% to 4.06%. The residual estimator reached 0.156, above its 0.05 tolerance. In the separate matched-target run, local refinement crossed the 5% field-error target after five updates with 4,128 reduced DOFs. Uniform refinement crossed it after three with 7,176.

| Budget | Triangles | Reduced DOFs | E error | H error | Estimator | Power (W) | Time (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 178 | 306 | 14.570% | 14.570% | 0.562 | 1.000 | 0.221 |
| 1 | 379 | 705 | 9.370% | 9.370% | 0.358 | 1.000 | 0.297 |
| 2 | 516 | 974 | 8.047% | 8.047% | 0.307 | 1.000 | 0.423 |
| 3 | 773 | 1,479 | 6.589% | 6.589% | 0.254 | 1.000 | 0.678 |
| 4 | 1,207 | 2,333 | 5.299% | 5.299% | 0.204 | 1.000 | 1.11 |
| 5 | 2,114 | 4,128 | 4.056% | 4.056% | 0.156 | 1.000 | 1.79 |

![Coaxial TEM field convergence](results/convergence.png)

[Current data](results/comparison.csv) · [Adaptive history](results/adaptive_history.csv) · [Matched-target results](results/field_target.csv)

![Initial and refined coaxial meshes](results/meshes.png)

The matched-target command adds `--field-target .05` to the command below.

## Reproduce

```sh
python -m benchmarks.coaxial_waveguide_adaptivity.coaxial_waveguide_adaptivity --check --output outputs/benchmarks/coaxial_waveguide_adaptivity
```

[Benchmark index](../README.md)
