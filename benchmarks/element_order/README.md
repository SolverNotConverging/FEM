# Finite-element order comparisons

The through-guide and Mie regressions compare both field orders against
analytical solutions. Each row below uses the same physical mesh and absorber
for both orders, with adaptive refinement disabled.

| Observable | First-order error | Second-order error |
|---|---:|---:|
| Through-guide complex S21, absolute | 0.0382 | 0.00050 |
| PEC sphere backscatter, relative | 16.89% | 1.55% |
| Impedance sphere backscatter, relative | 0.75% | 1.56% |

The guide has a 0.72 m broad wall, 0.55 m propagation distance and 0.16 m mesh target
at a 1 m free-space wavelength. The spheres have radius 0.15 m at the same
wavelength, a 0.20 m mesh target and four PML layers. The normalized surface
impedance is 0.3 + 0.2j for the impedance case. The sphere mesh has 25,331
first-order and 132,856 second-order degrees of freedom including the PML.

For the earlier square-wire short dipole at a 0.12 m mesh target, the maximum pattern error
in the two principal cuts was 2.44% of peak for first order and 0.51% for
second order. The quadratic broadside directivity was 1.5029 (analytical 1.5)
and radiation resistance was 2.749 Ω (short-wire approximation 2.842 Ω).
With the cylindrical arms and feed at the same mesh target, first order gave
a broadside directivity of 1.5104 and radiation resistance of 2.291 Ω.

For a lossless PEC reference on the patch geometry at 2.50 GHz, decreasing the background mesh
target from 8 mm to 6.5 mm changed quadratic S11 from −11.60 to −11.39 dB and
broadside realized gain from 6.255 to 6.237 dBi. Both runs kept the same local
feed and patch mesh targets. This is a mesh comparison at a sampled frequency.

The propagating TE mode of a one-metre-wide vacuum guide at a one-metre
wavelength has effective index √0.75. On identical meshes, the absolute errors
for orders one and two were 0.00482 and 0.0000306 in the 1D guide, 0.00316 and
0.00000352 in the 2D periodic cell, and 0.00220 and 0.00000223 in the 3D
periodic cell. The 1D and 2D targets were 0.20 m and the 3D target was 0.12 m.

With automatic meshing, the 3 GHz dielectric-cylinder example gives backscatter
widths of 0.001575 m (TE) and 0.005729 m (TM). The cylindrical-wave series gives
0.001567 m and 0.005683 m. Both polarizations meet the default estimator
tolerance on the initial mesh.
The automatic 3D copper-sphere example gives 0.002451 m² backscatter at
3 GHz, 0.79% below the impedance-sphere Mie value of 0.002470 m². In the
dielectric-filled through-guide example the largest complex S21 error over
the five frequencies from 7 to 9 GHz was 0.000383.

```powershell
python -m pytest tests/antenna/test_antenna.py -k through_guide_against_analytical
python -m pytest tests/test_quadratic_propagation.py tests/electrostatics/test_adaptive_solve.py
$env:FEM_TEST_CUDA='1'
python -m pytest tests/test_cuda_solvers.py -k metal_sphere_cudss
python -m benchmarks.short_dipole.short_dipole --sizes 0.12 --element-order 2 --backend gpu --check
```

[Benchmark index](../README.md)
