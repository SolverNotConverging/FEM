# FEM benchmarks

Open a benchmark folder for its report and reproduction commands, with its
published data and figures under `results/` where available. Run the commands
from the repository root. Write new runs under the ignored `outputs/` directory
to keep the published measurements intact.

The November suite was measured on 26 November 2026 using FEM
[6ada998](https://github.com/SolverNotConverging/Electromagnetics-FEM/commit/6ada998737b0b08db4daf48a7c1de73a10671f92).

![Change in analytical observable error across seven problems after two refinement levels](amr_observables/results/overview.png)

The figure compares each method with its own problem’s initial mesh. A value of 10 means the observable error fell tenfold. The levels represent refinement budgets. Their DOFs, wall times and memory costs differ.

| Mesh question | Measured result |
| --- | --- |
| Does the new initial spacing save work? | For quadratic guide transmission, λ/4 used 33,186 DOFs versus 49,960 at λ/6. Complex S₂₁ error rose from 0.0530% to 0.100%. Cylinder DOFs and width error barely changed. [Initial mesh comparison](initial_wavelength/README.md) |
| Where did MMG help most? | Two local MMG3D passes gave 0.0808% guide transmission error, versus 20.6% for local Gmsh and 1.22% for uniform sizing. MMG used more time and memory than either control. [Two-port guide](amr_observables/multiport.md) |
| Does every observable improve? | The eccentric capacitor’s initial charge was unusually close to theory. Its estimator decreased on refinement, but its initial capacitance error remained the smallest. [Eccentric capacitor](amr_observables/narrow_gap.md) |
| When did the absorber matter? | Once the physical estimator passed, angular scattering-width error was still 4.57%. Increasing the shell from one to eight layers brought it to 0.355% on the same physical mesh. [Absorbing-layer convergence](pml_convergence/README.md) |
| What did local refinement save at matched accuracy? | A 5% electric-field target in the coax required 6,260 reduced DOFs locally and 7,176 uniformly. [Coaxial TEM field](coaxial_waveguide_adaptivity/README.md) |

## Analytical benchmarks

| Solver | Reports |
| --- | --- |
| Electrostatics | [Parallel plates and Poisson potential](parallel_plate_electrostatics/README.md) · [Native 1D energy refinement](amr_observables/plate_1d.md) · [3D charged cube](amr_observables/plate_3d.md) · [Eccentric capacitor](amr_observables/narrow_gap.md) |
| Waveguide modes | [Rectangular TE₁₀ guide](rectangular_waveguide_modes/README.md) · [Coaxial TEM field and mesh convergence](coaxial_waveguide_adaptivity/README.md) |
| Periodic modes | [Uniform lossless and lossy TEM media](uniform_periodic_medium/README.md) · [Periodic dielectric insert](amr_observables/periodic_defect.md) · [Complex mode of a stretched guide](amr_observables/leaky_mode.md) · [One-way Bloch verification](periodic_forward_bloch/README.md) |
| Scattering | [Dielectric cylinder](amr_observables/inclusion.md) · [Absorbing-layer convergence](pml_convergence/README.md) |
| Antenna | [Two-port transmission](amr_observables/multiport.md) · [Short-dipole directivity and radiation resistance](short_dipole/README.md) |
| CST comparison | [Initial mesh density and complex transmission](two_port_mesh/README.md) · [Exported meshes and guide calibration](two_port_mesh/calibration.md) · [Shared-mesh residuals for antennas and waveguide discontinuities](shared_mesh_refinement/README.md) |
| Across solvers | [Automatic λ/4 versus λ/6 initial mesh](initial_wavelength/README.md) · [FEM/FDFD analytical validation](cross_solver_validation/README.md) · [Finite-element order](element_order/README.md) · [Adaptive refinement](amr_observables/README.md) |
| Convergence diagnostics | [Slab window width and PEC-cylinder PML resolution](convergence_controls/README.md) |

## Timing and backend agreement

| Experiment | Compared work |
| --- | --- |
| [2D waveguide](gpu_waveguide_2d/README.md) | CPU and resident GPU across five material and boundary cases |
| [3D periodic guide](gpu_periodic_3d/README.md) | CPU and resident GPU across four uniform and iris cells |
| [Direct copper scattering](scattering_cudss/README.md) | CPU and cuDSS, 2D TE/TM and 3D vector scattering |
| [Hybrid versus resident GPU](resident_periodic_3d/README.md) | Two-mode complete periodic solves including postprocessing |
| [Cached CPU estimator](resident_cached_cpu/README.md) | Host estimator on prepared geometry versus resident GPU |
| [Paired FEM and FDFD timings](cuda_vs_scipy/README.md) | Five configurations spanning all modal solver families in the October performance suite |
| [Four periodic 3D cells](resident_comparison/README.md) | Coarse-mesh CPU, hybrid CUDA and resident CUDA eigenvalue timings for all four historical geometries |
| [Viewer framing and redraw time](viewer_camera/README.md) | Pixel drift during field switches, overlay toggles and explicit reset in Matplotlib and VTK |

## Measurement conditions

The November runs used Windows 11, an Intel Core i9-13900H with 63.6 GiB usable memory, and an RTX 4070 Laptop GPU with 8 GB VRAM. The AMR comparisons used CPU solves. An independent antenna simulation used the GPU during part of the session. The timing suites report warm medians over three paired repeats. AMR times and peak process memory are single measurements. Absolute times are sensitive to concurrent load. [Environment and dependency versions](amr_observables/results/environment.json)

The seven AMR studies contain 51 independent mesh-and-solve observations. All start from the same initial geometry within a case. A uniform level rebuilds at h/1.5 or h/2.25. A local level permits one or two estimator-driven passes from the original h. The Gmsh-only control uses the same marking, constraints and solver code while directly selecting the Gmsh candidate. Directional MMG enables the tensor metric. Each row records the actual backend history and any fallback reason. Field DOFs include constrained unknowns unless a report explicitly lists reduced DOFs.

For comparable CPU settings, set `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`
and `MKL_NUM_THREADS` to `1` before launching Python. Use the standard project
environment for the CPU studies and the optional CUDA dependencies for GPU
runs. Paired FEM/FDFD runs also require a sibling FDFD checkout.

[Installation](../docs/getting_started.md) · [CUDA setup](../docs/acceleration.md)
