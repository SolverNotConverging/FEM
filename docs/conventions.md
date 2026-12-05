# Conventions

## Solver families

| Family | Domain | Materials | Guide |
|---|---|---|---|
| Electrostatics | 1D, 2D or 3D | Positive scalar, diagonal, or symmetric positive-definite permittivity | [Electrostatics](solvers/electrostatics.rst) |
| Waveguide modes | 1D or 2D cross-section | Scalar or diagonal permittivity/permeability, PEC and PMC, SIBC in 2D | [Waveguide modes](solvers/waveguide.rst) |
| Eigenfrequencies | 2D xz or 3D | Complex diagonal bulk materials, PEC/PMC, Bloch faces and Cartesian PML | [Eigenfrequencies](solvers/eigenfrequency.rst) |
| Periodic modes | 2D or 3D periodic cell | Scalar or diagonal permittivity/permeability, PEC and PMC | [Periodic modes](solvers/periodic.rst) |
| Scattering | 2D xy (TE/Hz or TM/Ez), 3D vector E | Scalar permittivity/permeability, PEC and SIBC | [Scattering](solvers/scattering.rst) |
| Antenna and multiport | 3D vector E with waveguide or discrete ports | Scalar permittivity/permeability, PEC and SIBC | [Antenna and multiport](solvers/antenna.rst) |

Boundary, PML, element-order and backend support depend on the family and
dimension; see the family guide.

## Workflow

1. Construct a solver with keyword arguments and SI quantities.
2. Define reusable `fem.Material` and `fem.shapes` values and assign them to geometry.
3. Configure the boundary conditions and any sources, such as the incident plane wave or antenna port excitation.
4. Call `mesh()` to select the initial discretization.
5. Call `solve()` and inspect `solve_info`, including adaptive stopping status for adaptive solvers.
6. Call `plot()`, `show()` or `save(path)`; `fem.load(path)` reopens a result.

Geometry edits invalidate the mesh and result. Remeshing invalidates the result.
Solvers retain explicit mesh settings for automatic remeshing. For RF solvers,
`frequency` sets the operating frequency for a single-frequency solve.

All families default to `element_order=2` and `quadrature_order=5`.
Pass `mesh(element_order=1)` for first-order elements. Antenna waveguide ports
inherit the antenna field order.

| Family | Default mesh updates after the initial solve | Default residual tolerance |
|---|---|---|
| Electrostatics, waveguide and periodic | 2 | 0.05 |
| Scattering and antenna | 8, including PML updates | 0.02 |

Set `max_refinements=0` for a fixed mesh. An antenna can also use a configured
S-parameter convergence criterion.
Inspect `solve_info["adaptive_history"]` for each pass and
`solve_info["adaptive_converged"]` for the final status. The tolerance applies
to the estimator. Accuracy of a particular observable, such as gain or RCS,
can be checked by comparing it across refinement levels.
See [Adaptive mesh refinement](adaptivity.rst) for stopping controls.

For a waveguide or periodic dispersion sweep, call
`solver.sweep(frequencies=frequencies, num_modes=...)` and iterate over the
mode sets in increasing frequency order. With enough refinement budget, the
solver adapts at a representative interior frequency before adapting at the
highest frequency. All cases use the final shared mesh. Antenna sweeps use the
same policy and return an `AntennaSweep` with a frequency selector.
The `tqdm` bar counts completed frequencies and displays the active frequency
in Hz. Each adaptive pass prints the element count, relative residual,
tolerance, and decision to refine or stop.

## Units and signs

Lengths are in metres, frequencies in hertz and constitutive values are relative.
Fields use `exp(+i*omega*t)` and guided propagation `exp(-i*beta*z)`. Passive
materials have non-positive imaginary parts and forward attenuation is
`alpha = -Im(beta)`. Periodic results store field envelopes with the Bloch phase
recorded separately. Propagating periodic modes have unit longitudinal power,
averaged over one period of the envelope and integrated over the physical
cross-section. The units are W/m of invariant width in 2D and W in 3D.

## Vocabulary

The same names mean the same thing in every family:

| Name | Meaning |
|---|---|
| `frequency`, `frequencies` | Frequency in hertz (one value, or a sweep) |
| `neff` | Complex effective index |
| `beta`, `alpha` | Propagation constant (rad/m) and attenuation `-Im(beta)` (1/m) |
| `num_modes`, `neff_guess` | Number of modes requested and the shift-invert target |
| `max_element_size`, `element_order` | Mesh size in metres and finite-element order |
| `max_refinements`, `adaptive_tolerance` | Mesh update budget and relative residual stopping tolerance |
| `backend` | `"auto"`, `"cpu"`, `"hybrid"` or `"gpu"` |
| `solve_info`, `mesh_data` | Solver diagnostics and the mesh snapshot of a result |

Result mode and sweep case indices are zero-based. In `add_waveguide_port()`,
`mode` selects a one-based effective-index rank. Scalar controls accept Python and
NumPy numbers, including integral floats for counts; booleans, numeric strings
and arrays are rejected. Errors derive from `fem.FEMError`.
