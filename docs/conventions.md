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
Solvers retain explicit mesh settings for automatic remeshing. The operating
`frequency` is read-only. Create a solver for a different single frequency or
use a supported sweep. Antenna waveguide ports inherit the antenna field order.

| Family | Field order | Quadrature order | Default mesh updates | Stopping tolerance |
|---|---:|---:|---:|---|
| Electrostatics, waveguide and periodic | 2 | 5 | 2 | 0.05 relative estimator |
| Scattering and antenna | 2 | 5 | 8 including PML | 0.02 relative estimator |
| Eigenfrequency | 1 | `2p + 3` for order `p` | 0 | 0.02 frequency change when enabled |

On a Bloch path the default `refinement_policy="first"` checks one mesh
update at the first point when the budget is positive. Set
`refinement_policy="all"` to compare frequencies and field overlaps at every
sampled point on each mesh. Inspect the history before interpreting a sampled gap.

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

## Geometry order

All solvers use quadratic geometry by default. For example, to model a curved
material boundary with cubic geometry and a first-order field, call

```python
solver.mesh(geometry_order="Q3", element_order=1)
```

| `geometry_order` | Shape of each mesh edge |
|---|---|
| `"Q1"` or `1` | Straight segment between the corner vertices |
| `"Q2"` or `2` (default) | Quadratic curve through one additional node |
| `"Q3"` or `3` | Cubic curve through two additional nodes |

Labels are case-insensitive. Gmsh places the additional nodes on the CAD
geometry. The solver uses the corresponding polynomial map on triangles and
tetrahedra, including face nodes for Q3. Straight-sided elements and 1D
intervals keep their exact linear map. Changing the geometry order adds no
field unknowns on a fixed mesh. For strongly curved cells, check convergence
with a finer mesh and a higher `quadrature_order`.

The mesher retries with finer boundary spacing if it detects a folded cell.
The requested order persists through refinement. Check `result.solve_info["geometry_order"]`
for its numeric value.

The mesh viewer follows the curved edges and faces of Q2 and Q3 elements.
It samples the same coordinate map as the solver and draws only the original
element boundaries. The small triangles used to render curved surfaces leave
the element count and field values unchanged. On saved results,
`mesh_data.elements` records corner connectivity and `mesh_data.cell_centers`
gives the mapped reference centers.

![Circular waveguide meshes at Q1, Q2 and Q3 with a magnified boundary edge and its geometry nodes](../shared_images/mesh-geometry-orders.png)

## Mode identity

Use `tracking=True` or an immutable `fem.ModeTracking(...)` for waveguide,
periodic and eigenfrequency solves and sweeps. A previous case supplied as
`reference=` enables tracking automatically. You can continue with a different
frequency or mesh, including from an archived result. The mesh axes and
physical domain must agree.

- `case.by_id(i)` selects an identified native eigenvector.
- `case.branch_fields(i)` gives phase-aligned fields, using unitary Procrustes
  transport when only the span is resolved.
- `sweep.branch(i)` returns modes in sample order with gaps for absent or
  unresolved vectors. The spectral order used for band gaps is unchanged.
- `fem.ModeSelection(...)` controls physical filtering independently of tracking.
  Periodic propagation uses the first Brillouin zone by default. Specify
  `brillouin_zone="extended"` to target other spatial harmonics.

See [waveguide tracking](solvers/waveguide.rst), [periodic propagation](solvers/periodic.rst),
[eigenfrequency bands](solvers/eigenfrequency.rst) and [antenna channels](solvers/antenna.rst)
for solver-specific details.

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
| `max_element_size`, `element_order` | Mesh size in metres and field order |
| `geometry_order` | Coordinate map degree, Q1, Q2 (default) or Q3 |
| `max_refinements`, `adaptive_tolerance` | Mesh update budget and relative residual stopping tolerance |
| `backend` | [Automatic, CPU or explicit backend](acceleration.md) |
| `solve_info`, `mesh_data` | Solver diagnostics and the mesh snapshot of a result |

Result mode and sweep case indices are zero-based. A mode's `rank` is its
one-based position in the current collection. Use a tracked `mode_id` for
branch identity across solves. In `add_waveguide_port()`,
`mode` selects a one-based channel. A channel can combine several native modes. Scalar controls accept Python and
NumPy numbers, including integral floats for counts; booleans, numeric strings
and arrays are rejected. Errors derive from `fem.FEMError`.

## Diagnostics and saved results

A case exposes `solve_info` as a read-only `fem.SolveInfo` mapping. Inspect
`requested_backend`, `backend`, `method` (or `methods` per polarization),
`factorizer`, `device` and `precision` to reproduce execution. The available
residuals depend on the equations. For a driven solve, `linear_backward_errors`
reports each column of the original free or port-augmented system. Its value
is `||Ax − b||₂ / (||A||F ||x||₂ + ||b||₂)`, with zero for a zero equation.
The mesh estimator and PML checks address different sources of error.

HDF5 schema 2.0 requires a unique archive ID. Regenerate results written with
older schemas. Loading a sweep reads its index. Fields are read on demand.
If the file is replaced, reopen it with `fem.load(path)` to read the new
cases. `fem inspect path` prints a summary without loading each field.
