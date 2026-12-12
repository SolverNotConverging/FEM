# Changelog

## 3.0.0 — 2026-12-12

### Upgrading from 2.x

- Regenerate older result archives for schema 2.0. New archives share meshes,
  load sweep cases on demand and support inspection with `fem inspect`.
- Use zero-based mode indices. Antenna port channel ranks still start at one.
  The configured frequency is read-only. For waveguide and periodic solvers,
  pass `frequency=` to solve at another frequency.
- Replace `track_modes=True` with `tracking=True` and pass custom options as
  `tracking=fem.ModeTracking(...)`. Use `reference=` to continue from a previous
  solve or a saved case.
- Periodic solvers report the first Brillouin zone by default. Use
  `selection=fem.ModeSelection(brillouin_zone="extended")` to target another
  spatial harmonic. Pair finite-element coefficients with `mode.native_neff`.
  The 3D solver reports cell means and weak Gauss residual amplitudes.
- The interactive viewer is optional. Install the `viewer` extra for Qt and
  PyVista or the `vtk` extra for scripted visualization and export.

### Solver and viewer changes

- Solve complex eigenfrequencies for cavities and Bloch bands in 2D and 3D.
  Inspect rejected candidates and use refinement over the full path to check
  sampled band gaps.
- Follow branches through cutoff, crossings and remeshing. Symmetry and
  longitudinal gradients separate degenerate modes. Procrustes transport
  preserves the remaining subspaces and antenna port channels. Use
  `case.branch_fields(i)` to inspect a transported field.
- Classify periodic waves by longitudinal power and decay, screen fields
  growing in the PML and keep branch identities across zone boundaries.
- Bind electrode and charge assignments to geometry IDs. Check reaction
  balance and the backward error of each driven right-hand side.
- Select CPU and GPU backends by workload, including SPARTA on supported
  hardware. Batch CUDA port solves and invalidate mesh-dependent sessions
  after edits. Explicit backend requests require an available runtime.
- Follow tracked branches in the viewer, compare fields on a common scale
  and export probes to CSV.

## 2.2.1 — 2026-12-02

- Add optional Intel MKL PARDISO support for sparse CPU solves in every solver
  family. `backend="auto"` prefers cuDSS. Sparse CPU solves try PARDISO before
  SciPy.
- Reuse PARDISO factors across antenna port excitations and throughout each
  ARPACK shift-invert eigensolve.
- Add modal PML convergence checks, frequency sweeps, and interactive field
  views. Refresh the solver examples and organize the benchmark studies.

## 2.2.0 — 2026-11-29

- Replace the CST-calibrated RF mesh defaults with nine COMSOL-style size
  presets for scattering, antenna, waveguide, and periodic solvers.
  `mesh()` selects Normal. Each solver example specifies its initial mesh.
- Refine conductor edges, port apertures, feed gaps, and curved surfaces in
  driven RF meshes. Bulk lossy materials support optional skin-depth sizing.
- Preserve accepted local mesh resolution across frequency sweeps. With
  sufficient samples and updates, sweeps adapt near the band centre and at
  the highest frequency. Users can also select resonance frequencies.
- Use measured element-count growth to adjust adaptive refinement. Add
  mode weights, driven refinement regions, and observable-based stopping
  with per-component tolerances and consecutive physical mesh checks.

## 2.1.1 — 2026-11-27

- Set `backend="auto"` explicitly in all four antenna example sweeps, following
  the repository convention for runnable examples.

## 2.1.0 — 2026-11-27

- Add driven antenna and plane-wave scattering solvers, 3D electrostatics,
  and electric and magnetic vector-field views. Field and overlay selections
  preserve the camera position.
- Select initial mesh sizes and adaptive marking weights from the geometry and
  materials in quadratic 3D driven solves. The calibration studies include
  CST mesh exports, pass histories, and comparisons across guides and antennas.
- Allow eight mesh updates by default in driven solves. Antennas check for a
  maximum change below 0.02 in the complex S-matrix after at least three
  physical solves. Scattering uses a normalized residual threshold of 0.02.
- Improve material and boundary ownership, periodic meshing, and local modal
  refinement. Add MMG adaptation with a Gmsh fallback and publish numerical
  benchmarks with their figures and data.
- Simplify the antenna examples into top-to-bottom scripts.

- Add Et/Ht transverse-vector arrow selections to all waveguide and periodic
  mode viewers, including mesh/material overlays and saved results.
- Add opt-in continuous-scene Cnv symmetry identification and residual-checked
  degenerate-subspace basis selection to `ModeSolver2D`.
- Track modal subspaces, mode IDs, and phases across remeshing; preserve TE/TM
  sectors and expose longitudinal fractions and identification diagnostics.

## 2.0.2 — 2026-10-16

- Add explicit CPU, hybrid GPU Arnoldi/CPU Ritz, and resident GPU eigenvalue backends.
- Auto now tries hybrid and warns before CPU fallback; resident GPU requires explicit selection.
- Keep cuDSS direct scattering for both accelerated choices and preserve strict explicit-backend errors.
- Document the Titan RTX hybrid/resident comparison and fix benchmark RST titles rejected by CI.


## 2.0.1 — 2026-10-16

Restore custom CUDA Arnoldi and full GPU-resident eigenvalue iteration, including Ritz eigenvalue/SVD extraction, sparse solves, residuals, and supported periodic adaptive calculations. All eigenvalue families use the resident path when the GPU backend is selected.

Automatic CPU fallback emits a warning; an unavailable explicit GPU request raises an error. Scattering direct solves use cuDSS when selected. Optional CUDA dependencies require the supported cuDSS ABI; the default wheel remains py3-none-any.

Fix Boolean-difference conductor-frame boundary classification and retain numerical cleanup regressions and joint FEM/FDFD analytical validation tools. Correct the documented normalized waveguide attenuation migration.

Validation: joint analytical checks pass on CPU/GPU, including modal phase/attenuation, slab fields, scattering, electrostatics, and copper wall loss. Full release qualification and package checks are recorded with the release artifacts.


## 2.0.0

A breaking release that turns six loosely coupled packages into one pure-Python
`fem` package with one vocabulary and a Python viewer. The numerical methods are
unchanged; the regression tests reproduce the 1.x results.

### Layout and installation

- One package: `src/fem/{common,adaptivity,electrostatics,waveguide,periodic,scattering}`.
  Install with `pip install -e .`; the wheel is `py3-none-any`.
- Everything public is importable from `fem` (`fem.ModeSolver2D`, `fem.Material`,
  `fem.materials`, `fem.shapes`, `fem.load`, `fem.show`, ...).
- Examples moved to `examples/<family>/` and no longer modify `sys.path`; outputs
  go to an ignored `outputs/` folder next to each script.
- Docs are a single tree in `docs/` (guides, solver pages, generated API pages).
- CUDA is optional: `pip install -e .[cuda12]` (or `cuda13`) installs CuPy and cuDSS.
- Removed: the C++/Qt/VTK native viewers, the transmission-line calculator and its
  TUI, CMake/vcpkg packaging, `requirements.txt`, the custom refined Arnoldi
  eigensolver with its Cython/CUDA kernels.

### Viewer

- `result.show()`, `fem.show(result_or_path)` and `fem view result.h5` open one
  PySide6 window for every family: case, mode, component and quantity selectors
  with Mesh and Material toggles; E and H components (potential, E and D for
  electrostatics); Matplotlib for 1D/2D fields and PyVista for 3D periodic cells,
  where E and H are drawn as arrows; S-parameter spectra for sweeps; far-field
  patterns for scattering with an NF2FF contour.
- 1D waveguide meshes record material region tags like the 2D meshes.
- `fem inspect result.h5` prints a summary; `fem info` reports the backend.

### Migration

| 1.x | 2.0 |
| --- | --- |
| `from fem_waveguide_modes import ModeSolver2D` (and the other `fem_*` packages) | `import fem; fem.ModeSolver2D` |
| `from fem_common import Material, materials, shapes` | `from fem import Material, materials, shapes` |
| `<family>.load_result(path)` | `fem.load(path)` |
| `WaveguideScatteringSolver2D` | `fem.ScatteringSolver2D` |
| `FrequencySweepResult` | `fem.ScatteringSweepResult` |
| scattering `Mode`, `ModeSet` | `fem.scattering.PortMode`, `fem.scattering.PortModeSet` |
| `frequency_hz`, `frequencies_hz` | `frequency`, `frequencies` |
| `CEMError` | `fem.FEMError` |
| `mode.propagation_constant` | `mode.neff.real` |
| waveguide `mode.attenuation_constant` | `-mode.neff.imag` (normalized); `mode.alpha` is dimensional and equals `-mode.neff.imag * k0` |
| periodic `mode.attenuation_constant` | `mode.alpha` (inverse metres, unchanged units) |
| periodic `plot_dispersion(f, neff)` | `fem.plot_dispersion(f, neff, connect=False)` |
| `visualize(..., mesh_overlay=..., ex=True)` | `visualize(..., mesh=..., component="Ex")` |
| `backend="python"` / `"cython"` / `"cuda"` | `backend="cpu"` / `"cpu"` / `"gpu"` |
| `eigensolver="arnoldi"`, `max_restarts=` | `eigensolver="sparse"`, `max_iterations=` |
| native viewers, `transmission-line-calculator` | `result.show()`, `fem view`; calculator removed |

### Behaviour changes

- Scalar numeric controls reject numeric strings, booleans and arrays; mesh
  connectivity must be exact in-range integers.
- Result archives use the `fem-results` 1.0 envelope; 1.x archives are not read.
- Waveguide solvers now reject zero relative permittivity entries, like the
  periodic solvers (both share one internal `DiagonalMaterial`).
- `fem.plot_dispersion` labels modes from zero, matching mode indices.
