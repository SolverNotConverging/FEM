# FEM

Finite-element electromagnetic solvers for antennas, electrostatics, guided waves,
cavity resonances, periodic structures and scattering. FEM uses conforming meshes and supports
material interfaces, full-vector fields and adaptive refinement. It is a
pure-Python package with shared CPU/GPU sparse solvers and an interactive
PySide6/PyVista result viewer. The [antenna workbench](#antenna-workbench)
lets you build, mesh and simulate a model, then export it as Python.

```python
import fem

fr4 = fem.Material(name="FR-4", epsilon=4.4 * (1 - 0.02j))  # lossy dielectric, tan(delta) = 0.02
copper = fem.materials.copper                                # surface-impedance conductor

solver = fem.ModeSolver2D(frequency=10e9, x_range=(-6e-3, 6e-3), y_range=(-35e-6, 6e-3),
                          boundary=fem.materials.PEC)
solver.add_rectangle(x_range=(-6e-3, 6e-3), y_range=(0, 1.6e-3), name="substrate", material=fr4)
solver.add_rectangle(x_range=(-6e-3, 6e-3), y_range=(-35e-6, 0), name="ground", material=copper)
solver.add_rectangle(x_range=(-1.5e-3, 1.5e-3), y_range=(1.6e-3, 1.635e-3), name="strip", material=copper)
# Use smaller triangles around the copper strip edges to sample the fringing field.
solver.mesh("Fine")
modes = solver.solve(num_modes=1, direction="forward", max_refinements=2)

print(f"neff = {modes[0].neff:.4f}, loss = {modes[0].alpha * 8.686:.1f} dB/m")
modes.save("microstrip.h5")
modes.show()  # fields, mesh and material regions
```

This quasi-TEM microstrip mode has `neff ≈ 1.887 - 0.020j` and about 36 dB/m of
dielectric plus copper loss.

All solvers default to quadratic geometry (Q2). Use `solver.mesh(geometry_order="Q1")`
for straight edges and flat faces or `solver.mesh(geometry_order="Q3")` for cubic
geometry. Set the field order separately with `element_order`. See the
[geometry settings](docs/conventions.md#geometry-order) for details.

## Solvers

| Class | Problem | Guide | Examples |
|---|---|---|---|
| `fem.ElectrostaticSolver` | Potentials, fields, charges and energies with dielectric interfaces and charge densities | [Guide](docs/solvers/electrostatics.rst) | [Examples](examples/electrostatics/README.rst) |
| `fem.ModeSolver1D`, `fem.ModeSolver2D` | Guided modes and complex effective indices of slabs and cross-sections | [Guide](docs/solvers/waveguide.rst) | [Examples](examples/waveguide/README.rst) |
| `fem.EigenfrequencySolver2D`, `fem.EigenfrequencySolver3D` | Cavity resonances, radiative and material loss, and Bloch bands | [Guide](docs/solvers/eigenfrequency.rst) | [Examples](examples/eigenfrequency/README.rst) |
| `fem.PeriodicModeSolver2D`, `fem.PeriodicModeSolver3D` | Bloch modes of 2D/3D periodic cells, including leaky structures | [Guide](docs/solvers/periodic.rst) | [Examples](examples/periodic/README.rst) |
| `fem.ScatteringSolver2D`, `fem.ScatteringSolver3D` | Plane-wave fields and bistatic RCS for 2D TE/TM and 3D targets | [Guide](docs/solvers/scattering.rst) | [Examples](examples/scattering/README.rst) |
| `fem.AntennaSolver3D` | Numerical waveguide and discrete ports, active S-parameters, directivity, gain and realized gain | [Guide](docs/solvers/antenna.rst) | [Examples](examples/antenna/README.rst) |

## Following a mode

Use `tracking=True` on a modal sweep, or pass a previous result as
`reference=` to continue a branch at another frequency. For example,
`solver.solve(frequency=10.1e9, num_modes=1, reference=modes)` continues the
microstrip solution above. A saved case loaded with `fem.load` works too.

Use `case.by_id(i)` for a resolved eigenvector and `case.branch_fields(i)`
for the continuous field through a degenerate subspace. Periodic propagation
uses the first Brillouin zone by default. See the
[mode tracking guide](docs/conventions.md#mode-identity) for selection,
phase alignment and port references.

## Install

For the example above, install FEM with the optional interactive viewer.

```sh
git clone https://github.com/SolverNotConverging/FEM.git
cd FEM
python -m pip install -e ".[viewer]"
```

Use `python -m pip install -e .` for batch solves and archive inspection.
The `vtk` extra supports scripted PyVista plots and VTK export without Qt.

For GPU acceleration, choose one CUDA extra to match your NVIDIA runtime. Both
install CuPy and cuDSS and require a compatible GPU and driver. The `pardiso`
extra installs PyPardiso and Intel oneMKL for sparse CPU solves on x86-64 Windows
and Linux.

```sh
python -m pip install -e ".[cuda12]"  # CUDA 12
python -m pip install -e ".[cuda13]"  # CUDA 13
python -m pip install -e ".[pardiso]"
python -m pip install -e ".[sparta]"  # ARM64 CPU and Apple Metal
```

With `backend="auto"` small problems stay on CPU. Larger sparse solves use
available accelerators according to system size, architecture and memory.
Use `scipy`, `pardiso`, `cuda-hybrid`, `cuda-resident`, `sparta-cpu` or
`sparta-metal` to require a particular path. Check `result.solve_info` for
the method that ran.
[CPU/GPU acceleration guide](docs/acceleration.md)

FEM supports Python 3.11–3.13 on Windows, Linux and macOS.
Try `python examples/waveguide/1d_parallel_plate_waveguide.py`.

## Antenna workbench

Run `fem gui` for a blank antenna or start with the
[microstrip-fed patch](examples/antenna/launch_gui.py) from the repository root.

```sh
python examples/antenna/launch_gui.py
```

Choose a material, then place a parameterised object. The radiation box,
PML and far-field monitor follow the geometry. In this example a 3 mm strip
feeds an inset patch on FR-4. The orange grid shows the unshielded port at
the edge of the board.

![Antenna workbench with the microstrip port selected at the board edge](shared_images/antenna-workbench.png)

1. Select **Ports → Feed** and calculate the [port modes](shared_images/antenna-port-mode.png)
   at 2.45 GHz. This preview only solves the cross-section.
2. Press **F6** to inspect the [3D mesh](shared_images/antenna-mesh.png).
   Compare meshes and choose the mesh and solver backend in **Study**.
3. Press **F5** and choose an HDF5 file. The example sweeps five frequencies
   from 2.35 to 2.55 GHz. Use **File → Export Python** to reproduce the study.

The [workbench Results tab](shared_images/antenna-workbench-results.png)
and standalone viewer both offer **3D far field** and
**1D polar cut**. Toggle **Show structure** to see the antenna inside the
pattern, or select **XY**, **XZ**, **YZ** or a custom azimuth for a cut.

| 3D directivity with the antenna overlaid | XZ cut at 2.45 GHz |
| --- | --- |
| [![Directivity of the simulated patch with the structure visible](shared_images/antenna-far-field.png)](shared_images/antenna-far-field.png) | [![Polar plot of directivity through the feed axis](shared_images/antenna-polar-cut.png)](shared_images/antenna-polar-cut.png) |

These screenshots use the example's coarse mesh. Check convergence on
finer meshes before using the numbers for design. Reopen a project with
`fem gui patch.fem.json` or inspect a saved result with `fem view patch.h5`.
See the [workbench guide](docs/workbench.md) for port placement, material
models and mesh comparisons.

For a centre-fed wire antenna, choose **File → Round-wire dipole** or run
`fem gui --example dipole`. Its [cylindrical 50 Ω feed](shared_images/antenna-dipole-feed.png)
follows the wire radius and the gap between the two arms.

## Viewing results

With the `viewer` extra installed, call `show()` on a result or sweep to
inspect the fields and diagnostics.

```python
result.show()
```

Use **Component** to switch between the fields and outputs available for your
solver. **Mesh** and **Material** control the overlays. **Solve details**
shows the method, residuals and refinement history. Choose **Lock colour
scale** to compare cases, and **Probe / line cut** to inspect sample values
or save them as CSV. Sweeps add a frequency or wavevector selector.

Reopen a saved archive with `fem view result.h5` or
`fem.load("result.h5").show()`. For 3D scattering, use
`result.export_vtk("case.vtm")` to export a ParaView dataset with the
`vtk` or `viewer` extra.

**Copper microstrip waveguide.** The magnitude of `Ey` at 10 GHz, with the mesh
and material regions overlaid.

![Copper microstrip viewer showing Ey magnitude and the triangular mesh](shared_images/waveguide-microstrip.png)

**Copper sphere at 3 GHz.** Select **RCS** and use **Show structure** to see
the scaled sphere inside the bistatic scattering pattern. **Incident wave**
shows the direction of propagation, here along +X. This example reached its
two-refinement limit before the mesh converged.

![Copper sphere inside a translucent 3D RCS surface with a red arrow pointing along +X toward the sphere](shared_images/scattering-copper-sphere.png)

**Sectoral horn antenna.** Surface current at 10 GHz, selected from the
frequency sweep.

![Antenna viewer showing surface-current arrows on a sectoral horn](shared_images/antenna-sectoral-horn.png)

## Documentation

- [Getting started](docs/getting_started.md) and [conventions](docs/conventions.md)
- [Materials and shapes](docs/materials_and_shapes.rst), [adaptivity](docs/adaptivity.rst), [CPU/GPU acceleration](docs/acceleration.md)
- [CUDA versus SciPy benchmarks: RTX 4070 Laptop / i9](benchmarks/cuda_vs_scipy/README.md)
- API reference in [docs/api](docs/api/), [changelog](CHANGELOG.md)
- [Contributing](CONTRIBUTING.md), [tests](tests/README.rst), [benchmarks](benchmarks/README.md)

Build the HTML docs with `uv run --group docs sphinx-build -W docs docs/_build/html`.

## License

FEM is licensed under the [MIT License](LICENSE).
Dependencies retain their own licenses. Gmsh is
GPL-2.0-or-later and PySide6 is LGPL-3.0.
