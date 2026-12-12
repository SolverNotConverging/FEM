# FEM

Finite-element electromagnetic solvers for electrostatics, guided waves, periodic
structures and plane-wave scattering. FEM uses conforming meshes and supports
material interfaces, full-vector fields and adaptive refinement. It is a
pure-Python package with shared CPU/GPU sparse solvers and an interactive
PySide6/PyVista result viewer.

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
git clone https://github.com/SolverNotConverging/Electromagnetics-FEM.git
cd Electromagnetics-FEM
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

**3D copper-sphere scattering.** The bistatic radar cross section at 3 GHz.

![3D scattering viewer showing the bistatic RCS surface of a copper sphere](shared_images/scattering-copper-sphere.png)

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

FEM is [MIT licensed](LICENSE). Dependencies retain their own licenses; Gmsh is
GPL-2.0-or-later and PySide6 is LGPL-3.0.
