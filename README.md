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
| `fem.PeriodicModeSolver2D`, `fem.PeriodicModeSolver3D` | Bloch modes of 2D/3D periodic cells, including leaky structures | [Guide](docs/solvers/periodic.rst) | [Examples](examples/periodic/README.rst) |
| `fem.ScatteringSolver2D`, `fem.ScatteringSolver3D` | Plane-wave fields and bistatic RCS for 2D TE/TM and 3D targets | [Guide](docs/solvers/scattering.rst) | [Examples](examples/scattering/README.rst) |
| `fem.AntennaSolver3D` | Numerical waveguide and discrete ports, active S-parameters, directivity, gain and realized gain | [Guide](docs/solvers/antenna.rst) | [Examples](examples/antenna/README.rst) |

## Install

**CUDA is completely optional.** The standard installation supports all solvers
on the CPU and requires no NVIDIA GPU, CUDA toolkit, CuPy or cuDSS:

```sh
python -m pip install electromagnetics-fem
```

Only if you want NVIDIA GPU acceleration, install **one** optional CUDA extra:

```sh
python -m pip install "electromagnetics-fem[cuda12]"  # optional CUDA 12 support
python -m pip install "electromagnetics-fem[cuda13]"  # optional CUDA 13 support
```

Choose the extra matching your NVIDIA CUDA environment. Both extras install
CuPy and NVIDIA cuDSS for custom GPU-accelerated eigenvalue solving and accelerated
direct solves. The universal `py3-none-any` wheel includes the custom CUDA kernel
source; CuPy compiles it on first GPU use. A CPU installation needs no CUDA
dependencies or compiler. CUDA execution requires a compatible NVIDIA GPU and
driver; see [CPU/GPU acceleration](docs/acceleration.md) for requirements.

Select `backend="hybrid"` for GPU sparse factorization/Arnoldi and CPU Ritz
extraction, or `backend="gpu"` for resident CUDA Ritz extraction as well.
`backend="auto"` tries hybrid, then warns and falls back to CPU if unavailable.
The resident GPU eigensolver is used only when explicitly requested. Unavailable
explicit `hybrid` or `gpu` requests raise an error; `backend="cpu"` uses SciPy.
For scattering and antenna direct solves, both `gpu` and `hybrid` use cuDSS.
The antenna solver computes its 2D port modes on the CPU.

In our own [hybrid versus resident GPU benchmark](benchmarks/resident_periodic_3d/README.md), the two paths achieved
very similar eigenvalue-stage times for the tested small Ritz systems.
The dense Ritz matrix is quick to solve on CPU, so moving that step to GPU gives
little benefit; hybrid was often faster. This is why `auto` prefers hybrid.
Results depend on the problem, subspace size and hardware.

For a source checkout, use `python -m pip install -e .` or
`python -m pip install -e ".[cuda12]"` (alternatively `cuda13`). Supported Python
versions are 3.11–3.13 on Windows, Linux and macOS; CUDA support is platform dependent.

Then run an example: `python examples/waveguide/1d_parallel_plate_waveguide.py`.

## Viewing results

Each solver has a dedicated results view in the VTK-based FEM viewer. Call
`show()` on a result or sweep to open it.

```python
result.show()
```

Use **Component** to switch between the fields and outputs available for your
solver. The **Mesh** and **Material** toggles control overlays, and sweeps add a
frequency selector. Reopen a saved archive with `fem view result.h5` or
`fem.load("result.h5").show()`. For 3D scattering, use
`result.export_vtk("case.vtm")` to export a ParaView dataset.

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
