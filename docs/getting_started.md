# Getting started

FEM supports Python 3.11–3.13 on Windows, Linux and macOS. FEM itself ships as a
pure-Python wheel. Its dependencies include Gmsh, HDF5, PyVista and PySide6.
On Linux, Gmsh can also require the system OpenGL utility library (libGLU).

## Install

```sh
git clone https://github.com/SolverNotConverging/Electromagnetics-FEM.git
cd Electromagnetics-FEM
python -m pip install -e .
```

If you use uv, run `uv sync --locked` from the checkout and prefix commands with
`uv run`.

See the acceleration guide for the optional NVIDIA CUDA and MKL PARDISO extras.
[CPU and GPU acceleration](acceleration.md)

## First solve

```python
import fem

solver = fem.ModeSolver2D(frequency=10e9, x_range=22.86e-3, y_range=10.16e-3)
solver.mesh("Normal")
modes = solver.solve(num_modes=1, direction="forward", backend="cpu")
print(modes.neff)
modes.save("modes.h5")
modes.show()
```

This model is a vacuum-filled WR-90 waveguide with PEC walls. At 10 GHz, the
fundamental mode has an effective index of about 0.755. Dimensions are in metres
and frequency is in hertz. The `mesh("Normal")` call selects the initial mesh
preset. If you omit it, `solve()` builds the initial mesh using the defaults.

## Run examples

Run these scripts from the repository root.

```sh
python examples/waveguide/1d_parallel_plate_waveguide.py
python examples/periodic/2d_uniform_cell.py
```

Each simulation saves an HDF5 archive under
`examples/<family>/outputs/<example>/` before opening the viewer. Scripts in a
family's `post_processing/` directory reopen these archives after the
corresponding simulation has run.

## Solver output

Each assembled field system prints its backend, element and quadrature orders, element
count, and degrees of freedom before the linear solve or eigensolve. `field_dofs`
counts the full field basis. `free_field_dofs` counts the independent field
unknowns after constraints and reductions. In antenna solves, `system_unknowns`
also includes the coupled port variables. For antenna and scattering, `elements`
includes the PML and `physical_elements` counts the interior mesh. Frequency
sweeps report the frequency in Hz, and separate polarization solves are labelled.

## View results

Use `result.show()` for interactive inspection and `result.plot()` for a
scripted plot. Depending on the family and field selection, `plot()` returns a
Matplotlib figure or a PyVista plotter. The solver guides list the options.

The viewer starts with **Mesh** and **Material** enabled. Toggle them to control
the overlays, and use **Reset view** to fit the current selection. Modal viewers
offer field components and vectors, and sweeps add a frequency selector.

Call `fem.load(path)` to reopen an archive in Python. You can also open or
inspect it from the command line.

```sh
fem view modes.h5
fem inspect modes.h5
fem info
```

For a batch run, save the archive and omit `show()`. Use `fem inspect` to print
the result type and available summary fields without opening the viewer.
