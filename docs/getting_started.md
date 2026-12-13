# Getting started

FEM supports Python 3.11–3.13 on Windows, Linux and macOS. FEM itself ships as a
pure-Python wheel. Its dependencies include Gmsh and HDF5. The optional
`viewer` extra installs PyVista, PyVistaQt and PySide6.
On Linux, Gmsh can also require the system OpenGL utility library (libGLU).

## Install

```sh
git clone https://github.com/SolverNotConverging/FEM.git
cd FEM
python -m pip install -e ".[viewer]"
```

If you use uv, run `uv sync --locked --extra viewer` from the checkout and
prefix commands with `uv run --extra viewer`. For batch solves and archive
inspection, install the core with `python -m pip install -e .` and omit the
`show()` call below. For scripted PyVista plots or VTK export without Qt,
install `python -m pip install -e ".[vtk]"`.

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

The interactive window requires a Qt display and OpenGL support. Use the
same controls for a new result with `result.show()` or an archive with
`fem.show("modes.h5")`. Keep a sweep archive in place while browsing it.
The viewer opens the first case and reads further cases on demand.

Use **Mesh** and **Material** to control
the overlays, and use **Reset view** to fit the current selection. Modal viewers
offer field components and vectors. In a sweep, select a field component to
enable the case selector for frequencies or wavevectors.

For antenna results, choose **3D far field** and toggle **Show structure**.
To compare radiation in different planes, select **1D polar cut** and choose
**XY**, **XZ**, **YZ** or a **Custom** azimuth. The antenna workbench and
the standalone viewer use the same pattern controls.

For scattering results, select **RCS**. Toggle **Show structure** to see a
scaled view of the target and **Incident wave** to see the direction the wave
travels. Both controls work on 2D polar plots and 3D surfaces.

### Compare fields and inspect a solve

- Choose **Solve details** to inspect the method, convergence status, residuals,
  refinement history and materials recorded for the current case. A fixed
  mesh has no refinement study. Check convergence before comparing results.
- On a colour map, choose **Lock colour scale** before changing the mode or
  frequency. The viewer remembers a separate range for each component,
  quantity and phase convention. Clear the lock to rescale to the displayed data.
- Choose **Probe / line cut** to pause playback and inspect the current field.
  Enter coordinates in metres. **Probe start** returns the nearest recorded
  sample. **Plot line** queries equally spaced points from start to end.
  **Save CSV** includes the requested positions, sample positions, offsets
  and values with units. The probe always returns the closest stored sample,
  even outside the mesh. Inspect offsets near interfaces or gaps, since that
  sample can lie across a boundary. Increasing the point count only samples
  the line more densely. Vector readouts use the phasor norm or the
  instantaneous norm shown during playback.
- For a waveguide or periodic frequency sweep, choose **Dispersion**. In an
  antenna **Frequency sweep** the frequency zoom carries over between dB and
  phase. Each vertical axis keeps its own limits. Radiation patterns and radar
  cross sections are computed in the background. Changing the view cancels
  an unfinished calculation.

Call `fem.load(path)` to reopen an archive in Python. You can also open or
inspect it from the command line.

```sh
fem view modes.h5
fem inspect modes.h5
fem info
```

For a batch run, save the archive and omit `show()`. Use `fem inspect` to print
the result type and available summary fields without opening the viewer.
