FEM periodic modes examples
===========================

Install FEM first (``pip install -e .``; see `getting started <../../docs/getting_started.md>`_).
The `user guide <../../docs/solvers/periodic.rst>`_ and
`API reference <../../docs/api/periodic.rst>`_ explain supported controls.

``show()`` opens the interactive viewer and needs a display.
Configure the periodic cell and call ``mesh()``. Call ``solve()`` at one frequency
or ``sweep()`` across a band, then save and open the result.

Recommended order
-----------------

Runtime depends on hardware and mesh size. Single solves are the starting point;
dispersion and band-structure scripts perform many eigenproblems and can take
substantially longer. 3D cases also require more memory.

1. `2d_uniform_cell.py <2d_uniform_cell.py>`_ — TEM effective index in a uniform 2D cell. Single solve.
2. `3d_uniform_cell.py <3d_uniform_cell.py>`_ — TE10 effective index in a uniform 3D cell. Single solve.
3. `2d_leaky_wave_antenna.py <2d_leaky_wave_antenna.py>`_ — The forward, nearly broadside leaky branch of a grounded slab. The example checks the complex index against mesh refinement and automatic PML on its open x+ face.
4. `3d_iris_loaded_waveguide_filter.py <3d_iris_loaded_waveguide_filter.py>`_ — An iris-loaded rectangular waveguide cell. Single solve.
5. `3d_leaky_wave_antenna.py <3d_leaky_wave_antenna.py>`_ — A dielectric rod with one PEC patch per z period, surrounded by air and transverse PML. Full-vector single solve.

The 3D antenna example uses a 6 mm by 4 mm dielectric rod (relative
permittivity 6), a 10 mm period, and a 4 mm by 3 mm metal patch on the
rod's upper face at 20 GHz. Edit the dimensions at the top of the script for
parameter changes. The search guess ``0.22 - 0.079j`` targets a fast-wave
branch directly inside the air light cone (``|Re(neff)| < 1``).
It prints the mode’s complex effective index, attenuation, PML energy fraction,
and space harmonics inside the air light cone, then saves ``results.h5`` and
opens the viewer. The automatic PML check compares absorber strengths on the
fixed mesh. Increase ``max_refinements`` to check the effective index across
physical mesh updates as well.

Run a script from this directory, or pass its path from the repository root.
Each single-frequency example saves ``outputs/<example>/results.h5``.

Dispersion sweeps
-----------------

Each example runs one frequency sweep and saves all mode fields and complex
effective indices to ``sweep.h5``. Select a frequency, mode, and **E** or **H** in the VTK viewer.
Use ``sweep.plot_dispersion()`` for the effective-index plot.

* `2d_uniform_cell_dispersion.py <2d_uniform_cell_dispersion.py>`_ follows
  the forward TEM wave through the zone edge near 10 GHz. The phase wraps
  from positive to negative while power stays positive. The script saves
  the tracked dispersion plot alongside the archive.
* `3d_uniform_cell_dispersion.py <3d_uniform_cell_dispersion.py>`_
* `2d_leaky_wave_antenna_dispersion.py <2d_leaky_wave_antenna_dispersion.py>`_
* `3d_iris_loaded_waveguide_filter_dispersion.py <3d_iris_loaded_waveguide_filter_dispersion.py>`_

Post-processing saved dispersion
--------------------------------

Set ``RESULT_FOLDER`` at the top of a script to the saved sweep folder.
It writes ``dispersion.png`` and opens the interactive viewer.

* `2d_plot_dispersion.py <post_processing/2d_plot_dispersion.py>`_
* `3d_plot_dispersion.py <post_processing/3d_plot_dispersion.py>`_

Backend selection
-----------------

The examples use automatic backend selection. FEM uses a GPU when CuPy, CUDA,
and cuDSS are available for the selected backend.

To view a saved run, open `view_result.py <post_processing/view_result.py>`_,
set ``RESULT_FOLDER`` to its output folder, and run the file in your editor.
Use ``RESULT_FILE`` to select the HDF5 result within that folder.
