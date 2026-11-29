FEM waveguide modes examples
============================

Install FEM first (``pip install -e .``; see `getting started <../../docs/getting_started.md>`_).
The `user guide <../../docs/solvers/waveguide.rst>`_ and
`API reference <../../docs/api/waveguide.rst>`_ explain supported controls.

Configure the geometry and materials, then call ``mesh()``. Use ``solve()`` for
one frequency or ``sweep()`` for a frequency band. Both return a result you
can save and open in the viewer.

Recommended order
-----------------

Start with a single frequency to inspect the modes. The dispersion examples
repeat the calculation across a frequency band.

1. `1d_parallel_plate_waveguide.py <1d_parallel_plate_waveguide.py>`_ — 1D modes and analytic cutoff checks. Single solve.
2. `2d_rectangular_waveguide.py <2d_rectangular_waveguide.py>`_ — Second-order vector elements and the TE10 cutoff. Single solve.
3. `1d_dielectric_slab.py <1d_dielectric_slab.py>`_ — Guided modes in a dielectric slab. Single solve.
4. `2d_leaky_slab.py <2d_leaky_slab.py>`_ — A rectangular core leaks through a finite silica buffer into a high-index substrate terminated by a PML. Single solve.
5. `2d_copper_microstrip.py <2d_copper_microstrip.py>`_ — A copper microstrip with a surface-impedance boundary. Single solve.
6. `2d_circular_optical_fibre.py <2d_circular_optical_fibre.py>`_ — A circular step-index glass fibre at a vacuum wavelength of 1 µm. The two polarizations of its fundamental mode have nearly equal effective indices between the cladding and core indices. Select ``Ex`` and ``Ey`` in the viewer to compare their transverse electric components.

Run a script from this directory, or pass its path from the repository root.
Each single-frequency example saves ``outputs/<example>/results.h5``.
Set the output folder in `view_result.py <post_processing/view_result.py>`_ to reopen the saved fields.

Higher-order modes and symmetry
--------------------------------

These are simple geometry / mesh / solve / show scripts. Each solves 24 modes
at 60 GHz and prints the effective index, polarization, irrep, and mirror partner.
Use the viewer's mode selector to inspect each mode and its field components.

* `2d_square_waveguide.py <2d_square_waveguide.py>`_ solves a 20 mm square PEC
  guide with ``track_modes=True`` and the default tracking options.
* `2d_cylindrical_waveguide.py <2d_cylindrical_waveguide.py>`_ solves a circular
  PEC guide of radius 10 mm. A clipped conductor fills the model corners. It
  demonstrates a partial ``track_options={"degeneracy_tolerance": 1e-3}``
  configuration; omitted settings keep their defaults.

From the repository folder::

    python examples/waveguide/2d_square_waveguide.py
    python examples/waveguide/2d_cylindrical_waveguide.py

Change ``num_modes`` to request more or fewer modes. Both examples use
second-order elements and adaptive refinement. The detected C8v subgroup in the
circular example is a finite subgroup of the circle's continuous symmetry.
The `tracking API reference <../../docs/api/waveguide.rst>`_ documents every
``track_options`` key and its default. Set ``track_modes=False`` to disable
tracking, or omit ``show()`` for a headless run.

Dispersion sweeps
-----------------

Each example runs one frequency sweep and saves all mode fields and complex
effective indices to ``sweep.h5``. Waveguide results open on **E** with **Mesh** and **Material** enabled.
Select a frequency and field component to inspect an individual mode.

* `1d_parallel_plate_waveguide_dispersion.py <1d_parallel_plate_waveguide_dispersion.py>`_
* `1d_dielectric_slab_dispersion.py <1d_dielectric_slab_dispersion.py>`_
* `2d_rectangular_waveguide_dispersion.py <2d_rectangular_waveguide_dispersion.py>`_
* `2d_leaky_slab_dispersion.py <2d_leaky_slab_dispersion.py>`_
* `2d_copper_microstrip_dispersion.py <2d_copper_microstrip_dispersion.py>`_

Post-processing saved dispersion
--------------------------------

Set ``RESULT_FOLDER`` at the top of a script to the saved sweep folder.
It writes ``dispersion.png`` and opens the interactive viewer.

* `1d_plot_dispersion.py <post_processing/1d_plot_dispersion.py>`_
* `2d_plot_dispersion.py <post_processing/2d_plot_dispersion.py>`_

Backend selection
-----------------

The square and cylindrical waveguide examples request the CPU backend. Other
examples use automatic backend selection. FEM uses a GPU when CuPy, CUDA,
and cuDSS are available for the selected backend.

To view a saved run, open `view_result.py <post_processing/view_result.py>`_,
set ``RESULT_FOLDER`` to its output folder, and run the file in your editor.
Use ``RESULT_FILE`` to select the HDF5 result within that folder.
