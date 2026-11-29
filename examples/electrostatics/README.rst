FEM electrostatics examples
===========================

Install FEM first (``pip install -e .``; see `getting started <../../docs/getting_started.md>`_).
The `user guide <../../docs/solvers/electrostatics.rst>`_ and
`API reference <../../docs/api/electrostatics.rst>`_ explain supported controls.

Assign the materials, charges, and potentials before calling ``mesh()``.
Each example calls ``solve(max_refinements=2)``, saves the result, and opens the viewer.

Recommended order
-----------------

1. `1d_parallel_plate_capacitor.py <1d_parallel_plate_capacitor.py>`_ — Electrodes and a dielectric inclusion in a 1D capacitor. Single solve.
2. `1d_layered_capacitor.py <1d_layered_capacitor.py>`_ — Analytic energy for two dielectric layers. Single solve.
3. `2d_parallel_plate_space_charge.py <2d_parallel_plate_space_charge.py>`_ — Uniform space charge and an analytic potential check. Single solve.
4. `2d_embedded_electrode_anisotropic.py <2d_embedded_electrode_anisotropic.py>`_ — An embedded electrode and anisotropic dielectric. Single solve.
5. `3d_layered_capacitor.py <3d_layered_capacitor.py>`_ — Two dielectric layers in a tetrahedral mesh. Compare the plate charge with the analytical capacitance, then select E or D to inspect field arrows.

Run a script from this directory, or pass its path from the repository root.
Each example saves ``outputs/<example>/results.h5``.

Backend selection
-----------------

The examples use automatic backend selection. FEM uses a GPU when CuPy, CUDA,
and cuDSS are available for the selected backend.

To view a saved run, open `view_result.py <post_processing/view_result.py>`_,
set ``RESULT_FOLDER`` to its output folder, and run the file in your editor.
Use ``RESULT_FILE`` to select the HDF5 result within that folder.
