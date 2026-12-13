Antenna examples
================

Interactive workbench
---------------------

Run `launch_gui.py <launch_gui.py>`_ to open the **Microstrip-fed patch**
as a new, unsaved antenna project. Install the viewer dependencies once
and launch the workbench from the repository root.

.. code-block:: console

   python -m pip install -e ".[viewer]"
   python examples/antenna/launch_gui.py

To try the **Round-wire dipole**, run the command below or choose it from
the **File** menu. Select **Feed** to inspect the cylindrical 50 Ω port.
Its radius and end faces follow the arm geometry. The workbench sizes the
domain automatically and uses the same dimensions and sweep as `dipole.py <dipole.py>`_.

.. code-block:: console

   python examples/antenna/launch_gui.py --example dipole

Edit the parameters, inspect the feed modes and build a mesh before starting
the study. Use **File → Save** to keep a copy. To reopen a saved antenna
project, pass its filename to the launcher.

.. code-block:: console

   python examples/antenna/launch_gui.py my_patch.fem.json

From another directory, use the full path to the launcher. Relative project
paths start in your current directory.

Simulation scripts
------------------

Run one of the four scripts below from the repository root. Each sweeps five frequencies and opens
the shared result viewer. Select a frequency to inspect the fields and radiation
pattern on the final shared mesh.
Each sweep saves its fields and network data to ``outputs/<example>/sweep.h5``.
The dipole uses a fixed first-order mesh with the ``Extremely coarse`` preset.
The feed still sets a local size across the 4 mm gap. The microstrip patch starts
with the same preset, allows one mesh update, and monitors reflection magnitude
at the highest frequency with an absolute tolerance of 0.01. The through guide
starts with ``Normal`` and allows eight updates. The horn starts with
``Extra coarse`` first-order elements and allows two updates. Both use a
normalized field-residual tolerance of 0.02.
The solver also checks convergence of the absorbing layer within the same budget.
Lower frequencies reuse the resulting mesh. All four examples surround the
physical box with a five-layer PML.

* `Through waveguide <through_waveguide.py>`_ sweeps a dielectric-filled
  two-port line from 7 to 9 GHz. It seeds the input channel with the 9 GHz port solution and saves the network and a frequency-response plot.
* `Microstrip patch <microstrip_patch.py>`_ launches the fundamental microstrip
  mode at the board edge using a 45 × 20 mm numerical aperture. The line
  is unshielded. A continuous copper strip feeds an inset
  in the copper patch above a finite copper ground plane. The FR-4 substrate
  uses relative permittivity 4.4 and loss tangent 0.02. The example reports
  the port effective index, input reflection and broadside realized gain from 2.35 to 2.55 GHz.
* `Sectoral horn <sectoral_horn.py>`_ launches a mode in a straight
  throat and reports boresight realized gain from 9 to 11 GHz.
* `Dipole <dipole.py>`_ excites two round PEC arms through a cylindrical
  50-ohm gap port over a band of approximately 270 to 330 MHz. Select **Surface current** and **Animate phase** to view
  the RF current along both arms.

The `solver guide <../../docs/solvers/antenna.rst>`_ describes port rank,
drive normalization, phase controls and the near-field to far-field transform.

To view a saved run, open `view_result.py <post_processing/view_result.py>`_,
set ``RESULT_FOLDER`` to its output folder, and run the file in your editor.
Use ``RESULT_FILE`` to select the HDF5 result within that folder.
