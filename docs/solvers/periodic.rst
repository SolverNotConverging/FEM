FEM Periodic Mode Solver
========================

.. contents:: On this page
   :local:
   :depth: 2

First example
-------------

After ``pip install -e .`` (see `getting started <../getting_started.md>`_), run from
the repository root::

    python examples/periodic/2d_uniform_cell.py

The computed TEM effective index should be close to 1.5. The interactive viewer opens the completed result.

This example opens the interactive viewer when calling ``show()``.
For numerical runs without windows, omit ``show()`` or the plotting call;
FEM results also offer ``plot()`` for static figures.

Open the `first example <../../examples/periodic/2d_uniform_cell.py>`_ to change
geometry and controls. The `example index <../../examples/periodic/README.rst>`_
provides a learning order and more physical problems. Scripts run from any working directory once FEM is installed.

Scripts that save results write to ``examples/periodic/outputs/<example>/``.

Working with the solver
-----------------------

The 2D solver defaults to quadratic scalar triangles. The 3D solver uses
20-function second-order Nédélec tetrahedra with two tangential functions
per edge and per face. The periodic map pairs both edge and face traces.
Set ``mesh(element_order=1)`` for first order in either dimension.

Place a transverse absorber with ``add_pml(thickness="auto", sigma_max="auto",
direction="x+")`` above a grounded slab. Use ``direction="all"`` on a rod
that radiates through all four transverse faces. A 2D x-z cell supports
x− and x+. A 3D cell also supports y− and y+. The z faces form the Bloch
pair. Add the geometry first and leave vacuum between it and the PML.
The `modal PML convergence check <../adaptivity.rst#automatic-pml-for-effective-index-solves>`_
records the sensitivity of each returned complex index.

Compare lossless and lossy TEM propagation with the homogeneous-medium solution::

    python benchmarks/analytical/uniform_periodic_medium.py --check

The `benchmark guide <../../benchmarks/README.md>`_ explains the analytical
complex effective index, passive attenuation, and output tables and plots.

1. Construct the solver with keyword arguments and physical lengths in metres.
2. Add geometry, material properties, and boundary or excitation conditions.
3. Choose an initial mesh with ``mesh("Fine")`` or use the default ``Normal``. See the `nine presets and adaptive marking rules <../adaptivity.rst>`_.
4. Call ``solve(...)`` to generate the mesh automatically and adapt it. Set ``max_refinements=0`` for a fixed mesh.
5. Inspect diagnostics, then call ``show()``, ``plot()``, or ``save(path)`` explicitly.


Workflow
--------

.. code-block:: python

    import fem

    dielectric = fem.Material(name="uniform dielectric", epsilon=2.25)
    solver = fem.PeriodicModeSolver2D(frequency=10e9, x_range=.02, z_range=.005,
                                      background_material=dielectric)
    solver.mesh("Normal")
    result = solver.solve(num_modes=1, neff_guess=.66, direction="forward", max_refinements=2)
    result.save("periodic.h5")
    loaded = fem.load("periodic.h5")
    figure = loaded.plot(component="Ey", mode=0)
    loaded.show()

``solve()`` automatically meshes when needed and never saves or opens a window.
The adaptive defaults are two refinements and a relative tolerance of 0.05.
The example allows two adaptive refinements. Geometry edits invalidate
``mesh_data`` and ``result``; an automatic rebuild reuses explicit mesh settings.

``show()`` opens the interactive PyVista/Qt viewer (``fem view result.h5`` opens saved
archives). Saving and loading work without a display.

The field viewer offers **E** and **H** as VTK arrows. The 2D camera opens facing
the x-z plane with z increasing to the right and x increasing upward. Drag to rotate, Shift-drag to pan, or scroll to zoom.
**Reset view** restores the face-on view. Both 2D
and 3D cells display all three Cartesian components. For a 2D cell, the
samples lie in x-z and an out-of-plane field points along y. Select **Mesh**
or **Material** to see the cell geometry alongside the arrows.

Electromagnetic fields use ``exp(+i*omega*t)`` and guided propagation
``exp(-i*beta*z)``. Passive constitutive values have nonpositive imaginary
parts; forward attenuation is ``-Im(beta)``.

Select a mode and choose ``real`` or ``imag`` in the viewer. Click
**Animate phase** or set **Phase** in degrees to display the physical
Bloch field. Each frame multiplies the stored periodic envelope by
:math:`\exp[-i\beta(z-z_{\min})+i\omega t]`, including attenuation
across the cell. The colour and arrow scales are fixed during playback.
The same controls are available when viewing a saved result.

Reciprocity and forward Bloch modes
-----------------------------------

For the scalar and diagonal materials and transverse PMLs supported here,
the assembled polynomial in :math:`n=\beta/k_0` obeys

.. math::

   Q(n)=A_0+nA_1+n^2A_2,\qquad
   A_0^T=A_0,\quad A_1^T=-A_1,\quad A_2^T=A_2 .

Thus :math:`Q(-n)=Q(n)^T` and the complex roots occur in pairs :math:`n,-n`.
The identity holds with loss and with an asymmetric cell. The linear term
generally survives, so discarding it changes the spectrum.
``solve(direction="forward")`` selects modes from this quadratic solve using
real longitudinal power in the physical region. For evanescent modes it uses
decay towards increasing z. A forward-power mode can have negative real
effective index.

The `one-way check for the 2D grounded-slab example <../../benchmarks/periodic_forward_bloch.py>`_
computes a different, smaller eigenproblem. It eliminates the interior
degrees of freedom of the full-field cell matrix. If :math:`S` is the resulting
two-face matrix, set :math:`B=S_{LR}` and :math:`D=S_{LL}+S_{RR}`. Equilibrium
of face traces in adjacent cells gives

.. math::

   B^T u_{j-1}+D u_j+B u_{j+1}=0 .

Writing :math:`u_{j+1}=R u_j` gives :math:`B^T+D R+B R^2=0`. Cyclic
reduction finds the solution that decays towards increasing z. Its eigenvalues
are the right-decaying Bloch multipliers :math:`\lambda=\exp(-i\beta L)`.
The principal logarithm gives one Brillouin zone. For a lossless propagating
band, the multipliers lie on the unit circle. Selecting the outgoing
subspace then requires a limiting-absorption prescription or a power-based
split. The check below covers the strictly decaying antenna case and uses the
`López Sancho surface iteration <https://doi.org/10.1088/0305-4608/14/5/016>`_.

Run the one-way calculation on a fresh antenna mesh from the repository root.
Add ``--archive`` to repeat it on the mesh saved by the 2D grounded-slab example.

.. code-block:: console

    python benchmarks/periodic_forward_bloch.py

The check searches :math:`|n|\leq 1` at the cell frequency and compares
PML strengths 5 and 10 on the same mesh. It matches modes by the overlap of
the complex :math:`H_y` fields in the physical region. It reports the PML
energy fraction, the ratio of RMS :math:`|H_y|` in the outer and inner fifths
of the layer, and :math:`|\log(\lambda_{10}/\lambda_5)|`. For this antenna,
the screen requires positive resolved power, overlap of at least 0.9, a
layer ratio at most 1.02 at both strengths, and a log shift at most 0.02.
These are example tolerances. The energy fraction alone can miss roots
that move with the absorber, and a local field maximum can occur in a
physical leaky mode. `Zhu and Lu analyze the spectrum of a PML-terminated
slab <https://doi.org/10.1364/JOSAA.30.002090>`_.

An independent check can remove the layer entirely. At the upper vacuum
boundary, the outgoing Fourier harmonic :math:`h_m` satisfies

.. math::

   \partial_x h_m=-i k_{x,m}h_m,\qquad
   k_{x,m}^2=k_0^2-(\beta+2\pi m/L)^2 .

Choose the square-root branch by outgoing radiation or transverse decay
at real phase constant and continue it to complex :math:`\beta`. At 20 GHz
and nominal 0.27 mm mesh size, this boundary gave
:math:`n=-0.013467-0.090917i` using harmonics :math:`m=-14,\ldots,14`.
The one-way calculation with PML strength 15 agreed to
:math:`1.9\times10^{-6}` in complex effective index at that mesh size.

Persistence and API
-------------------

Results use the ``fem-results`` HDF5 envelope, schema ``1.0``. Old archives
are rejected. Loading supports inspection, plotting, and saving, not solver
restart or Python callback restoration. Mode indices are zero-based.

See the `API reference <../api/periodic.rst>`_ for supported configuration,
results, units, defaults, and exceptions. Run bundled examples from the repository
root with ``python examples/periodic/<example>.py``.

See the `family example index <../../examples/periodic/README.rst>`_
for learning order, output locations, and viewer requirements.

Frequency sweeps
----------------

For geometry sweeps at a fixed frequency, see the
`dielectric image-line perturbation pilot <image_line_pilot.rst>`_. It compares
one- and two-strip cells and extracts leakage along constant-beta contours.

The ``_dispersion.py`` examples call ``solver.sweep(frequencies=..., num_modes=...)``.
The highest frequency sets the wavelength target. Adaptation also samples the band centre when the budget permits. The solver reassembles the
operators on its final physical mesh for each lower frequency. The sweep stores mode sets in ascending frequency order.

.. code-block:: python

    sweep = solver.sweep(frequencies=frequencies, num_modes=1, direction="forward", max_refinements=2)
    sweep.save("sweep.h5")
    sweep.show()

The viewer opens on **E**. Select a frequency, mode, and **E** or **H** to inspect the field. Reopen the same viewer with ``fem.load("sweep.h5").show()``.
Use ``sweep.plot_dispersion()`` to obtain a Matplotlib figure for export.

``sweep.frequencies`` gives the frequencies in Hz. Each row of ``sweep.neff``
contains the complex effective indices at that frequency.
The real and imaginary panels use unconnected scatter markers. Mode numbers
refer to the returned order at each frequency; modes can exchange places, so
points are not joined across frequencies.
