Periodic Mode Solver
====================

.. contents:: On this page
   :local:
   :depth: 2

Overview
--------

``fem.PeriodicModeSolver2D`` and ``fem.PeriodicModeSolver3D`` compute complex
Floquet–Bloch propagation constants :math:`\beta = k_0 n_{\text{eff}}` and
periodic field envelopes in a single unit cell repeated periodically along
:math:`z` with period :math:`L`. They model closed periodic waveguides
(iris-loaded filters, corrugated guides) and open leaky-wave structures
terminated with transverse perfectly matched layers (PMLs).

- ``PeriodicModeSolver2D`` solves 2D :math:`(x, z)` unit cells for decoupled
  TE, TM, or both polarizations.
- ``PeriodicModeSolver3D`` solves 3D :math:`(x, y, z)` unit cells with
  full-vector tetrahedral edge elements.

All lengths are in metres, frequencies in hertz, and constitutive parameters are
relative. Fields use :math:`\exp(+i\omega t - i\beta z)` with periodic envelope
:math:`\mathbf{u}(x, y, z + L) = \mathbf{u}(x, y, z)`; passive forward
attenuation is :math:`\alpha = -\operatorname{Im}(\beta)` in Np/m.

First example
-------------

This 2D unit cell solves the fundamental forward Bloch mode of a 20 mm wide,
5 mm long dielectric-filled (:math:`\varepsilon_r = 2.25`) PEC cell at 10 GHz:

.. code-block:: python

    import fem

    dielectric = fem.Material(name="uniform dielectric", epsilon=2.25)
    solver = fem.PeriodicModeSolver2D(
        frequency=10e9, x_range=0.02, z_range=0.005,
        background_material=dielectric, boundary=fem.materials.PEC,
    )
    solver.mesh("Normal")
    modes = solver.solve(
        num_modes=1, neff_guess=1.5, direction="forward",
        max_refinements=2, backend="auto",
    )

    print(f"neff = {modes[0].neff:.6f}, alpha = {modes[0].alpha:.3e} Np/m")

    modes.save("periodic.h5")
    loaded = fem.load("periodic.h5")
    loaded.show()

Step-by-step walkthrough
~~~~~~~~~~~~~~~~~~~~~~~~

1. **Create the solver:** ``PeriodicModeSolver2D(frequency=10e9, x_range=0.02, z_range=0.005, ...)``
   creates a 2D :math:`x\text{–}z` cell with transverse span 20 mm, periodic
   length :math:`L = 5` mm along :math:`z`, PEC walls on :math:`x`, and a
   uniform dielectric with :math:`\varepsilon_r = 2.25`.
2. **Build the periodic mesh:** ``mesh("Normal")`` generates a triangular mesh
   with matching periodic nodes on the :math:`z_{\min}` and :math:`z_{\max}`
   faces using quadratic scalar elements by default.
3. **Solve the quadratic Bloch eigenproblem:** ``solve(num_modes=1, neff_guess=1.5, direction="forward", ...)``
   solves for the complex effective index nearest 1.5, selects the forward
   branch by physical power flow, and runs up to two adaptive refinement passes.
   For this uniform TM TEM mode, :math:`n_{\text{eff}} = \sqrt{2.25} = 1.5`.
4. **Inspect, save, and display:** ``modes[0]`` provides ``neff``, ``beta``,
   ``alpha``, ``residual``, and ``fields``. ``save(...)`` writes an HDF5
   archive, ``fem.load(...)`` reopens it, and ``show()`` opens the interactive
   viewer with Bloch phase animation.

Workflow
--------

Every periodic simulation follows five stages:

1. **Construct** ``fem.PeriodicModeSolver2D`` or ``fem.PeriodicModeSolver3D``
   with frequency, cell dimensions (``z_range`` is the periodic axis),
   background material, and exterior transverse boundary.
2. **Build the unit cell** using ``add_geometry``, ``add_rectangle``,
   ``add_circle``, ``add_polygon`` (2D), or ``add_box``, ``add_sphere``,
   ``add_cylinder`` (3D). Add optional ``add_mesh_refinement`` and transverse
   ``add_pml`` for radiating/leaky structures.
3. **Discretize** with ``mesh("Normal")`` (or another preset / explicit size),
   or let ``solve()`` build the mesh automatically.
4. **Solve or sweep** with ``solve(...)`` at one frequency or
   ``sweep(frequencies=...)`` for Brillouin/dispersion diagrams.
5. **Post-process** via ``modes[i]``, ``plot(...)``, ``plot_dispersion()``,
   ``save(...)``, and ``show()``.

Geometry edits invalidate ``mesh_data`` and ``result``; remeshing invalidates
``result``. ``solve()`` and ``sweep()`` never save files or open windows
automatically.

Key API
-------

.. list-table:: Important solver and result API
   :header-rows: 1
   :widths: 24 38 38

   * - Function / Method
     - Arguments and defaults
     - Usage
   * - ``PeriodicModeSolver2D``
     - ``frequency``, ``x_range``, ``z_range``, ``polarization='both'``,
       ``background_material=vacuum``, ``boundary=materials.PEC``
     - Create a 2D :math:`(x, z)` periodic unit-cell solver. ``polarization``
       accepts ``'TE'``, ``'TM'``, or ``'both'``.
   * - ``PeriodicModeSolver3D``
     - ``frequency``, ``x_range``, ``y_range``, ``z_range``,
       ``background_material=vacuum``, ``boundary=materials.PEC``
     - Create a full-vector 3D :math:`(x, y, z)` periodic unit-cell solver.
   * - ``add_geometry``
     - ``shape``, ``material``, ``name=None``, ``clip=False``
     - Place a bulk ``Material``, ``PEC``, or ``PMC`` shape in the unit cell.
       Shortcuts: ``add_rectangle``, ``add_circle``, ``add_polygon`` (2D);
       ``add_box``, ``add_sphere``, ``add_cylinder`` (3D).
   * - ``add_pml``
     - ``thickness='auto'``, ``order=3``, ``sigma_max=None``,
       ``direction='all'``, ``target_reflection=1e-4``,
       ``neff_relative_tolerance=0.01``, ``neff_absolute_tolerance=1e-5``,
       ``max_pml_checks=3``
     - Add a transverse PML on ``x-``/``x+`` (2D and 3D) or ``y-``/``y+`` (3D).
       The :math:`z` faces remain periodic. Place geometry first and leave
       vacuum between the structure and PML.
   * - ``add_mesh_refinement``
     - ``shape``, ``max_element_size``, ``name=None``
     - Refine elements locally inside a 2D or 3D shape.
   * - ``mesh``
     - ``preset=None``, ``max_element_size=None``, ``wavelength_elements=None``,
       ``element_order=2``, ``geometry_order=2``, ``quadrature_order=5``, ``geometry_tolerance=None``
       (plus ``pml_layers=3``, ``resolution=None`` in 2D; ``material_aware=True``
       in 3D)
     - Generate a periodic conforming mesh with matched master/slave :math:`z`
       faces. Pass ``element_order=1`` for first-order elements.
   * - ``solve``
     - ``neff_guess=None``, ``num_modes=4``, ``direction='forward'``,
       ``eigensolver='auto'``, ``backend='auto'``,
       ``eigensolver_tolerance=1e-10``, ``residual_tolerance=1e-8``,
       ``max_pml_fraction=0.5``, ``max_refinements=2``,
       ``adaptive_tolerance=0.05`` (3D also accepts ``ncv``, ``max_iterations``,
       ``divergence_tolerance=1e-3``)
     - Solve the quadratic Bloch eigenproblem and return ``PeriodicModeSet``.
       The 3D weak Gauss residual is an amplitude ratio. The norm of the
       Gauss defect is scaled by the sum of the Frobenius norms of the
       two weighted Gauss matrices times the field coefficient norm.
       The default of 0.001 is equivalent to a squared ratio of 0.000001.
   * - ``sweep``
     - ``frequencies``, ``max_refinements=2``, ``adaptive_tolerance=0.05``,
       ``adaptation_frequencies=None``, ``**solve_options``
     - Solve across ascending frequencies on a shared adapted mesh; returns
       ``PeriodicSweepResult``.
   * - ``modes.plot`` / ``sweep.plot_dispersion``
     - ``component=None``, ``quantity='real'``, ``mode=0`` /
       ``show=False``, ``connect=False``
     - Plot fields (Matplotlib for scalars, PyVista for ``'E vector'``/``'H vector'``)
       or unconnected scatter dispersion plots :math:`n_{\text{eff}}(f)`.
   * - ``modes.save`` / ``modes.show``
     - ``path`` / ``block=True``
     - Save to HDF5 (lazy-loaded on sweeps via ``fem.load(path)``) or open the
       interactive viewer.

For complete signatures, adaptivity controls (``configure_adaptivity``,
``configure_goal_convergence``, ``configure_mode_refinement``), and sweep
methods, see the `periodic API reference <../api/periodic.rst>`_ and
`materials and shapes <../materials_and_shapes.rst>`_.

Execution, formulation, and outputs
-----------------------------------

Mathematical formulation and discretization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Writing the electromagnetic field in Bloch form
:math:`\mathbf{E}(\mathbf{r}) = \mathbf{u}(\mathbf{r})\exp(-i\beta z)` with
:math:`\mathbf{u}` periodic across :math:`z_{\min}` and :math:`z_{\max}` yields
a quadratic eigenvalue problem in the complex effective index
:math:`n = \beta / k_0`:

.. math::

   Q(n)\,\mathbf{x} = \left(A_0 + n A_1 + n^2 A_2\right)\mathbf{x} = \mathbf{0} .

For the supported scalar and diagonal materials and transverse PMLs, the
matrices satisfy :math:`A_0^T = A_0`, :math:`A_1^T = -A_1`, and
:math:`A_2^T = A_2`, so :math:`Q(-n) = Q(n)^T` and roots occur in reciprocal
pairs :math:`(n, -n)` even with material loss or asymmetric unit cells.

- **Forward mode selection:** ``direction="forward"`` picks the branch with
  positive real longitudinal power in the physical (non-PML) region, or decay
  along :math:`+z` for evanescent modes. A forward-power mode can have a
  negative real effective index (backward-wave spatial harmonic).
- **Elements:** ``PeriodicModeSolver2D`` defaults to quadratic scalar triangles.
  ``PeriodicModeSolver3D`` defaults to 20-function second-order Nédélec
  tetrahedra (two tangential DOFs per edge and per face) with periodic pairing
  across both edge and face traces. Pass ``element_order=1`` to ``mesh()`` for
  first-order elements.
- **Materials:** Scalar and diagonal :math:`\boldsymbol{\varepsilon}_r` and
  :math:`\boldsymbol{\mu}_r`, plus ``materials.PEC`` and ``materials.PMC``.
- **Transverse PML:** ``add_pml(thickness="auto", sigma_max="auto", direction=...)``
  runs the `modal PML convergence check <../adaptivity.rst#automatic-pml-for-effective-index-solves>`_
  and records ``mode.pml_fraction`` and ``solve_info["pml_converged"]``.

Reciprocal cells and branch tracking
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The default ``fem.ModeSelection(brillouin_zone="first")`` reports modes in
:math:`-\pi/a \leq \mathrm{Re}\,\beta < \pi/a` for period :math:`a`.
The imaginary part is unchanged. Forward power can correspond to negative
phase advance. Direction comes from real longitudinal power or the decay
sign when power is reactive. Distinct polarizations can share a multiplier.

The solver reduces the target modulo :math:`2\pi/a` and searches one
reciprocal interval centred on that shift. This keeps a targeted edge mode
inside the search interval even if mesh error moves its two numerical copies
just outside the first zone. It evaluates the residual and refinement
estimator before folding. Pair ``mode.coefficients`` with ``mode.native_neff``
and ``mode.native_fields`` to inspect the original finite-element solution.

Use ``selection=fem.ModeSelection(brillouin_zone="extended")`` to target an
unfolded spatial harmonic. ``mode.folded_beta`` and ``mode.folded_fields``
describe the same physical field in the first zone. With
:math:`E=u\exp[-i\beta(z-z_{\min})]`, changing the propagation constant to
:math:`\beta'` multiplies the sampled periodic envelope by
:math:`\exp[-i(\beta-\beta')(z-z_{\min})]`. Discretization can shift the
numerical roots for different harmonics slightly.

.. code-block:: python

    first = solver.solve(num_modes=2, tracking=True)
    next_case = solver.solve(frequency=1.01*solver.frequency, num_modes=2, reference=first)
    print(next_case[0].direction, next_case[0].tracking.status)

The overlap uses physical samples outside the PML and includes longitudinal
phase. A branch can keep its ID across the zone boundary. Dispersion plots
break the real-index trace where adjacent phase samples differ by more than
:math:`\pi` to avoid drawing a line across the zone. The
`uniform-cell sweep <../../examples/periodic/2d_uniform_cell_dispersion.py>`_
shows this for a 10 mm cell with refractive index 1.5. The TEM wave reaches
the edge at :math:`f=c/(2na)\approx 9.993\,\mathrm{GHz}`.

An evanescent root can keep its ID on becoming propagating at cutoff.
``max_pml_fraction`` and ``max_pml_growth`` independently screen excessive
PML energy and net field growth at the outer faces. The same checks run on
the CPU and resident CUDA paths.

Execution, frequency sweeps, and acceleration
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **Adaptive refinement:** ``solve()`` defaults to ``max_refinements=2`` and
  ``adaptive_tolerance=0.05`` on the periodic residual estimator. Use
  ``configure_goal_convergence(...)`` to track convergence of complex
  :math:`n_{\text{eff}}` directly.
- **Frequency sweeps:** ``sweep(frequencies=...)`` can adapt near the band
  centre before adapting at the highest frequency. All returned cases use the
  final shared periodic mesh. ``sweep.plot_dispersion()`` shows unconnected
  markers by default. Set ``tracking=True`` on ``sweep`` to connect
  matching field branches. See `waveguide tracking <waveguide.rst>`_ for the available options.
- **CPU and GPU backends.** ``backend="auto"`` keeps small systems on CPU and
  checks accelerator availability and memory for larger sparse systems.
  Use ``backend="scipy"`` or ``backend="pardiso"`` for a specific CPU solver.
  Dense solves use CPU LAPACK. ``backend="cuda-hybrid"`` uses CPU Ritz
  extraction and ``backend="cuda-resident"`` uses CUDA Ritz extraction. See
  `CPU and GPU acceleration <../acceleration.md>`_.

Independent one-way Bloch verification
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For leaky periodic cells, an independent verification script
(`periodic_forward_bloch.py <../../benchmarks/periodic_forward_bloch/periodic_forward_bloch.py>`_)
eliminates interior cell DOFs to form a two-face transfer problem
:math:`B^T u_{j-1} + D u_j + B u_{j+1} = 0` and solves
:math:`B^T + D R + B R^2 = 0` via cyclic reduction for the right-decaying Bloch
multipliers :math:`\lambda = \exp(-i\beta L)`. Run it from the repository root
with ``python -m benchmarks.periodic_forward_bloch.periodic_forward_bloch`` (add ``--archive`` to run
on a saved 2D leaky-wave mesh). The
`verification report <../../benchmarks/periodic_forward_bloch/README.md>`_
describes the comparison with a Floquet-harmonic radiation boundary.

Outputs, visualization, and persistence
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``PeriodicModeSet`` supports indexing (``modes[0]``), iteration, ``modes.neff``,
``modes.beta``, and ``modes.by_polarization("TE" | "TM")``. Each ``PeriodicMode``
exposes ``index``, ``rank``, ``neff``, ``beta``, ``alpha``, ``pml_fraction``,
``residual``, ``fields`` (periodic envelope), and ``metadata``. Use the zero-based
``index`` for selection and the one-based ``rank`` for display.

**Field samples.** In 2D each triangle stores the field at its barycentre.
In 3D each tetrahedron stores a quadrature-weighted cell mean, labelled
``cell-mean`` in ``mode.fields.metadata["sampling"]``. The viewer locates the
mean at the cell centre. A quadratic field can have a different value at that
point. CPU and CUDA use the same sampling convention.

**Interactive viewer (``show()``):** Displays **E** and **H** as VTK vector
arrows (2D opens facing the :math:`x\text{–}z` plane with :math:`z` right and
:math:`x` up) and all three Cartesian components, with **Mesh** and **Material**
toggles. Clicking **Animate phase** or setting **Phase** (degrees) multiplies
the stored periodic envelope by :math:`\exp[-i\beta(z - z_{\min}) + i\omega t]`
to show the physical propagating and attenuating Bloch wave across the cell with
fixed arrow and colour scales. Clear **Physical Bloch field** to return
to the stored envelope. Choose **Dispersion** in a frequency sweep to
inspect the real and imaginary parts of the modal indices.

**Persistence:** ``modes.save(path)`` and ``sweep.save(path)`` write atomic
``fem-results`` HDF5 archives (schema ``2.0``) with mesh and material
deduplication. Loaded sweeps (``fem.load(path)``) read individual frequency
cases lazily on demand.

More examples
-------------

2D grounded-slab leaky-wave cell with automatic PML
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A PEC strip periodically perturbs a grounded :math:`\varepsilon_r = 10.2`
dielectric slab at 20 GHz. Radiation escapes upward through an automatic PML on
``x+``, and goal convergence stops refinement once :math:`\operatorname{Re}(n_{\text{eff}})`
and :math:`\operatorname{Im}(n_{\text{eff}})` stabilize:

.. code-block:: python

    import fem

    MM = 1e-3
    substrate = fem.Material(name="antenna substrate", epsilon=10.2)

    solver = fem.PeriodicModeSolver2D(
        frequency=20e9, x_range=(0, 10 * MM), z_range=(0, 8 * MM),
        polarization="TM", boundary=fem.materials.PEC,
    )
    solver.add_rectangle(
        x_range=(0.0, 1.27 * MM), z_range=(0.0, 8.0 * MM),
        name="grounded_dielectric_slab", material=substrate,
    )
    solver.add_rectangle(
        x_range=(1.27 * MM, 1.32 * MM), z_range=(1.0 * MM, 2.0 * MM),
        name="top_pec_perturbation", material=fem.materials.PEC,
    )
    solver.add_pml(thickness="auto", sigma_max="auto", direction="x+")

    solver.mesh("Fine")
    solver.configure_goal_convergence(
        lambda modes: (modes.neff.real, modes.neff.imag),
        relative_tolerance=0.01, absolute_tolerance=1e-5,
    )
    modes = solver.solve(
        num_modes=1, neff_guess=0, direction="forward",
        max_refinements=5, backend="auto",
    )

    print("neff:", modes.neff)
    print("PML converged:", modes.solve_info["pml_converged"])
    print("PML energy fraction:", modes[0].pml_fraction)
    modes.show()

3D iris-loaded WR-90 periodic waveguide filter
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This 3D cell places two symmetric inductive PEC irises inside a WR-90
rectangular waveguide (22.86 mm × 10.16 mm, period 8 mm) at 12 GHz and solves
two forward Bloch modes:

.. code-block:: python

    import fem

    MM = 1e-3
    solver = fem.PeriodicModeSolver3D(
        frequency=12e9, x_range=(0, 22.86 * MM), y_range=(0, 10.16 * MM),
        z_range=(0, 8 * MM), boundary=fem.materials.PEC,
    )
    solver.add_box(
        x_range=(0.0, 4.0 * MM), y_range=(0.0, 10.16 * MM), z_range=(3.6 * MM, 4.4 * MM),
        name="left_iris", material=fem.materials.PEC,
    )
    solver.add_box(
        x_range=(18.86 * MM, 22.86 * MM), y_range=(0.0, 10.16 * MM), z_range=(3.6 * MM, 4.4 * MM),
        name="right_iris", material=fem.materials.PEC,
    )

    solver.mesh("Fine")
    modes = solver.solve(
        num_modes=2, neff_guess=0.7, direction="forward",
        eigensolver_tolerance=1e-8, max_refinements=2, backend="auto",
    )
    print("neff:", modes.neff)
    modes.show()

Dispersion sweep
~~~~~~~~~~~~~~~~

Call ``sweep(frequencies=...)`` on either 2D or 3D periodic solvers to compute
complex Bloch dispersion across a frequency band:

.. code-block:: python

    import numpy as np
    import fem

    solver = fem.PeriodicModeSolver2D(
        frequency=10e9, x_range=0.02, z_range=0.005,
        background_material=fem.Material(name="dielectric", epsilon=2.25),
    )
    solver.mesh("Normal")
    sweep = solver.sweep(
        frequencies=np.linspace(8e9, 12e9, 5),
        num_modes=2, direction="forward", max_refinements=2, backend="auto",
    )
    sweep.save("periodic_dispersion.h5")
    sweep.plot_dispersion(show=True)

More runnable 2D and 3D periodic scripts (including 3D leaky-wave cells and
dispersion post-processors) live in the
`periodic example index <../../examples/periodic/README.rst>`_, and analytical
TEM benchmarks are documented in the
`benchmark guide <../../benchmarks/README.md>`_.
