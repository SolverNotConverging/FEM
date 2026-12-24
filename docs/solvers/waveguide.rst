Waveguide Mode Solver
=====================

.. contents:: On this page
   :local:
   :depth: 2

Overview
--------

``fem.ModeSolver1D`` and ``fem.ModeSolver2D`` compute the guided and leaky
eigenmodes of translationally invariant waveguides propagating along :math:`z`
as :math:`\exp(+i\omega t - i\beta z)`. Given an operating frequency and cross-sectional
geometry, they return complex effective indices :math:`n_{\text{eff}} = \beta / k_0`,
propagation and attenuation constants, and full electromagnetic mode fields.

- ``ModeSolver1D`` solves 1D :math:`x`-stratified structures (parallel-plate
  guides, dielectric slabs) for decoupled TE and TM modes.
- ``ModeSolver2D`` solves arbitrary 2D :math:`(x, y)` cross-sections
  (rectangular guides, circular fibres, microstrips, leaky waveguides) with
  full-vector hybrid fields, surface-impedance conductors, transverse PMLs, and
  optional symmetry-aware mode tracking.

All lengths are in metres, frequencies in hertz, and constitutive parameters are
relative. Passive materials have nonpositive imaginary parts, and forward
amplitude attenuation is :math:`\alpha = -\operatorname{Im}(\beta)` in Np/m.

First example
-------------

This 2D example computes four modes of a vacuum WR-90 rectangular PEC
waveguide (22.86 mm × 10.16 mm) at 10 GHz. The fundamental mode propagates
forward and the higher modes decay along :math:`+z`.

.. code-block:: python

    import fem

    solver = fem.ModeSolver2D(
        frequency=10e9, x_range=22.86e-3, y_range=10.16e-3, boundary=fem.materials.PEC,
    )
    solver.mesh("Normal")
    modes = solver.solve(num_modes=4, direction="forward", max_refinements=2, backend="auto")

    for mode in modes:
        print(f"Mode {mode.index}: neff = {mode.neff:.6f}, residual = {mode.residual:.2e}")

    modes.save("wr90_modes.h5")
    loaded = fem.load("wr90_modes.h5")
    loaded.show()

Step-by-step walkthrough
~~~~~~~~~~~~~~~~~~~~~~~~

1. **Create the solver:** ``ModeSolver2D(frequency=10e9, x_range=22.86e-3, y_range=10.16e-3, boundary=fem.materials.PEC)``
   sets up a 10 GHz rectangular domain with PEC walls and vacuum background.
2. **Build the initial mesh:** ``mesh("Normal")`` selects the default RF sizing
   preset on second-order triangular edge/nodal elements.
3. **Solve for guided modes:** ``solve(num_modes=4, direction="forward", max_refinements=2, backend="auto")``
   selects modes with forward power flow or decay along :math:`+z`. It uses a
   material-based effective-index target and allows up to two mesh updates.
4. **Inspect the result:** Iterating over ``modes`` yields zero-based ``Mode``
   objects exposing ``neff``, ``beta``, ``alpha``, ``residual``, and sampled
   ``fields``. For WR-90 at 10 GHz, the fundamental :math:`\text{TE}_{10}` mode
   has :math:`n_{\text{eff}} \approx 0.7550`.
5. **Save and visualize:** ``save("wr90_modes.h5")`` writes a portable HDF5
   archive, ``fem.load(...)`` reloads it without re-solving, and ``show()`` opens
   the interactive PyVista/Qt viewer.

Workflow
--------

Every waveguide simulation follows five stages:

1. **Construct** ``fem.ModeSolver1D`` or ``fem.ModeSolver2D`` with frequency,
   cross-section bounds, background material, and outer boundary.
2. **Build the cross-section** with ``add_geometry``, ``add_layer`` (1D),
   ``add_rectangle``, ``add_circle``, or ``add_polygon`` (2D), optional
   ``add_mesh_refinement`` (2D), and optional ``add_pml`` for open/leaky sides.
3. **Discretize** with ``mesh("Normal")`` (or another preset / explicit size),
   or let ``solve()`` build the mesh automatically.
4. **Solve or sweep** with ``solve(...)`` for a single frequency or
   ``sweep(frequencies=...)`` for dispersion curves.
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
   * - ``ModeSolver1D``
     - ``frequency``, ``x_range``, ``background_material=vacuum``
     - Create a 1D :math:`x`-stratified waveguide with PEC outer walls.
       Use ``set_boundary(material=fem.materials.PMC)`` to change them to PMC.
   * - ``ModeSolver2D``
     - ``frequency``, ``x_range``, ``y_range``, ``background_material=vacuum``,
       ``boundary=materials.PEC``
     - Create a full-vector 2D cross-section waveguide mode solver.
   * - ``add_geometry``
     - ``shape``, ``material``, ``name=None``, ``clip=False``
     - Assign a bulk ``Material``, ``PEC``, ``PMC``, ``SurfaceImpedance``, or
       ``GoodConductor`` (2D) to a shape. Shortcuts: ``add_layer`` (1D),
       ``add_rectangle``, ``add_circle``, ``add_polygon`` (2D).
   * - ``add_pml``
     - ``thickness='auto'``, ``order=3``, ``sigma_max=None``,
       ``direction='all'``, ``target_reflection=1e-4``,
       ``neff_relative_tolerance=0.01``, ``neff_absolute_tolerance=1e-5``,
       ``max_pml_checks=3``
     - Add a transverse PML on open sides (e.g. ``direction='x+'``). With
       automatic strength, checks complex :math:`n_{\text{eff}}` convergence at
       solve time.
   * - ``add_mesh_refinement``
     - ``shape``, ``max_element_size``, ``transition_width=0.0``, ``name=None``
     - Refine triangles inside a 2D shape without changing materials.
   * - ``mesh``
     - ``preset=None``, ``max_element_size=None``, ``resolution=None``,
       ``wavelength_elements=None``, ``material_aware=True``,
       ``element_order=2``, ``geometry_order=2``, ``quadrature_order=5``
     - Build the initial mesh. Presets run from ``'Extremely coarse'`` through
       ``'Normal'`` to ``'Extremely fine'``.
   * - ``solve``
     - ``neff_guess=None``, ``num_modes=4``, ``direction='forward'``,
       ``eigensolver_tolerance=1e-10``, ``residual_tolerance=1e-8`` (2D) /
       ``1e-7`` (1D), ``backend='auto'``, ``max_refinements=2``,
       ``adaptive_tolerance=0.05``, ``frequency=None``, ``selection=None``,
       ``tracking=False``, ``reference=None``
     - Solve eigenmodes and return a ``ModeSet``. Omit ``neff_guess`` for an
       automatic material-based target.
   * - ``sweep``
     - ``frequencies``, ``max_refinements=2``, ``adaptive_tolerance=0.05``,
       ``adaptation_frequencies=None``, ``**solve_options``
     - Compute modes across ascending frequencies on a shared adapted mesh;
       returns ``WaveguideSweepResult``.
   * - ``modes.plot`` / ``sweep.plot_dispersion``
     - ``component=None``, ``quantity='real'``, ``mode=0`` /
       ``show=False``, ``connect=True``
     - Plot a scalar component (Matplotlib), ``'E vector'``/``'H vector'``
       (PyVista), or dispersion curves :math:`n_{\text{eff}}(f)`.
   * - ``modes.save`` / ``modes.show``
     - ``path`` / ``block=True``
     - Save to HDF5 (reopen with ``fem.load(path)``) or open the interactive
       viewer.

For complete signatures, adaptivity controls (``configure_adaptivity``,
``configure_goal_convergence``, ``configure_mode_refinement``), and tracking
options, see the `waveguide API reference <../api/waveguide.rst>`_ and
`materials and shapes <../materials_and_shapes.rst>`_.

Execution, formulation, and outputs
-----------------------------------

Mathematical formulation and discretization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

With harmonic time dependence :math:`\exp(+i\omega t)` and modal propagation
:math:`\exp(-i\beta z)`, Maxwell's curl equations reduce to a cross-sectional
eigenvalue problem for :math:`\beta = k_0 n_{\text{eff}}`:

.. math::

   \nabla_t \times \left(\boldsymbol{\mu}_r^{-1} \nabla_t \times \mathbf{E}_t\right)
   - k_0^2 \boldsymbol{\varepsilon}_r \mathbf{E}_t
   = \text{coupled } (\beta, E_z) \text{ terms} .

- **1D formulation:** ``ModeSolver1D`` uses quadratic nodal line elements by
  default and solves the squared-index eigenproblem for :math:`n_{\text{eff}}^2`,
  selecting the forward root by longitudinal power in the physical guide (or by
  decay along :math:`+z` for evanescent modes). At cutoff the action of the
  physical pencil tends to zero. Its relative residual denominator has a
  floor of the square root of machine epsilon times the normwise operator
  scale. See ``solve_info["mode_diagnostics"]`` for the raw action residual,
  screened residual and normwise backward error. If a closer branch fails
  validation the solver retries through the available refinement budget
  and raises an error if it remains unresolved.
- **2D formulation:** ``ModeSolver2D`` uses second-order transverse Nédélec edge
  elements paired with quadratic scalar nodal elements for :math:`E_z` by
  default (pass ``element_order=1`` to ``mesh()`` for first order).
- **Materials and conductors:** Both solvers accept scalar and diagonal
  :math:`\boldsymbol{\varepsilon}_r, \boldsymbol{\mu}_r`, plus ``materials.PEC``
  and ``materials.PMC``. ``ModeSolver2D`` also supports opaque surface-impedance
  conductors (``SurfaceImpedance`` and frequency-dependent ``GoodConductor``
  presets such as ``materials.copper``), meshing only the exterior and applying
  the Leontovich condition on exposed conductor walls.
- **Transverse PML:** ``add_pml(thickness="auto", sigma_max="auto", direction=...)``
  places a polynomial stretched-coordinate absorber on open sides and runs the
  `modal PML convergence check <../adaptivity.rst#automatic-pml-for-effective-index-solves>`_
  at every solve and sweep frequency.

Execution, frequency sweeps, and acceleration
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **Adaptive refinement:** ``solve()`` defaults to ``max_refinements=2`` and
  ``adaptive_tolerance=0.05``. Use ``configure_mode_refinement(weights=...)`` to
  focus refinement on specific modes, or ``configure_goal_convergence(...)`` to
  stop when an observable such as :math:`n_{\text{eff}}` converges.
- **Frequency sweeps:** ``sweep(frequencies=...)`` sizes the mesh for the
  highest frequency, adapts at representative frequencies (including the band
  centre when the budget allows), and reassembles on the final physical mesh for
  all frequencies. ``sweep.frequencies`` lists the frequencies in ascending
  order and ``sweep.neff`` contains one index array per frequency.
- **CPU and GPU backends.** ``backend="auto"`` keeps small systems on CPU and
  checks accelerator availability and memory for larger sparse systems.
  Use ``backend="scipy"`` or ``backend="pardiso"`` for a specific CPU solver.
  Dense solves use CPU LAPACK. ``backend="cuda-hybrid"`` uses CPU Ritz
  extraction and ``backend="cuda-resident"`` uses CUDA Ritz extraction. See
  `CPU and GPU acceleration <../acceleration.md>`_.

Symmetry identification and mode tracking in 2D
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In symmetric waveguides (square or circular guides), degenerate modes can mix
across meshes. Pass ``tracking=True`` to ``ModeSolver2D.solve(...)`` to
identify symmetry sectors and maintain consistent mode IDs and phases across
remeshing and adaptive refinement within the same solver instance:

- ``fem.ModeTracking`` accepts partial overrides. The initial search window
  ``degeneracy_tolerance`` is ``1e-4`` for linear elements and ``1e-5`` for
  quadratic elements, scaled by ``max(1, abs(neff))``. The defaults for
  ``overlap_threshold`` and ``symmetry_tolerance`` are 0.5 and 0.25.
  On a finer 2D mesh, if the gap shrinks by more than a factor of 1.1,
  the tracker can widen the search up to ``1e-3`` using the two matched
  effective-index changes. Set ``degeneracy_tolerance`` explicitly for a
  fixed window. Inspect ``mesh_neff_change`` and ``candidate_tolerance``
  in each mode's metadata to check the estimate.
- ``symmetry="auto"`` checks concentric circular guides for :math:`C_{\infty v}`
  and centred, coordinate-aligned :math:`C_{nv}` groups for :math:`n=1,\ldots,8`.
  Use ``"Cinfv"`` or ``"C4v"`` to require a verified group, or ``None`` to
  disable symmetry. For a circular bore, cylindrical field components sampled
  on complete rings determine ``azimuthal_order``. Mirror parity selects a
  basis within a doublet. Inspect ``symmetry_resolved`` before using that basis.
  For a verified circular guide the automatic window extends to ``1e-3``
  for linear elements or ``1e-4`` for quadratic elements when both fields
  have at least 95% of their sampled electric energy in the same nonzero
  angular order and share a polarization. A rotation tests closure of the span.
  For repeated copies within a symmetry sector the solver compares
  longitudinal field fractions and transverse gradients recovered from
  Maxwell's curl equations. If only part of a multiplet remains tied, the
  tracker transports that block separately and preserves previously resolved
  modes. A first solve without a reference seeds a basis for any remaining tie.
- Each tracked mode stores ``mode_id``, ``symmetry_irrep``, ``symmetry_partner``,
  ``tracking_overlap``, ``subspace_overlap``, ``longitudinal_electric_fraction``,
  and ``longitudinal_magnetic_fraction`` in ``mode.metadata``.
- Basis rotations are validated against ``residual_tolerance`` and
  ``divergence_tolerance``; if a rotated basis fails validation, the solver
  retains the valid eigenvectors and records
  ``symmetry_projection="residual_rejected"``.
- Geometry edits or ``tracking=False`` clear the live tracking reference.

Continuing an independent solve
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Both waveguide solvers and both periodic propagation solvers accept a
frequency override. This keeps the owner's configured frequency unchanged.
A previous mode set enables tracking automatically, including after an
archive reload. The following example crosses the TE10 cutoff.

.. code-block:: python

    import fem

    guide = fem.ModeSolver2D(frequency=0.51*fem.C_0, x_range=1., y_range=.55)
    guide.mesh(resolution=(9, 6), element_order=2)
    options = dict(num_modes=1, neff_guess=.1-.1j, backend="cpu", max_refinements=0)
    below = guide.solve(frequency=.49*fem.C_0, tracking=True, **options)
    below.save("below.h5")
    above = guide.solve(reference=fem.load("below.h5"), **options)
    mode = above.by_id(below[0].mode_id)
    print(mode.direction, mode.tracking.overlap)

The tracker pairs right-decaying and forward branches across cutoff, and
left-decaying and backward branches in the reverse direction. A reference
must come from the same family and cover the same physical domain. On
different meshes, reference fields are sampled at the nearest physical
points and integrated with the current quadrature weights. Check the
reported overlaps when meshes differ greatly or resolve thin features.

Use ``selection=fem.ModeSelection(propagating_only=True)`` to exclude
evanescent roots. The default forward selection retains modes decaying in
positive z. Only ``direction="all"`` admits indeterminate roots. The 1D
scalar formulation supports the forward branch only. The PML fraction and
outer-to-inner RMS limits default to 0.5 and 1.1. Set either to ``None``
to disable that individual check.

Tracking a sweep
~~~~~~~~~~~~~~~~

Both waveguide solvers and both periodic mode solvers accept
``sweep(frequencies=frequencies, tracking=True, ...)``. The eigenfrequency
solvers accept the same option along a path of ``kpoints``. Without a reference, tracking starts
at the sample with the fewest degeneracies and compares neighbouring physical
electric and magnetic fields in both directions. It excludes PML samples.

Use ``mode.mode_id`` to follow a branch independently of the mode's index.
The smallest singular value of the overlap between orthonormal bases gives
the worst principal cosine. Its square must reach ``overlap_threshold`` to
carry the whole span forward. When individual vectors cannot be distinguished,
``mode_id`` is ``None`` and ``mode.metadata["branch_ids"]`` lists the shared
branches. A later split can recover those IDs. The dispersion plot marks
unresolved samples with crosses and breaks the curves there. The viewer
follows the selected branch when the rank changes. With an explicit
reference the nearest frequency or wavevector anchors the sweep.

``case.by_id(i)`` returns a resolved native mode. ``sweep.branch(i)`` leaves
``None`` at unresolved or missing samples. ``case.branch_fields(i)`` returns
the phase-aligned samples, including a transported vector when the whole
span is trustworthy. For orthonormal frames with overlap
:math:`Q_{new}^* Q_{old}=U \Sigma V^*`, the aligned frame is
:math:`Q_{new}UV^*`. This unitary Procrustes rotation fixes a basis within
a persistent degeneracy. The native fields, roots and residuals remain
available separately. The archive stores the coefficients needed to
continue from within such a span.

``case.solve_info["mode_tracking"]`` stores the diagnostics in mode order,
including ``tracking_status``, squared overlaps, and ``tracking_phase``.
Multiply the native complex fields by that phase for a continuous phase
convention along a matched branch. Saving a sweep preserves these records.

Outputs, visualization, and persistence
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``ModeSet`` supports indexing (``modes[0]``), iteration, ``modes.neff``,
``modes.beta``, and ``modes.by_polarization("TE" | "TM")``. Each ``Mode``
exposes ``index``, ``neff``, ``beta``, ``alpha``, ``residual``, ``fields``, and
``metadata``.

**Interactive viewer (``show()``):** Opens on **E** with **Mesh** and
**Material** overlays enabled, facing the :math:`x\text{–}y` plane. Select
**E** or **H** for full VTK vector arrows, or **Ex**, **Ey**, **Ez**, **Hx**,
**Hy**, **Hz** for scalar profiles/maps with ``real``, ``imag``, ``magnitude``,
or ``phase``. Click **Animate phase** or set **Phase** (degrees) to step through
one harmonic cycle with fixed arrow and colour scales. Frequency sweeps
offer a **Dispersion** view for every guide geometry. For a standalone
rotatable vector window, call ``modes.plot(component="H vector", quantity="real").show()``.

**Persistence:** ``modes.save(path)`` and ``sweep.save(path)`` write atomic
``fem-results`` HDF5 archives (schema ``2.0``). Reopen them with
``fem.load(path)`` or ``fem view path.h5``. A loaded sweep reads each case
on demand.

More examples
-------------

Copper microstrip with lossy laminate and SIBC
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This 10 GHz microstrip models a lossy dielectric laminate
(:math:`\varepsilon_r = 3.55(1 - 0.0027i)`) and 35 µm copper conductors.
Assigning ``fem.materials.copper`` excludes the metal interiors from the volume
mesh and applies the frequency-dependent copper surface impedance on exposed
strip and ground walls:

.. code-block:: python

    import fem

    UM, MM = 1e-6, 1e-3
    laminate = fem.Material(name="microwave laminate", epsilon=3.55 * (1 - 0.0027j))
    copper = fem.materials.copper

    solver = fem.ModeSolver2D(
        frequency=10e9, x_range=(-6 * MM, 6 * MM), y_range=(-35 * UM, 6 * MM),
        boundary=fem.materials.PEC, background_material=fem.materials.air,
    )
    solver.add_rectangle(
        x_range=(-6 * MM, 6 * MM), y_range=(0.0, 1.524 * MM),
        name="substrate", material=laminate,
    )
    solver.add_rectangle(
        x_range=(-6 * MM, 6 * MM), y_range=(-35 * UM, 0.0),
        name="copper_ground", material=copper,
    )
    solver.add_rectangle(
        x_range=(-1.5 * MM, 1.5 * MM), y_range=(1.524 * MM, 1.524 * MM + 35 * UM),
        name="copper_strip", material=copper,
    )

    solver.mesh("Fine")
    modes = solver.solve(num_modes=1, direction="forward", max_refinements=2, backend="auto")
    mode = modes[0]
    print(f"neff = {mode.neff:.6f}, loss = {mode.alpha * 8.686:.3f} dB/m")
    modes.show()

Leaky dielectric waveguide with automatic PML
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A high-index core is separated from a higher-index substrate by a 700 nm silica
buffer at :math:`\lambda_0 = 1.55\;\mu\text{m}`. Power tunnels through the
buffer and radiates into the substrate, which terminates in a one-sided
automatic PML on ``x+``. Because all materials are lossless, ``mode.alpha``
directly measures radiation leakage:

.. code-block:: python

    import fem

    silica = fem.Material(name="silica", epsilon=1.44**2)
    core = fem.Material(name="core", epsilon=1.75**2)
    substrate = fem.Material(name="substrate", epsilon=2.0**2)

    solver = fem.ModeSolver2D(
        frequency=fem.C_0 / 1.55e-6, x_range=(-2e-6, 3e-6), y_range=(0, 400e-9),
        background_material=silica, boundary=fem.materials.PEC,
    )
    solver.add_rectangle(x_range=(-250e-9, 250e-9), y_range=(50e-9, 350e-9), name="core", material=core)
    solver.add_rectangle(x_range=(950e-9, 3e-6), y_range=solver.y_range, name="substrate", material=substrate)
    solver.add_pml(thickness="auto", sigma_max="auto", direction="x+")

    solver.mesh("Normal")
    modes = solver.solve(neff_guess=1.53, num_modes=1, direction="forward", max_refinements=2, backend="auto")
    print("PML converged:", modes.solve_info["pml_converged"])
    print(f"neff = {modes[0].neff:.7g}, attenuation = {modes[0].alpha:.5g} Np/m")
    modes.show()

Frequency sweep and symmetry-tracked degenerate modes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To compute dispersion curves across a frequency band:

.. code-block:: python

    import numpy as np
    import fem

    solver = fem.ModeSolver2D(
        frequency=10e9, x_range=22.86e-3, y_range=10.16e-3, boundary=fem.materials.PEC,
    )
    solver.mesh("Normal")
    sweep = solver.sweep(
        frequencies=np.linspace(7e9, 15e9, 9),
        num_modes=2, direction="forward", max_refinements=2, backend="auto",
    )
    sweep.save("wr90_dispersion.h5")
    sweep.plot_dispersion(show=True)

To track degenerate modes in a square waveguide across mesh refinements:

.. code-block:: python

    import fem

    solver = fem.ModeSolver2D(
        frequency=12e9, x_range=20e-3, y_range=20e-3, boundary=fem.materials.PEC,
    )
    solver.mesh("Normal")
    first = solver.solve(num_modes=4, tracking=fem.ModeTracking(symmetry="C4v"), max_refinements=0, backend="auto")
    solver.refine(1.5)
    second = solver.solve(num_modes=4, tracking=fem.ModeTracking(symmetry="C4v"), max_refinements=0, backend="auto")
    for mode in second:
        print(mode.metadata["mode_id"], mode.metadata["symmetry_irrep"],
              mode.metadata["symmetry_partner"], mode.metadata["tracking_overlap"])

More runnable scripts (including circular optical fibres, coaxial conductors,
and dispersion post-processors) live in the
`waveguide example index <../../examples/waveguide/README.rst>`_, and analytical
rectangular/coaxial benchmarks are in the
`benchmark guide <../../benchmarks/README.md>`_.
