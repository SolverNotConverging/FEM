fem.periodic API reference
==========================

.. contents:: On this page
   :local:
   :depth: 2

Version 3.0.0. For guided walkthroughs and complete examples, see the `periodic solver guide <../solvers/periodic.rst>`_. Shared materials, shapes, constants, and errors are documented in the `common API <common.rst>`_, and adaptive refinement options in the `adaptivity API <adaptivity.rst>`_.

Overview and conventions
------------------------

Complex Floquet-Bloch modes propagating as ``exp(+i*omega*t - i*beta*z)`` in 2D and 3D periodic unit cells. Supports scalar and diagonal passive materials, PEC/PMC walls, and transverse PMLs.

- **Units and keywords:** Lengths are in metres, frequencies in hertz, and constitutive values are relative. Solver configuration uses keyword arguments.
- **Lifecycle:** Call ``mesh()`` to discretize (or let ``solve()`` build the mesh automatically), ``solve()`` or ``sweep()`` to compute results, and ``show()``, ``plot()``, or ``save(path)`` explicitly. Geometry edits invalidate ``mesh_data`` and ``result``; remeshing invalidates ``result``.
- **Adaptive defaults:** ``max_refinements=2``, ``adaptive_tolerance=0.05``.
- **Plotting and display:** ``plot()`` returns a PyVista plotter for ``'E vector'``/``'H vector'`` views or a Matplotlib Figure for scalar views without opening a window. With the ``viewer`` extra, ``show(block=True)`` opens the interactive viewer and waits until closed (``block=False`` returns immediately).
- **Persistence:** ``save(path)`` writes an atomic ``fem-results`` HDF5 archive (schema ``2.0``). Reopen any saved archive with ``fem.load(path)`` without re-solving.

Supported exports
-----------------

.. list-table:: Exports from fem.periodic
   :header-rows: 1
   :widths: 28 72

   * - Symbol
     - Role
   * - ``NotDiscretizedError``
     - Raised when mesh-dependent properties are accessed before ``mesh()``.
   * - ``PeriodicMode``
     - Single Floquet-Bloch eigenmode with periodic envelope fields and PML diagnostics.
   * - ``PeriodicModeSet``
     - Collection of periodic modes at one frequency with plotting, saving, and filtering.
   * - ``PeriodicModeSolver2D``
     - 2D (x, z) periodic unit-cell Bloch mode solver (TE, TM, or both).
   * - ``PeriodicModeSolver3D``
     - 3D (x, y, z) full-vector tetrahedral periodic unit-cell Bloch mode solver.
   * - ``PeriodicModesError``
     - Package-specific base error for ``fem.periodic`` (subclass of ``FEMError``).
   * - ``PeriodicSampledFields``
     - Read-only sampled periodic field envelopes on the physical mesh.
   * - ``PeriodicSweepResult``
     - Frequency-ordered sweep of periodic mode sets with lazy HDF5 case loading.
   * - ``StaleDiscretizationError``
     - Raised when a mesh no longer matches the current geometry revision.

Solver construction and operations
----------------------------------

``PeriodicModeSolver2D``
~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    PeriodicModeSolver2D(*, frequency, x_range, z_range, polarization='both', background_material=materials.vacuum, boundary=materials.PEC)

Solve complex Floquet propagation constants in one ``x-z`` unit cell.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``frequency``
     - ``float``
     - Yes
     - ``—``
     - Operating frequency in hertz; finite and positive.
   * - ``x_range``
     - ``float | Sequence[float]``
     - Yes
     - ``—``
     - Physical x extent or increasing bounds, in metres.
   * - ``z_range``
     - ``float | Sequence[float]``
     - Yes
     - ``—``
     - Physical z extent or increasing bounds, in metres.
   * - ``polarization``
     - ``str``
     - No
     - ``'both'``
     - 2D polarization: 'TE', 'TM', or 'both' (for result filtering, 'TE' or 'TM').
   * - ``background_material``
     - ``materials.Material``
     - No
     - ``materials.vacuum``
     - Bulk Material assigned to unfilled space.
   * - ``boundary``
     - ``materials.IdealBoundary``
     - No
     - ``materials.PEC``
     - Exterior boundary preset (materials.PEC or materials.PMC).

Returns: a configured ``PeriodicModeSolver2D``.

``PeriodicModeSolver2D.add_geometry``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    PeriodicModeSolver2D.add_geometry(*, shape, material, name=None, clip=False)

Assign a predefined material to a continuous shape in metres.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``shape``
     - ``Shape``
     - Yes
     - ``—``
     - Continuous fem.shapes object in metres.
   * - ``material``
     - ``MaterialAssignment``
     - Yes
     - ``—``
     - Bulk Material, ideal boundary (PEC/PMC), or supported SIBC assignment.
   * - ``name``
     - ``str | None``
     - No
     - ``None``
     - Optional label for identification, charges, and diagnostics.
   * - ``clip``
     - ``bool``
     - No
     - ``False``
     - Intersect out-of-bounds shapes with the solver domain when true; otherwise raise GeometryError.

Returns: the configured geometry handle.

``PeriodicModeSolver2D.add_rectangle``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    PeriodicModeSolver2D.add_rectangle(*, x_range, z_range, material, name=None, clip=False)

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``x_range``
     - ``float | tuple[float, float]``
     - Yes
     - ``—``
     - Physical x extent or increasing bounds, in metres.
   * - ``z_range``
     - ``float | tuple[float, float]``
     - Yes
     - ``—``
     - Physical z extent or increasing bounds, in metres.
   * - ``material``
     - ``MaterialAssignment``
     - Yes
     - ``—``
     - Bulk Material, ideal boundary (PEC/PMC), or supported SIBC assignment.
   * - ``name``
     - ``str | None``
     - No
     - ``None``
     - Optional label for identification, charges, and diagnostics.
   * - ``clip``
     - ``bool``
     - No
     - ``False``
     - Intersect out-of-bounds shapes with the solver domain when true; otherwise raise GeometryError.

Returns: the configured geometry handle.

``PeriodicModeSolver2D.add_circle``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    PeriodicModeSolver2D.add_circle(*, center, radius, material, name=None, clip=False)

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``center``
     - ``tuple[float, ...]``
     - Yes
     - ``—``
     - Physical centre coordinates in metres.
   * - ``radius``
     - ``float``
     - Yes
     - ``—``
     - Positive radius in metres.
   * - ``material``
     - ``MaterialAssignment``
     - Yes
     - ``—``
     - Bulk Material, ideal boundary (PEC/PMC), or supported SIBC assignment.
   * - ``name``
     - ``str | None``
     - No
     - ``None``
     - Optional label for identification, charges, and diagnostics.
   * - ``clip``
     - ``bool``
     - No
     - ``False``
     - Intersect out-of-bounds shapes with the solver domain when true; otherwise raise GeometryError.

Returns: the configured geometry handle.

``PeriodicModeSolver2D.add_polygon``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    PeriodicModeSolver2D.add_polygon(*, points, material, name=None, clip=False)

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``points``
     - ``Sequence[tuple[float, float]]``
     - Yes
     - ``—``
     - Ordered polygon vertex coordinates in metres.
   * - ``material``
     - ``MaterialAssignment``
     - Yes
     - ``—``
     - Bulk Material, ideal boundary (PEC/PMC), or supported SIBC assignment.
   * - ``name``
     - ``str | None``
     - No
     - ``None``
     - Optional label for identification, charges, and diagnostics.
   * - ``clip``
     - ``bool``
     - No
     - ``False``
     - Intersect out-of-bounds shapes with the solver domain when true; otherwise raise GeometryError.

Returns: the configured geometry handle.

``PeriodicModeSolver2D.set_material``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    PeriodicModeSolver2D.set_material(*, geometry, material)

Reassign a predefined material and invalidate mesh/result.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``geometry``
     - ``Handle | Shape | str``
     - Yes
     - ``—``
     - Handle returned by add_geometry or a geometry helper.
   * - ``material``
     - ``MaterialAssignment``
     - Yes
     - ``—``
     - Bulk Material, ideal boundary (PEC/PMC), or supported SIBC assignment.

Returns: the configured geometry handle.

``PeriodicModeSolver2D.set_shape``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    PeriodicModeSolver2D.set_shape(*, geometry, shape)

Replace a shape in metres and invalidate mesh/result.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``geometry``
     - ``Handle | Shape | str``
     - Yes
     - ``—``
     - Handle returned by add_geometry or a geometry helper.
   * - ``shape``
     - ``Shape``
     - Yes
     - ``—``
     - Continuous fem.shapes object in metres.

Returns: the configured geometry handle.

``PeriodicModeSolver2D.set_boundary``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    PeriodicModeSolver2D.set_boundary(*, material)

Set the exterior PEC/PMC wall; internal SIBC uses geometry assignment.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``material``
     - ``MaterialAssignment``
     - Yes
     - ``—``
     - Exterior wall preset (materials.PEC or materials.PMC).

Returns: None.

``PeriodicModeSolver2D.add_mesh_refinement``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    PeriodicModeSolver2D.add_mesh_refinement(*, shape, max_element_size, name=None)

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``shape``
     - ``Shape2D``
     - Yes
     - ``—``
     - Continuous fem.shapes object in metres.
   * - ``max_element_size``
     - ``float``
     - Yes
     - ``—``
     - Maximum initial element edge length in metres.
   * - ``name``
     - ``str | None``
     - No
     - ``None``
     - Optional label for identification, charges, and diagnostics.

Returns: the local mesh-refinement specification.

``PeriodicModeSolver2D.add_pml``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    PeriodicModeSolver2D.add_pml(*, thickness='auto', order=3, sigma_max=None, direction='all', target_reflection=0.0001, neff_relative_tolerance=0.01, neff_absolute_tolerance=1e-05, max_pml_checks=3)

Add a transverse PML. Automatic strength checks matched complex effective indices at solve time.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``thickness``
     - ``float | Literal['auto']``
     - No
     - ``'auto'``
     - Width in metres, or 'auto' (up to one third background wavelength, limited by clearance).
   * - ``order``
     - ``int``
     - No
     - ``3``
     - Polynomial order of the PML stretch profile.
   * - ``sigma_max``
     - ``float, Literal['auto'] | None``
     - No
     - ``None``
     - 'auto' tunes strength from target_reflection and checks modal convergence; None picks 'auto' for automatic thickness and 5.0 for numeric thickness.
   * - ``direction``
     - ``str``
     - No
     - ``'all'``
     - Transverse face (e.g. 'x+'), axis pair, or 'all' transverse faces.
   * - ``target_reflection``
     - ``float``
     - No
     - ``0.0001``
     - Normal-incidence round-trip field amplitude in (0, 1) used to initialize automatic strength.
   * - ``neff_relative_tolerance``
     - ``float``
     - No
     - ``0.01``
     - Relative tolerance on real and imaginary effective-index components under a stronger PML.
   * - ``neff_absolute_tolerance``
     - ``float``
     - No
     - ``1e-05``
     - Absolute effective-index tolerance for each component, including near zero.
   * - ``max_pml_checks``
     - ``int``
     - No
     - ``3``
     - Maximum fixed-mesh PML strength comparisons per mesh and frequency.

Returns: the configured transverse ``PMLSpec`` profile.

``PeriodicModeSolver2D.remove``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    PeriodicModeSolver2D.remove(*, geometry)

Remove an object and invalidate its mesh/result.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``geometry``
     - ``Handle | Shape | str``
     - Yes
     - ``—``
     - Handle returned by add_geometry or a geometry helper.

Returns: None.

``PeriodicModeSolver2D.refine``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    PeriodicModeSolver2D.refine(factor=2.0)

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``factor``
     - ``float``
     - No
     - ``2.0``
     - Mesh refinement factor greater than one.

Returns: the refined mesh stored in ``mesh_data``.

``PeriodicModeSolver2D.mesh``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    PeriodicModeSolver2D.mesh(preset=None, *, geometry_tolerance=None, pml_layers=3, max_element_size=None, resolution=None, wavelength_elements=None, element_order=2, geometry_order=2, quadrature_order=5)

Build the initial mesh; solve() may subsequently refine it.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``preset``
     - ``str | None``
     - No
     - ``None``
     - Initial RF mesh preset, from 'Extremely coarse' through 'Normal' to 'Extremely fine'.
   * - ``geometry_tolerance``
     - ``float | None``
     - No
     - ``None``
     - Target chord sagitta on curved CAD boundaries in metres; None uses curvature sizing.
   * - ``pml_layers``
     - ``int``
     - No
     - ``3``
     - Number of mesh layers across each PML thickness.
   * - ``max_element_size``
     - ``float | None``
     - No
     - ``None``
     - Maximum initial element edge length in metres.
   * - ``resolution``
     - ``tuple[int, int] | None``
     - No
     - ``None``
     - Initial node count(s); use instead of max_element_size.
   * - ``wavelength_elements``
     - ``int | None``
     - No
     - ``None``
     - Minimum initial elements per local wavelength.
   * - ``element_order``
     - ``int``
     - No
     - ``2``
     - Field interpolation order (1 or 2).
   * - ``geometry_order``
     - ``int | str``
     - No
     - ``2``
     - Coordinate mapping degree, 1 (Q1), 2 (Q2, default) or 3 (Q3). Also accepts the Q labels.
   * - ``quadrature_order``
     - ``int``
     - No
     - ``5``
     - Polynomial integration degree for finite-element assembly.

Returns: the initial mesh stored in ``mesh_data``.

``PeriodicModeSolver2D.configure_adaptivity``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    PeriodicModeSolver2D.configure_adaptivity(*, minimum_quality=None, max_growth=None, stagnation_window=3, minimum_reduction=0.01, anisotropic=False, marking_strategy=None, marking_fraction=None, refinement_factor=2.0, target_growth=1.7)

Choose which cells to refine and configure candidate acceptance limits.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``minimum_quality``
     - ``float | None``
     - No
     - ``None``
     - Optional lower bound on candidate simplex mean-ratio quality.
   * - ``max_growth``
     - ``float | None``
     - No
     - ``None``
     - Optional maximum candidate-to-previous element-count ratio.
   * - ``stagnation_window``
     - ``int | None``
     - No
     - ``3``
     - Consecutive insufficient residual reductions before stopping; None disables.
   * - ``minimum_reduction``
     - ``float``
     - No
     - ``0.01``
     - Minimum fractional residual reduction per pass for the stagnation check.
   * - ``anisotropic``
     - ``bool``
     - No
     - ``False``
     - Use a directional MMG metric from local residual gradients in nonperiodic 2D and 3D.
   * - ``marking_strategy``
     - ``str | None``
     - No
     - ``None``
     - Cell selection rule: 'growth', 'fraction_of_worst_error', 'fraction_of_elements', or 'bulk'.
   * - ``marking_fraction``
     - ``float | None``
     - No
     - ``None``
     - Fraction in (0, 1] for the error- or element-fraction marking rule.
   * - ``refinement_factor``
     - ``float | None``
     - No
     - ``2.0``
     - Local edge reduction factor (> 1). 1D uses bisection.
   * - ``target_growth``
     - ``float``
     - No
     - ``1.7``
     - Target element-count ratio used by growth-based marking.

Returns: None.

``PeriodicModeSolver2D.configure_goal_convergence``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    PeriodicModeSolver2D.configure_goal_convergence(observable=None, *, relative_tolerance=0.01, absolute_tolerance=0.0, minimum_passes=2, consecutive_checks=1)

Stop physical refinement when each component of an observable stabilizes across successive meshes.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``observable``
     - ``Callable | None``
     - No
     - ``None``
     - Callable returning a scalar or fixed-shape array from a result; None disables goal stopping.
   * - ``relative_tolerance``
     - ``float | array-like``
     - No
     - ``0.01``
     - Allowed relative change per observable component across physical meshes.
   * - ``absolute_tolerance``
     - ``float | array-like``
     - No
     - ``0.0``
     - Allowed additive change per observable component (scalar or broadcastable array).
   * - ``minimum_passes``
     - ``int``
     - No
     - ``2``
     - Minimum physical mesh solves including the initial solve.
   * - ``consecutive_checks``
     - ``int``
     - No
     - ``1``
     - Required consecutive passing physical mesh comparisons.

Returns: None.

``PeriodicModeSolver2D.configure_mode_refinement``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    PeriodicModeSolver2D.configure_mode_refinement(weights=None)

Set relative error weights in returned mode order. Zero excludes a mode from adaptation.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``weights``
     - ``Sequence[float] | None``
     - No
     - ``None``
     - Nonnegative relative refinement weight per returned mode (0 excludes a mode; None weights equally).

Returns: None.

``PeriodicModeSolver2D.solve``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    PeriodicModeSolver2D.solve(*, frequency=None, neff_guess=None, num_modes=4, direction='forward', eigensolver='auto', backend='auto', eigensolver_tolerance=1e-10, residual_tolerance=1e-08, propagation_ratio_tolerance=0.001, max_pml_fraction=0.5, dense_linearization_limit=700, max_refinements=2, adaptive_tolerance=0.05, max_elements=None, max_dofs=None, selection=None, tracking=False, reference=None)

Solve propagation modes, optionally continuing a previous mode set.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``frequency``
     - ``float | None``
     - No
     - ``None``
     - Operating frequency in hertz; finite and positive.
   * - ``neff_guess``
     - ``complex | None``
     - No
     - ``None``
     - Dimensionless complex effective-index search target; None selects automatically.
   * - ``num_modes``
     - ``int``
     - No
     - ``4``
     - Number of modes requested; positive integer.
   * - ``direction``
     - ``Direction``
     - No
     - ``'forward'``
     - Propagation direction for solve(), or target face(s) for add_pml().
   * - ``eigensolver``
     - ``str``
     - No
     - ``'auto'``
     - Eigenproblem algorithm: 'auto', 'dense', or 'sparse'.
   * - ``backend``
     - ``str``
     - No
     - ``'auto'``
     - 'cpu' tries SPARTA on ARM64 or PARDISO on x86-64. 'gpu' tries Apple Metal or NVIDIA CUDA. 'auto' uses problem size and capabilities. 'scipy', 'pardiso', 'cuda-hybrid', 'cuda-resident', 'sparta-cpu' and 'sparta-metal' require the specified runtime. 'hybrid' requires CUDA.
   * - ``eigensolver_tolerance``
     - ``float``
     - No
     - ``1e-10``
     - Algebraic eigensolver convergence tolerance.
   * - ``residual_tolerance``
     - ``float``
     - No
     - ``1e-08``
     - Maximum accepted eigenproblem residual (separate from mesh adaptation).
   * - ``propagation_ratio_tolerance``
     - ``float``
     - No
     - ``0.001``
     - Minimum real-power fraction used to classify a mode as propagating.
   * - ``max_pml_fraction``
     - ``float | None``
     - No
     - ``0.5``
     - Maximum permitted modal PML energy fraction; None disables PML-mode filtering.
   * - ``dense_linearization_limit``
     - ``int``
     - No
     - ``700``
     - Largest linearized eigenproblem dimension allowed for dense eigensolution.
   * - ``max_refinements``
     - ``int``
     - No
     - ``2``
     - Maximum mesh refinements after the initial solve; zero performs one fixed-mesh solve.
   * - ``adaptive_tolerance``
     - ``float``
     - No
     - ``0.05``
     - Relative discretization-residual stopping threshold.
   * - ``max_elements``
     - ``int | None``
     - No
     - ``None``
     - Maximum element budget for adaptive refinement.
   * - ``max_dofs``
     - ``int | None``
     - No
     - ``None``
     - Maximum candidate field-space DOF budget before eliminating boundary DOFs.
   * - ``selection``
     - ``ModeSelection | None``
     - No
     - ``None``
     - Physical mode filters set by fem.ModeSelection(...). Use this in place of separate direction, power ratio and PML limits.
   * - ``tracking``
     - ``bool | ModeTracking``
     - No
     - ``False``
     - Use True for defaults or pass fem.ModeTracking(...). Follows field branches across solves or a sweep.
   * - ``reference``
     - ``Mode set or port mapping or None``
     - No
     - ``None``
     - Previous mode set, including a result from fem.load. Implies tracking. Driven antenna solves and sweeps take a mapping from port names to mode sets.

Returns: the typed result stored in ``result``.

``PeriodicModeSolver2D.sweep``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    PeriodicModeSolver2D.sweep(*, frequencies, max_refinements=2, adaptive_tolerance=0.05, adaptation_frequencies=None, tracking=False, reference=None, selection=None, **solve_options)

Solve on the final mesh. Optional field tracking preserves native result order.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``frequencies``
     - ``Sequence[float]``
     - Yes
     - ``—``
     - Strictly increasing positive frequencies in hertz.
   * - ``max_refinements``
     - ``int``
     - No
     - ``2``
     - Maximum mesh refinements after the initial solve; zero performs one fixed-mesh solve.
   * - ``adaptive_tolerance``
     - ``float | None``
     - No
     - ``0.05``
     - Relative discretization-residual stopping threshold.
   * - ``adaptation_frequencies``
     - ``Sequence[float] | None``
     - No
     - ``None``
     - Optional sweep frequencies at which to adapt before the highest frequency.
   * - ``tracking``
     - ``bool | ModeTracking``
     - No
     - ``False``
     - Use True for defaults or pass fem.ModeTracking(...). Follows field branches across solves or a sweep.
   * - ``reference``
     - ``Mode set or port mapping or None``
     - No
     - ``None``
     - Previous mode set, including a result from fem.load. Implies tracking. Driven antenna solves and sweeps take a mapping from port names to mode sets.
   * - ``selection``
     - ``ModeSelection | None``
     - No
     - ``None``
     - Physical mode filters set by fem.ModeSelection(...). Use this in place of separate direction, power ratio and PML limits.
   * - ``solve_options``
     - ``**kwargs``
     - No
     - ``—``
     - Additional keyword arguments forwarded to solve().

Returns: a frequency-ordered sweep result.

``PeriodicModeSolver2D.show``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    PeriodicModeSolver2D.show(*, block=True)

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``block``
     - ``bool``
     - No
     - ``True``
     - Wait for the interactive viewer window to close when true.

Returns: the interactive viewer window.

``PeriodicModeSolver3D``
~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    PeriodicModeSolver3D(*, frequency, x_range, y_range, z_range, background_material=materials.vacuum, boundary=materials.PEC)

Solve complex fixed-frequency Bloch propagation in a tetrahedral cell.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``frequency``
     - ``float``
     - Yes
     - ``—``
     - Operating frequency in hertz; finite and positive.
   * - ``x_range``
     - ``float | tuple[float, float]``
     - Yes
     - ``—``
     - Physical x extent or increasing bounds, in metres.
   * - ``y_range``
     - ``float | tuple[float, float]``
     - Yes
     - ``—``
     - Physical y extent or increasing bounds, in metres.
   * - ``z_range``
     - ``float | tuple[float, float]``
     - Yes
     - ``—``
     - Physical z extent or increasing bounds, in metres.
   * - ``background_material``
     - ``materials.Material``
     - No
     - ``materials.vacuum``
     - Bulk Material assigned to unfilled space.
   * - ``boundary``
     - ``materials.IdealBoundary``
     - No
     - ``materials.PEC``
     - Exterior boundary preset (materials.PEC or materials.PMC).

Returns: a configured ``PeriodicModeSolver3D``.

``PeriodicModeSolver3D.add_geometry``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    PeriodicModeSolver3D.add_geometry(*, shape, material, name=None, clip=False)

Assign a predefined material to a continuous shape in metres.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``shape``
     - ``Shape``
     - Yes
     - ``—``
     - Continuous fem.shapes object in metres.
   * - ``material``
     - ``MaterialAssignment``
     - Yes
     - ``—``
     - Bulk Material, ideal boundary (PEC/PMC), or supported SIBC assignment.
   * - ``name``
     - ``str | None``
     - No
     - ``None``
     - Optional label for identification, charges, and diagnostics.
   * - ``clip``
     - ``bool``
     - No
     - ``False``
     - Intersect out-of-bounds shapes with the solver domain when true; otherwise raise GeometryError.

Returns: the configured geometry handle.

``PeriodicModeSolver3D.add_box``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    PeriodicModeSolver3D.add_box(*, x_range, y_range, z_range, material, name=None, clip=False)

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``x_range``
     - ``float | tuple[float, float]``
     - Yes
     - ``—``
     - Physical x extent or increasing bounds, in metres.
   * - ``y_range``
     - ``float | tuple[float, float]``
     - Yes
     - ``—``
     - Physical y extent or increasing bounds, in metres.
   * - ``z_range``
     - ``float | tuple[float, float]``
     - Yes
     - ``—``
     - Physical z extent or increasing bounds, in metres.
   * - ``material``
     - ``MaterialAssignment``
     - Yes
     - ``—``
     - Bulk Material, ideal boundary (PEC/PMC), or supported SIBC assignment.
   * - ``name``
     - ``str | None``
     - No
     - ``None``
     - Optional label for identification, charges, and diagnostics.
   * - ``clip``
     - ``bool``
     - No
     - ``False``
     - Intersect out-of-bounds shapes with the solver domain when true; otherwise raise GeometryError.

Returns: the configured geometry handle.

``PeriodicModeSolver3D.add_sphere``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    PeriodicModeSolver3D.add_sphere(*, center, radius, material, name=None, clip=False)

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``center``
     - ``tuple[float, ...]``
     - Yes
     - ``—``
     - Physical centre coordinates in metres.
   * - ``radius``
     - ``float``
     - Yes
     - ``—``
     - Positive radius in metres.
   * - ``material``
     - ``MaterialAssignment``
     - Yes
     - ``—``
     - Bulk Material, ideal boundary (PEC/PMC), or supported SIBC assignment.
   * - ``name``
     - ``str | None``
     - No
     - ``None``
     - Optional label for identification, charges, and diagnostics.
   * - ``clip``
     - ``bool``
     - No
     - ``False``
     - Intersect out-of-bounds shapes with the solver domain when true; otherwise raise GeometryError.

Returns: the configured geometry handle.

``PeriodicModeSolver3D.add_cylinder``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    PeriodicModeSolver3D.add_cylinder(*, center, radius, z_range, material, name=None, clip=False)

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``center``
     - ``tuple[float, ...]``
     - Yes
     - ``—``
     - Physical centre coordinates in metres.
   * - ``radius``
     - ``float``
     - Yes
     - ``—``
     - Positive radius in metres.
   * - ``z_range``
     - ``float | tuple[float, float]``
     - Yes
     - ``—``
     - Physical z extent or increasing bounds, in metres.
   * - ``material``
     - ``MaterialAssignment``
     - Yes
     - ``—``
     - Bulk Material, ideal boundary (PEC/PMC), or supported SIBC assignment.
   * - ``name``
     - ``str | None``
     - No
     - ``None``
     - Optional label for identification, charges, and diagnostics.
   * - ``clip``
     - ``bool``
     - No
     - ``False``
     - Intersect out-of-bounds shapes with the solver domain when true; otherwise raise GeometryError.

Returns: the configured geometry handle.

``PeriodicModeSolver3D.set_material``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    PeriodicModeSolver3D.set_material(*, geometry, material)

Reassign a predefined material and invalidate mesh/result.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``geometry``
     - ``Handle | Shape | str``
     - Yes
     - ``—``
     - Handle returned by add_geometry or a geometry helper.
   * - ``material``
     - ``MaterialAssignment``
     - Yes
     - ``—``
     - Bulk Material, ideal boundary (PEC/PMC), or supported SIBC assignment.

Returns: the configured geometry handle.

``PeriodicModeSolver3D.set_shape``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    PeriodicModeSolver3D.set_shape(*, geometry, shape)

Replace a shape in metres and invalidate mesh/result.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``geometry``
     - ``Handle | Shape | str``
     - Yes
     - ``—``
     - Handle returned by add_geometry or a geometry helper.
   * - ``shape``
     - ``Shape``
     - Yes
     - ``—``
     - Continuous fem.shapes object in metres.

Returns: the configured geometry handle.

``PeriodicModeSolver3D.set_boundary``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    PeriodicModeSolver3D.set_boundary(*, material)

Set the exterior PEC/PMC wall; internal SIBC uses geometry assignment.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``material``
     - ``MaterialAssignment``
     - Yes
     - ``—``
     - Exterior wall preset (materials.PEC or materials.PMC).

Returns: None.

``PeriodicModeSolver3D.add_mesh_refinement``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    PeriodicModeSolver3D.add_mesh_refinement(*, shape, max_element_size, name=None)

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``shape``
     - ``Shape3D``
     - Yes
     - ``—``
     - Continuous fem.shapes object in metres.
   * - ``max_element_size``
     - ``float``
     - Yes
     - ``—``
     - Maximum initial element edge length in metres.
   * - ``name``
     - ``str | None``
     - No
     - ``None``
     - Optional label for identification, charges, and diagnostics.

Returns: the local mesh-refinement specification.

``PeriodicModeSolver3D.add_pml``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    PeriodicModeSolver3D.add_pml(*, thickness='auto', order=3, sigma_max=None, direction='all', target_reflection=0.0001, neff_relative_tolerance=0.01, neff_absolute_tolerance=1e-05, max_pml_checks=3)

Add a transverse PML. Automatic strength checks matched complex effective indices at solve time.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``thickness``
     - ``float | Literal['auto']``
     - No
     - ``'auto'``
     - Width in metres, or 'auto' (up to one third background wavelength, limited by clearance).
   * - ``order``
     - ``int``
     - No
     - ``3``
     - Polynomial order of the PML stretch profile.
   * - ``sigma_max``
     - ``float, Literal['auto'] | None``
     - No
     - ``None``
     - 'auto' tunes strength from target_reflection and checks modal convergence; None picks 'auto' for automatic thickness and 5.0 for numeric thickness.
   * - ``direction``
     - ``str``
     - No
     - ``'all'``
     - Transverse face (e.g. 'x+'), axis pair, or 'all' transverse faces.
   * - ``target_reflection``
     - ``float``
     - No
     - ``0.0001``
     - Normal-incidence round-trip field amplitude in (0, 1) used to initialize automatic strength.
   * - ``neff_relative_tolerance``
     - ``float``
     - No
     - ``0.01``
     - Relative tolerance on real and imaginary effective-index components under a stronger PML.
   * - ``neff_absolute_tolerance``
     - ``float``
     - No
     - ``1e-05``
     - Absolute effective-index tolerance for each component, including near zero.
   * - ``max_pml_checks``
     - ``int``
     - No
     - ``3``
     - Maximum fixed-mesh PML strength comparisons per mesh and frequency.

Returns: the configured transverse ``PMLSpec`` profile.

``PeriodicModeSolver3D.remove``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    PeriodicModeSolver3D.remove(*, geometry)

Remove an object and invalidate its mesh/result.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``geometry``
     - ``Handle | Shape | str``
     - Yes
     - ``—``
     - Handle returned by add_geometry or a geometry helper.

Returns: None.

``PeriodicModeSolver3D.refine``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    PeriodicModeSolver3D.refine(factor=2.0)

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``factor``
     - ``float``
     - No
     - ``2.0``
     - Mesh refinement factor greater than one.

Returns: the refined mesh stored in ``mesh_data``.

``PeriodicModeSolver3D.mesh``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    PeriodicModeSolver3D.mesh(preset=None, *, geometry_tolerance=None, max_element_size=None, wavelength_elements=None, material_aware=True, element_order=2, geometry_order=2, quadrature_order=5)

Build the initial mesh; solve() may subsequently refine it.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``preset``
     - ``str | None``
     - No
     - ``None``
     - Initial RF mesh preset, from 'Extremely coarse' through 'Normal' to 'Extremely fine'.
   * - ``geometry_tolerance``
     - ``float | None``
     - No
     - ``None``
     - Target chord sagitta on curved CAD boundaries in metres; None uses curvature sizing.
   * - ``max_element_size``
     - ``float | None``
     - No
     - ``None``
     - Maximum initial element edge length in metres.
   * - ``wavelength_elements``
     - ``int | None``
     - No
     - ``None``
     - Minimum initial elements per local wavelength.
   * - ``material_aware``
     - ``bool``
     - No
     - ``True``
     - Scale initial mesh sizing by local material contrast/wavelength.
   * - ``element_order``
     - ``int``
     - No
     - ``2``
     - Field interpolation order (1 or 2).
   * - ``geometry_order``
     - ``int | str``
     - No
     - ``2``
     - Coordinate mapping degree, 1 (Q1), 2 (Q2, default) or 3 (Q3). Also accepts the Q labels.
   * - ``quadrature_order``
     - ``int``
     - No
     - ``5``
     - Polynomial integration degree for finite-element assembly.

Returns: the initial mesh stored in ``mesh_data``.

``PeriodicModeSolver3D.configure_adaptivity``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    PeriodicModeSolver3D.configure_adaptivity(*, minimum_quality=None, max_growth=None, stagnation_window=3, minimum_reduction=0.01, anisotropic=False, marking_strategy=None, marking_fraction=None, refinement_factor=2.0, target_growth=1.7)

Choose which cells to refine and configure candidate acceptance limits.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``minimum_quality``
     - ``float | None``
     - No
     - ``None``
     - Optional lower bound on candidate simplex mean-ratio quality.
   * - ``max_growth``
     - ``float | None``
     - No
     - ``None``
     - Optional maximum candidate-to-previous element-count ratio.
   * - ``stagnation_window``
     - ``int | None``
     - No
     - ``3``
     - Consecutive insufficient residual reductions before stopping; None disables.
   * - ``minimum_reduction``
     - ``float``
     - No
     - ``0.01``
     - Minimum fractional residual reduction per pass for the stagnation check.
   * - ``anisotropic``
     - ``bool``
     - No
     - ``False``
     - Use a directional MMG metric from local residual gradients in nonperiodic 2D and 3D.
   * - ``marking_strategy``
     - ``str | None``
     - No
     - ``None``
     - Cell selection rule: 'growth', 'fraction_of_worst_error', 'fraction_of_elements', or 'bulk'.
   * - ``marking_fraction``
     - ``float | None``
     - No
     - ``None``
     - Fraction in (0, 1] for the error- or element-fraction marking rule.
   * - ``refinement_factor``
     - ``float | None``
     - No
     - ``2.0``
     - Local edge reduction factor (> 1). 1D uses bisection.
   * - ``target_growth``
     - ``float``
     - No
     - ``1.7``
     - Target element-count ratio used by growth-based marking.

Returns: None.

``PeriodicModeSolver3D.configure_goal_convergence``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    PeriodicModeSolver3D.configure_goal_convergence(observable=None, *, relative_tolerance=0.01, absolute_tolerance=0.0, minimum_passes=2, consecutive_checks=1)

Stop physical refinement when each component of an observable stabilizes across successive meshes.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``observable``
     - ``Callable | None``
     - No
     - ``None``
     - Callable returning a scalar or fixed-shape array from a result; None disables goal stopping.
   * - ``relative_tolerance``
     - ``float | array-like``
     - No
     - ``0.01``
     - Allowed relative change per observable component across physical meshes.
   * - ``absolute_tolerance``
     - ``float | array-like``
     - No
     - ``0.0``
     - Allowed additive change per observable component (scalar or broadcastable array).
   * - ``minimum_passes``
     - ``int``
     - No
     - ``2``
     - Minimum physical mesh solves including the initial solve.
   * - ``consecutive_checks``
     - ``int``
     - No
     - ``1``
     - Required consecutive passing physical mesh comparisons.

Returns: None.

``PeriodicModeSolver3D.configure_mode_refinement``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    PeriodicModeSolver3D.configure_mode_refinement(weights=None)

Set relative error weights in returned mode order. Zero excludes a mode from adaptation.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``weights``
     - ``Sequence[float] | None``
     - No
     - ``None``
     - Nonnegative relative refinement weight per returned mode (0 excludes a mode; None weights equally).

Returns: None.

``PeriodicModeSolver3D.solve``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    PeriodicModeSolver3D.solve(*, frequency=None, neff_guess=None, num_modes=4, direction='forward', eigensolver='auto', backend='auto', eigensolver_tolerance=1e-10, residual_tolerance=1e-08, divergence_tolerance=0.001, propagation_ratio_tolerance=0.001, max_pml_fraction=0.5, dense_linearization_limit=700, ncv=None, max_iterations=None, random_seed=0, max_refinements=2, adaptive_tolerance=0.05, max_elements=None, max_dofs=None, selection=None, tracking=False, reference=None)

Solve propagation modes, optionally continuing a previous mode set.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``frequency``
     - ``float | None``
     - No
     - ``None``
     - Operating frequency in hertz; finite and positive.
   * - ``neff_guess``
     - ``complex | None``
     - No
     - ``None``
     - Dimensionless complex effective-index search target; None selects automatically.
   * - ``num_modes``
     - ``int``
     - No
     - ``4``
     - Number of modes requested; positive integer.
   * - ``direction``
     - ``Direction``
     - No
     - ``'forward'``
     - Propagation direction for solve(), or target face(s) for add_pml().
   * - ``eigensolver``
     - ``str``
     - No
     - ``'auto'``
     - Eigenproblem algorithm: 'auto', 'dense', or 'sparse'.
   * - ``backend``
     - ``str``
     - No
     - ``'auto'``
     - 'cpu' tries SPARTA on ARM64 or PARDISO on x86-64. 'gpu' tries Apple Metal or NVIDIA CUDA. 'auto' uses problem size and capabilities. 'scipy', 'pardiso', 'cuda-hybrid', 'cuda-resident', 'sparta-cpu' and 'sparta-metal' require the specified runtime. 'hybrid' requires CUDA.
   * - ``eigensolver_tolerance``
     - ``float``
     - No
     - ``1e-10``
     - Algebraic eigensolver convergence tolerance.
   * - ``residual_tolerance``
     - ``float``
     - No
     - ``1e-08``
     - Maximum accepted eigenproblem residual (separate from mesh adaptation).
   * - ``divergence_tolerance``
     - ``float``
     - No
     - ``0.001``
     - Maximum accepted discrete Gauss-law residual.
   * - ``propagation_ratio_tolerance``
     - ``float``
     - No
     - ``0.001``
     - Minimum real-power fraction used to classify a mode as propagating.
   * - ``max_pml_fraction``
     - ``float | None``
     - No
     - ``0.5``
     - Maximum permitted modal PML energy fraction; None disables PML-mode filtering.
   * - ``dense_linearization_limit``
     - ``int``
     - No
     - ``700``
     - Largest linearized eigenproblem dimension allowed for dense eigensolution.
   * - ``ncv``
     - ``int | None``
     - No
     - ``None``
     - Arnoldi subspace dimension; None selects automatically.
   * - ``max_iterations``
     - ``int | None``
     - No
     - ``None``
     - CPU: maximum ARPACK iterations. GPU: maximum Arnoldi operator applications (None allows 13 cycles).
   * - ``random_seed``
     - ``int``
     - No
     - ``0``
     - Seed for reproducible eigensolver starting vectors.
   * - ``max_refinements``
     - ``int``
     - No
     - ``2``
     - Maximum mesh refinements after the initial solve; zero performs one fixed-mesh solve.
   * - ``adaptive_tolerance``
     - ``float``
     - No
     - ``0.05``
     - Relative discretization-residual stopping threshold.
   * - ``max_elements``
     - ``int | None``
     - No
     - ``None``
     - Maximum element budget for adaptive refinement.
   * - ``max_dofs``
     - ``int | None``
     - No
     - ``None``
     - Maximum candidate field-space DOF budget before eliminating boundary DOFs.
   * - ``selection``
     - ``ModeSelection | None``
     - No
     - ``None``
     - Physical mode filters set by fem.ModeSelection(...). Use this in place of separate direction, power ratio and PML limits.
   * - ``tracking``
     - ``bool | ModeTracking``
     - No
     - ``False``
     - Use True for defaults or pass fem.ModeTracking(...). Follows field branches across solves or a sweep.
   * - ``reference``
     - ``Mode set or port mapping or None``
     - No
     - ``None``
     - Previous mode set, including a result from fem.load. Implies tracking. Driven antenna solves and sweeps take a mapping from port names to mode sets.

Returns: the typed result stored in ``result``.

``PeriodicModeSolver3D.sweep``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    PeriodicModeSolver3D.sweep(*, frequencies, max_refinements=2, adaptive_tolerance=0.05, adaptation_frequencies=None, tracking=False, reference=None, selection=None, **solve_options)

Solve on the final mesh. Optional field tracking preserves native result order.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``frequencies``
     - ``Sequence[float]``
     - Yes
     - ``—``
     - Strictly increasing positive frequencies in hertz.
   * - ``max_refinements``
     - ``int``
     - No
     - ``2``
     - Maximum mesh refinements after the initial solve; zero performs one fixed-mesh solve.
   * - ``adaptive_tolerance``
     - ``float | None``
     - No
     - ``0.05``
     - Relative discretization-residual stopping threshold.
   * - ``adaptation_frequencies``
     - ``Sequence[float] | None``
     - No
     - ``None``
     - Optional sweep frequencies at which to adapt before the highest frequency.
   * - ``tracking``
     - ``bool | ModeTracking``
     - No
     - ``False``
     - Use True for defaults or pass fem.ModeTracking(...). Follows field branches across solves or a sweep.
   * - ``reference``
     - ``Mode set or port mapping or None``
     - No
     - ``None``
     - Previous mode set, including a result from fem.load. Implies tracking. Driven antenna solves and sweeps take a mapping from port names to mode sets.
   * - ``selection``
     - ``ModeSelection | None``
     - No
     - ``None``
     - Physical mode filters set by fem.ModeSelection(...). Use this in place of separate direction, power ratio and PML limits.
   * - ``solve_options``
     - ``**kwargs``
     - No
     - ``—``
     - Additional keyword arguments forwarded to solve().

Returns: a frequency-ordered sweep result.

``PeriodicModeSolver3D.show``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    PeriodicModeSolver3D.show(*, block=True)

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``block``
     - ``bool``
     - No
     - ``True``
     - Wait for the interactive viewer window to close when true.

Returns: the interactive viewer window.

Returned results
----------------

``PeriodicModeSet.by_id``
~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    PeriodicModeSet.by_id(mode_id)

Return a uniquely resolved branch. Missing or ambiguous IDs raise KeyError.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``mode_id``
     - ``int``
     - Yes
     - ``—``
     - Nonnegative branch ID, independent of the mode's position in this result.

Returns: the native mode for a resolved branch. Raises KeyError when missing or unresolved.

``PeriodicModeSet.branch_fields``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    PeriodicModeSet.branch_fields(mode_id)

Phase-aligned fields or a Procrustes frame vector within a shared span.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``mode_id``
     - ``int``
     - Yes
     - ``—``
     - Nonnegative branch ID, independent of the mode's position in this result.

Returns: phase-aligned fields for a branch, using the transported basis in a shared span.

``PeriodicModeSet.plot``
~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    PeriodicModeSet.plot(*, component=None, quantity='real', mode=0)

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``component``
     - ``str | None``
     - No
     - ``None``
     - Field component to plot (e.g. 'Ey', 'E vector', 'H vector', 'potential').
   * - ``quantity``
     - ``str``
     - No
     - ``'real'``
     - Displayed field quantity: 'real', 'imag', 'magnitude'/'abs', or 'phase' (static fields: 'real' or 'magnitude').
   * - ``mode``
     - ``int``
     - No
     - ``0``
     - Zero-based mode index.

Returns: a PyVista plotter for ``'E vector'``/``'H vector'`` views or a Matplotlib Figure for scalar views.

``PeriodicModeSet.show``
~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    PeriodicModeSet.show(*, block=True)

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``block``
     - ``bool``
     - No
     - ``True``
     - Wait for the interactive viewer window to close when true.

Returns: the interactive viewer window.

``PeriodicModeSet.save``
~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    PeriodicModeSet.save(path)

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``path``
     - ``str | PathLike``
     - Yes
     - ``—``
     - HDF5 archive path. Saving is atomic; loading does not run a solver.

Returns: the written HDF5 ``Path``.

``PeriodicModeSet.mode``
~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    PeriodicModeSet.mode(number)

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``number``
     - ``int``
     - Yes
     - ``—``
     - Zero-based mode index.

Returns: the selected mode.

``PeriodicModeSet.by_polarization``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    PeriodicModeSet.by_polarization(polarization)

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``polarization``
     - ``str``
     - Yes
     - ``—``
     - 2D polarization: 'TE', 'TM', or 'both' (for result filtering, 'TE' or 'TM').

Returns: a filtered mode collection.

``PeriodicSweepResult.branch``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    PeriodicSweepResult.branch(mode_id)

Modes in sweep order with None at missing and unresolved samples.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``mode_id``
     - ``int``
     - Yes
     - ``—``
     - Nonnegative branch ID, independent of the mode's position in this result.

Returns: a tuple of native modes in sweep order, with None for missing or unresolved branches.

``PeriodicSweepResult.from_results``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    PeriodicSweepResult.from_results(results)

Combine solved periodic mode sets into a frequency or parameter sweep.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``results``
     - ``Sequence[PeriodicModeSet]``
     - Yes
     - ``—``
     - Nonempty sequence of completed periodic mode sets in sweep order.

Returns: a ``PeriodicSweepResult``.

``PeriodicSweepResult.plot_dispersion``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    PeriodicSweepResult.plot_dispersion(*, show=False, connect=None)

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``show``
     - ``bool``
     - No
     - ``False``
     - Open the plot window when true.
   * - ``connect``
     - ``bool | None``
     - No
     - ``None``
     - Connect adjacent samples of the same tracked branch or, without tracking, of the same rank. None connects only tracked branches.

Returns: a Matplotlib Figure.

``PeriodicSweepResult.plot``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    PeriodicSweepResult.plot(*, case=0, component='Ey', quantity='real', mode=0)

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``case``
     - ``int``
     - No
     - ``0``
     - Zero-based sweep case index.
   * - ``component``
     - ``str | None``
     - No
     - ``'Ey'``
     - Field component to plot (e.g. 'Ey', 'E vector', 'H vector', 'potential').
   * - ``quantity``
     - ``str | None``
     - No
     - ``'real'``
     - Displayed field quantity: 'real', 'imag', 'magnitude'/'abs', or 'phase' (static fields: 'real' or 'magnitude').
   * - ``mode``
     - ``int``
     - No
     - ``0``
     - Zero-based mode index.

Returns: a PyVista plotter for ``'E vector'``/``'H vector'`` views or a Matplotlib Figure for scalar views.

``PeriodicSweepResult.show``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    PeriodicSweepResult.show(*, block=True)

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``block``
     - ``bool``
     - No
     - ``True``
     - Wait for the interactive viewer window to close when true.

Returns: the interactive viewer window.

``PeriodicSweepResult.save``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    PeriodicSweepResult.save(path)

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``path``
     - ``str | PathLike``
     - Yes
     - ``—``
     - HDF5 archive path. Saving is atomic; loading does not run a solver.

Returns: the written HDF5 ``Path``.

Result attributes and diagnostics
---------------------------------

.. list-table:: Key result properties
   :header-rows: 1
   :widths: 28 22 50

   * - Attribute
     - Type / units
     - Meaning
   * - ``modes[i]`` / ``modes.neff`` / ``modes.beta``
     - PeriodicMode / complex arrays
     - Zero-based Bloch mode access, complex effective index, and propagation constant (rad/m).
   * - ``mode.native_neff`` / ``mode.native_fields``
     - complex / sampled envelope
     - Index and envelope in the gauge of the finite-element coefficients and pencil residual.
   * - ``mode.alpha`` / ``mode.pml_fraction`` / ``mode.residual``
     - float
     - Attenuation ``-Im(beta)`` (Np/m), PML energy fraction, and QEP residual.
   * - ``mode.fields``
     - PeriodicSampledFields
     - Sampled periodic field envelopes (Bloch phase ``exp(-i*beta*z)`` is stored separately).
   * - ``mode.mode_id``
     - int or None
     - Field identity in a tracked sweep. An unresolved span lists ``branch_ids`` in the mode metadata.
   * - ``mode.period`` / ``mode.bloch_multiplier``
     - float / complex
     - Unit-cell period (m) and Floquet multiplier ``exp(-i*beta*L)``.
   * - ``sweep.frequencies`` / ``sweep.neff``
     - float array / tuple of complex arrays
     - Ascending frequencies (Hz) and one effective-index array per case. HDF5 sweeps load cases lazily.
   * - ``mesh_data`` / ``solve_info``
     - MeshSnapshot / Mapping
     - Read-only mesh view, PML convergence flags, and adaptive refinement history.

Field tracking
--------------

Set ``tracking=True`` to use defaults or pass ``fem.ModeTracking(...)``. A ``reference`` enables tracking automatically. A saved case from ``fem.load`` can supply the reference. ``mode.mode_id`` identifies a branch. ``mode.tracking`` exposes status, overlaps, cluster ID and size, branch IDs, phase and symmetry labels. Use ``branch_fields(mode_id)`` to retrieve the Procrustes frame in a shared subspace.

.. list-table:: fem.ModeTracking keyword arguments
   :header-rows: 1
   :widths: 27 13 60

   * - Key
     - Default
     - Meaning
   * - ``overlap_threshold``
     - ``0.5``
     - Minimum squared individual or worst principal cosine in (0, 1].
   * - ``degeneracy_tolerance``
     - ``'auto'``
     - Initial cluster diameter of 1e-4 for linear and 1e-5 for quadratic elements, scaled by the larger of one and the spectral magnitude. A positive number fixes the search window.
   * - ``phase_alignment``
     - ``True``
     - Align the scalar phase of matched fields for the viewer and branch_fields.
   * - ``symmetry``
     - ``'auto'``
     - ModeSolver2D checks Cinfv and C1v through C8v. Pass None to skip symmetry or require a verified group by name.
   * - ``symmetry_tolerance``
     - ``0.25``
     - Maximum sampled symmetry residual for ModeSolver2D.

.. list-table:: fem.ModeSelection keyword arguments
   :header-rows: 1
   :widths: 30 13 57

   * - Key
     - Default
     - Meaning
   * - ``direction``
     - ``'forward'``
     - Forward includes right-decaying modes. Backward includes left-decaying modes. All includes indeterminate roots. The 1D scalar solver and numerical ports support forward only.
   * - ``propagating_only``
     - ``False``
     - Exclude evanescent and indeterminate roots.
   * - ``propagation_ratio_tolerance``
     - ``1e-3``
     - Minimum absolute ratio of real to complex power magnitude.
   * - ``max_pml_fraction``
     - ``0.5``
     - Upper bound on the energy-like fraction in the PML. None disables this bound.
   * - ``max_pml_growth``
     - ``1.1``
     - Maximum outer-to-inner RMS field ratio at excited PML faces. None disables this bound.
   * - ``brillouin_zone``
     - ``'first'``
     - Periodic propagation only. Search one reciprocal interval and report the index and envelope in the first zone. Use 'extended' for a particular spatial harmonic.

Persistence, errors, and backends
---------------------------------

``fem.load``
~~~~~~~~~~~~

.. code-block:: python

    fem.load(path)

Load a typed FEM archive. Sweep fields stay on disk until a case is accessed.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``path``
     - ``str | os.PathLike[str]``
     - Yes
     - ``—``
     - HDF5 archive path. Saving is atomic; loading does not run a solver.

Returns: a typed result. Sweep fields load on demand. Reopen the archive after replacing the file.

- **Errors:** Invalid configuration or geometry raises ``ConfigurationError`` or ``GeometryError``; unsupported material/backend combinations raise ``BackendCapabilityError``; meshing and numerical failures raise ``MeshError`` or ``SolverError``; calling ``show()`` before solving raises ``NoResultError``; invalid archives raise ``PersistenceError``. All derive from ``FEMError`` (see `common API <common.rst>`_).
- **Backends:** ``backend='auto'`` selects by problem size, algorithm and available devices. SPARTA supports ARM64 CPUs and Apple Metal GPUs. NVIDIA GPUs use CUDA and x86-64 CPUs can use PARDISO. ``'cpu'``, ``'hybrid'``, and ``'gpu'`` select an execution path explicitly (see `acceleration <../acceleration.md>`_).
