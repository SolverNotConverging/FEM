fem.eigenfrequency API reference
================================

.. contents:: On this page
   :local:
   :depth: 2

Version 3.0.0. For guided walkthroughs and complete examples, see the `eigenfrequency solver guide <../solvers/eigenfrequency.rst>`_. Shared materials, shapes, constants, and errors are documented in the `common API <common.rst>`_, and adaptive refinement options in the `adaptivity API <adaptivity.rst>`_.

Overview and conventions
------------------------

Cavity and Bloch resonances with frequency-independent complex diagonal materials and Cartesian PML.

- **Units and keywords:** Lengths are in metres, frequencies in hertz, and constitutive values are relative. Solver configuration uses keyword arguments.
- **Lifecycle:** Call ``mesh()`` to discretize (or let ``solve()`` build the mesh automatically), ``solve()`` or ``sweep()`` to compute results, and ``show()``, ``plot()``, or ``save(path)`` explicitly. Geometry edits invalidate ``mesh_data`` and ``result``; remeshing invalidates ``result``.
- **Adaptive defaults:** Optional uniform refinement with max_refinements=0 by default.
- **Plotting and display:** ``plot()`` returns a PyVista plotter for physical electric or magnetic vectors or Cartesian components without opening a window. With the ``viewer`` extra, ``show(block=True)`` opens the interactive viewer and waits until closed (``block=False`` returns immediately).
- **Persistence:** ``save(path)`` writes an atomic ``fem-results`` HDF5 archive (schema ``2.0``). Reopen any saved archive with ``fem.load(path)`` without re-solving.

Supported exports
-----------------

.. list-table:: Exports from fem.eigenfrequency
   :header-rows: 1
   :widths: 28 72

   * - Symbol
     - Role
   * - ``EigenfrequencySolver2D``
     - Scalar TE/TM eigenfrequencies in the x-z plane.
   * - ``EigenfrequencySolver3D``
     - Full-vector Maxwell eigenfrequencies.
   * - ``EigenfrequencyMode``
     - One complex resonance and its sampled physical fields.
   * - ``EigenfrequencyModes``
     - Resonances at one Bloch wavevector.
   * - ``EigenfrequencySweep``
     - Wavevector-ordered cases sharing one final mesh.
   * - ``SampledGap``
     - Gap edges and their reduced wavevectors.

Solver construction and operations
----------------------------------

``EigenfrequencySolver2D``
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    EigenfrequencySolver2D(*, x_range, z_range, periodic_axes=(), polarization='both', background_material=materials.vacuum, boundary=materials.PEC)

Scalar Ey (TE) and Hy (TM) eigenfrequencies in the x-z plane.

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
   * - ``periodic_axes``
     - ``tuple``
     - No
     - ``()``
     - Axes with paired Bloch faces, in reduced wavevector order.
   * - ``polarization``
     - ``str``
     - No
     - ``'both'``
     - TE (Ey), TM (Hy), or both.
   * - ``background_material``
     - ``Material``
     - No
     - ``materials.vacuum``
     - Bulk Material assigned to unfilled space.
   * - ``boundary``
     - ``IdealBoundary``
     - No
     - ``materials.PEC``
     - Exterior boundary preset (materials.PEC or materials.PMC).

Returns: a configured ``EigenfrequencySolver2D``.

``EigenfrequencySolver2D.add_geometry``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    EigenfrequencySolver2D.add_geometry(*, shape, material, name=None, clip=False)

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

``EigenfrequencySolver2D.add_rectangle``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    EigenfrequencySolver2D.add_rectangle(*, x_range, z_range, material, name=None, clip=False)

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

``EigenfrequencySolver2D.add_circle``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    EigenfrequencySolver2D.add_circle(*, center, radius, material, name=None, clip=False)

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

``EigenfrequencySolver2D.add_polygon``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    EigenfrequencySolver2D.add_polygon(*, points, material, name=None, clip=False)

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

``EigenfrequencySolver2D.add_pml``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    EigenfrequencySolver2D.add_pml(*, thickness, direction='all', sigma_max=None, order=3)

Place a polynomial PML inside the selected nonperiodic box faces.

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
     - Yes
     - ``—``
     - PML thickness inside each selected face, in metres.
   * - ``direction``
     - ``str | Sequence[float]``
     - No
     - ``'all'``
     - Nonperiodic face, axis pair, or all nonperiodic faces.
   * - ``sigma_max``
     - ``float | Literal['auto'] | None``
     - No
     - ``None``
     - Dimensionless stretch strength. None uses the target frequency.
   * - ``order``
     - ``int``
     - No
     - ``3``
     - Polynomial order of the PML stretch profile.

Returns: the configured PML profile.

``EigenfrequencySolver2D.mesh``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    EigenfrequencySolver2D.mesh(*, max_element_size=None, element_order=1, geometry_order=2)

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``max_element_size``
     - ``float | None``
     - No
     - ``None``
     - Maximum initial element edge length in metres.
   * - ``element_order``
     - ``int``
     - No
     - ``1``
     - Field interpolation order (1 or 2).
   * - ``geometry_order``
     - ``int | str``
     - No
     - ``2``
     - Coordinate mapping degree, 1 (Q1), 2 (Q2, default) or 3 (Q3). Also accepts the Q labels.

Returns: the initial mesh stored in ``mesh_data``.

``EigenfrequencySolver2D.solve``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    EigenfrequencySolver2D.solve(*, num_modes=4, target_frequency=None, kpoint=None, phase_rad=None, backend='auto', eigensolver_tolerance=1e-09, check_pml=True, pml_tolerance=0.05, max_refinements=0, adaptive_tolerance=0.02, tracking=False, reference=None)

Solve for physical complex frequencies in Hz at one Bloch phase.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``num_modes``
     - ``int | None``
     - No
     - ``4``
     - Number of modes requested; positive integer.
   * - ``target_frequency``
     - ``object``
     - No
     - ``None``
     - Optional real shift target in Hz. Omit for lowest bands.
   * - ``kpoint``
     - ``object``
     - No
     - ``None``
     - Reduced reciprocal coordinates. Defaults to the zone center.
   * - ``phase_rad``
     - ``object``
     - No
     - ``None``
     - Phase advance in radians keyed by periodic axis.
   * - ``backend``
     - ``str``
     - No
     - ``'auto'``
     - 'cpu' tries SPARTA on ARM64 or PARDISO on x86-64. 'gpu' tries Apple Metal or NVIDIA CUDA. 'auto' uses problem size and capabilities. 'scipy', 'pardiso', 'cuda-hybrid', 'cuda-resident', 'sparta-cpu' and 'sparta-metal' require the specified runtime. 'hybrid' requires CUDA.
   * - ``eigensolver_tolerance``
     - ``float``
     - No
     - ``1e-09``
     - Algebraic eigensolver convergence tolerance.
   * - ``check_pml``
     - ``bool``
     - No
     - ``True``
     - Compare the complex pole with a 35 percent stronger PML.
   * - ``pml_tolerance``
     - ``float | None``
     - No
     - ``0.05``
     - Relative convergence tolerance for oscillation and damping.
   * - ``max_refinements``
     - ``int``
     - No
     - ``0``
     - Maximum mesh refinements after the initial solve; zero performs one fixed-mesh solve.
   * - ``adaptive_tolerance``
     - ``float | None``
     - No
     - ``0.02``
     - Relative mesh-to-mesh tolerance for real and imaginary frequency.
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

``EigenfrequencySolver2D.sweep``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    EigenfrequencySolver2D.sweep(*, kpoints, num_modes=4, target_frequency=None, backend='auto', eigensolver_tolerance=1e-09, check_pml=True, pml_tolerance=0.05, max_refinements=0, adaptive_tolerance=0.02, refinement_policy='first', tracking=False, reference=None)

Use a common mesh, refining once at the first point or verifying every point.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``kpoints``
     - ``object``
     - Yes
     - ``—``
     - Matrix of reduced reciprocal coordinates in path or grid order.
   * - ``num_modes``
     - ``int | None``
     - No
     - ``4``
     - Number of modes requested; positive integer.
   * - ``target_frequency``
     - ``object``
     - No
     - ``None``
     - Optional real shift target in Hz. Omit for lowest bands.
   * - ``backend``
     - ``str``
     - No
     - ``'auto'``
     - 'cpu' tries SPARTA on ARM64 or PARDISO on x86-64. 'gpu' tries Apple Metal or NVIDIA CUDA. 'auto' uses problem size and capabilities. 'scipy', 'pardiso', 'cuda-hybrid', 'cuda-resident', 'sparta-cpu' and 'sparta-metal' require the specified runtime. 'hybrid' requires CUDA.
   * - ``eigensolver_tolerance``
     - ``float``
     - No
     - ``1e-09``
     - Algebraic eigensolver convergence tolerance.
   * - ``check_pml``
     - ``bool``
     - No
     - ``True``
     - Compare the complex pole with a 35 percent stronger PML.
   * - ``pml_tolerance``
     - ``float | None``
     - No
     - ``0.05``
     - Relative convergence tolerance for oscillation and damping.
   * - ``max_refinements``
     - ``int``
     - No
     - ``0``
     - Zero uses the current mesh. A positive budget allows one shared update with first, or up to the requested number with all.
   * - ``adaptive_tolerance``
     - ``float | None``
     - No
     - ``0.02``
     - Relative mesh-to-mesh tolerance for real and imaginary frequency.
   * - ``refinement_policy``
     - ``str``
     - No
     - ``'first'``
     - Use 'first' to check the first wavevector or 'all' to compare every sampled mode across shared meshes.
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

Returns: a wavevector-ordered EigenfrequencySweep.

``EigenfrequencySolver2D.show``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    EigenfrequencySolver2D.show(*, block=True)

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

``EigenfrequencySolver3D``
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    EigenfrequencySolver3D(*, x_range, y_range, z_range, periodic_axes=(), background_material=materials.vacuum, boundary=materials.PEC)

Full-vector H(curl) Maxwell eigenfrequencies on a tetrahedral mesh.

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
   * - ``periodic_axes``
     - ``tuple``
     - No
     - ``()``
     - Axes with paired Bloch faces, in reduced wavevector order.
   * - ``background_material``
     - ``Material``
     - No
     - ``materials.vacuum``
     - Bulk Material assigned to unfilled space.
   * - ``boundary``
     - ``IdealBoundary``
     - No
     - ``materials.PEC``
     - Exterior boundary preset (materials.PEC or materials.PMC).

Returns: a configured ``EigenfrequencySolver3D``.

``EigenfrequencySolver3D.add_geometry``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    EigenfrequencySolver3D.add_geometry(*, shape, material, name=None, clip=False)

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

``EigenfrequencySolver3D.add_box``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    EigenfrequencySolver3D.add_box(*, x_range, y_range, z_range, material, name=None, clip=False)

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

``EigenfrequencySolver3D.add_sphere``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    EigenfrequencySolver3D.add_sphere(*, center, radius, material, name=None, clip=False)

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

``EigenfrequencySolver3D.add_cylinder``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    EigenfrequencySolver3D.add_cylinder(*, center, radius, z_range, material, name=None, clip=False)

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

``EigenfrequencySolver3D.add_pml``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    EigenfrequencySolver3D.add_pml(*, thickness, direction='all', sigma_max=None, order=3)

Place a polynomial PML inside the selected nonperiodic box faces.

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
     - Yes
     - ``—``
     - PML thickness inside each selected face, in metres.
   * - ``direction``
     - ``str | Sequence[float]``
     - No
     - ``'all'``
     - Nonperiodic face, axis pair, or all nonperiodic faces.
   * - ``sigma_max``
     - ``float | Literal['auto'] | None``
     - No
     - ``None``
     - Dimensionless stretch strength. None uses the target frequency.
   * - ``order``
     - ``int``
     - No
     - ``3``
     - Polynomial order of the PML stretch profile.

Returns: the configured PML profile.

``EigenfrequencySolver3D.mesh``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    EigenfrequencySolver3D.mesh(*, max_element_size=None, element_order=1, geometry_order=2)

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``max_element_size``
     - ``float | None``
     - No
     - ``None``
     - Maximum initial element edge length in metres.
   * - ``element_order``
     - ``int``
     - No
     - ``1``
     - Field interpolation order (1 or 2).
   * - ``geometry_order``
     - ``int | str``
     - No
     - ``2``
     - Coordinate mapping degree, 1 (Q1), 2 (Q2, default) or 3 (Q3). Also accepts the Q labels.

Returns: the initial mesh stored in ``mesh_data``.

``EigenfrequencySolver3D.solve``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    EigenfrequencySolver3D.solve(*, num_modes=4, target_frequency=None, kpoint=None, phase_rad=None, backend='auto', eigensolver_tolerance=1e-09, check_pml=True, pml_tolerance=0.05, max_refinements=0, adaptive_tolerance=0.02, tracking=False, reference=None)

Solve for physical complex frequencies in Hz at one Bloch phase.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``num_modes``
     - ``int | None``
     - No
     - ``4``
     - Number of modes requested; positive integer.
   * - ``target_frequency``
     - ``object``
     - No
     - ``None``
     - Optional real shift target in Hz. Omit for lowest bands.
   * - ``kpoint``
     - ``object``
     - No
     - ``None``
     - Reduced reciprocal coordinates. Defaults to the zone center.
   * - ``phase_rad``
     - ``object``
     - No
     - ``None``
     - Phase advance in radians keyed by periodic axis.
   * - ``backend``
     - ``str``
     - No
     - ``'auto'``
     - 'cpu' tries SPARTA on ARM64 or PARDISO on x86-64. 'gpu' tries Apple Metal or NVIDIA CUDA. 'auto' uses problem size and capabilities. 'scipy', 'pardiso', 'cuda-hybrid', 'cuda-resident', 'sparta-cpu' and 'sparta-metal' require the specified runtime. 'hybrid' requires CUDA.
   * - ``eigensolver_tolerance``
     - ``float``
     - No
     - ``1e-09``
     - Algebraic eigensolver convergence tolerance.
   * - ``check_pml``
     - ``bool``
     - No
     - ``True``
     - Compare the complex pole with a 35 percent stronger PML.
   * - ``pml_tolerance``
     - ``float | None``
     - No
     - ``0.05``
     - Relative convergence tolerance for oscillation and damping.
   * - ``max_refinements``
     - ``int``
     - No
     - ``0``
     - Maximum mesh refinements after the initial solve; zero performs one fixed-mesh solve.
   * - ``adaptive_tolerance``
     - ``float | None``
     - No
     - ``0.02``
     - Relative mesh-to-mesh tolerance for real and imaginary frequency.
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

``EigenfrequencySolver3D.sweep``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    EigenfrequencySolver3D.sweep(*, kpoints, num_modes=4, target_frequency=None, backend='auto', eigensolver_tolerance=1e-09, check_pml=True, pml_tolerance=0.05, max_refinements=0, adaptive_tolerance=0.02, refinement_policy='first', tracking=False, reference=None)

Use a common mesh, refining once at the first point or verifying every point.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``kpoints``
     - ``object``
     - Yes
     - ``—``
     - Matrix of reduced reciprocal coordinates in path or grid order.
   * - ``num_modes``
     - ``int | None``
     - No
     - ``4``
     - Number of modes requested; positive integer.
   * - ``target_frequency``
     - ``object``
     - No
     - ``None``
     - Optional real shift target in Hz. Omit for lowest bands.
   * - ``backend``
     - ``str``
     - No
     - ``'auto'``
     - 'cpu' tries SPARTA on ARM64 or PARDISO on x86-64. 'gpu' tries Apple Metal or NVIDIA CUDA. 'auto' uses problem size and capabilities. 'scipy', 'pardiso', 'cuda-hybrid', 'cuda-resident', 'sparta-cpu' and 'sparta-metal' require the specified runtime. 'hybrid' requires CUDA.
   * - ``eigensolver_tolerance``
     - ``float``
     - No
     - ``1e-09``
     - Algebraic eigensolver convergence tolerance.
   * - ``check_pml``
     - ``bool``
     - No
     - ``True``
     - Compare the complex pole with a 35 percent stronger PML.
   * - ``pml_tolerance``
     - ``float | None``
     - No
     - ``0.05``
     - Relative convergence tolerance for oscillation and damping.
   * - ``max_refinements``
     - ``int``
     - No
     - ``0``
     - Zero uses the current mesh. A positive budget allows one shared update with first, or up to the requested number with all.
   * - ``adaptive_tolerance``
     - ``float | None``
     - No
     - ``0.02``
     - Relative mesh-to-mesh tolerance for real and imaginary frequency.
   * - ``refinement_policy``
     - ``str``
     - No
     - ``'first'``
     - Use 'first' to check the first wavevector or 'all' to compare every sampled mode across shared meshes.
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

Returns: a wavevector-ordered EigenfrequencySweep.

``EigenfrequencySolver3D.show``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    EigenfrequencySolver3D.show(*, block=True)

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

``EigenfrequencyModes.mode``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    EigenfrequencyModes.mode(index=0)

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``index``
     - ``int``
     - No
     - ``0``
     - Zero-based mode index.

Returns: the selected mode.

``EigenfrequencyModes.by_id``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    EigenfrequencyModes.by_id(mode_id)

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

``EigenfrequencyModes.branch_fields``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    EigenfrequencyModes.branch_fields(mode_id)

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

``EigenfrequencyModes.plot``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    EigenfrequencyModes.plot(*, mode=0, component='E', quantity='real')

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``mode``
     - ``int``
     - No
     - ``0``
     - Zero-based mode index.
   * - ``component``
     - ``str | None``
     - No
     - ``'E'``
     - Field component to plot (e.g. 'Ey', 'E vector', 'H vector', 'potential').
   * - ``quantity``
     - ``str | None``
     - No
     - ``'real'``
     - Displayed field quantity: 'real', 'imag', 'magnitude'/'abs', or 'phase' (static fields: 'real' or 'magnitude').

Returns: a PyVista plotter for physical electric or magnetic vectors or Cartesian components.

``EigenfrequencyModes.show``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    EigenfrequencyModes.show(*, block=True)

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

``EigenfrequencyModes.save``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    EigenfrequencyModes.save(path)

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

``EigenfrequencySweep.branch``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    EigenfrequencySweep.branch(mode_id)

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

``EigenfrequencySweep.sampled_gaps``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    EigenfrequencySweep.sampled_gaps()

Positive intervals and mesh checks between adjacent sampled bands.

Returns: the requested result data.

``EigenfrequencySweep.plot_dispersion``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    EigenfrequencySweep.plot_dispersion()

Plot real frequencies in sweep order and shade gaps between sampled lossless bands.

Returns: a Matplotlib Figure.

``EigenfrequencySweep.plot``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    EigenfrequencySweep.plot(*, case=0, mode=0, component='E', quantity='real')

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
   * - ``mode``
     - ``int``
     - No
     - ``0``
     - Zero-based mode index.
   * - ``component``
     - ``str | None``
     - No
     - ``'E'``
     - Field component to plot (e.g. 'Ey', 'E vector', 'H vector', 'potential').
   * - ``quantity``
     - ``str | None``
     - No
     - ``'real'``
     - Displayed field quantity: 'real', 'imag', 'magnitude'/'abs', or 'phase' (static fields: 'real' or 'magnitude').

Returns: a PyVista plotter for physical electric or magnetic vectors or Cartesian components.

``EigenfrequencySweep.show``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    EigenfrequencySweep.show(*, block=True)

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

``EigenfrequencySweep.save``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    EigenfrequencySweep.save(path)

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
   * - ``mode.frequency``
     - complex Hz
     - Resonance and temporal decay with positive imaginary part for loss.
   * - ``mode.quality_factor``
     - float
     - Total Q from the complex pole.
   * - ``mode.fields``
     - sampled fields
     - Physical E and H at cell centers.
   * - ``mode.mode_id``
     - int or None
     - Tracked branch through a k-point sweep. The index still gives spectral rank. A shared span has ``branch_ids`` in the mode metadata.
   * - ``mode.pml_frequency_change``
     - complex Hz or None
     - Pole change under the PML strength check.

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
