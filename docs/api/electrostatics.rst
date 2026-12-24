fem.electrostatics API reference
================================

.. contents:: On this page
   :local:
   :depth: 2

Version 3.0.0. For guided walkthroughs and complete examples, see the `electrostatics solver guide <../solvers/electrostatics.rst>`_. Shared materials, shapes, constants, and errors are documented in the `common API <common.rst>`_, and adaptive refinement options in the `adaptivity API <adaptivity.rst>`_.

Overview and conventions
------------------------

Static electric potential, fields, charges, and energies in 1D, 2D, and 3D. Permittivity accepts a positive scalar, positive diagonal, or real symmetric positive-definite tensor.

- **Units and keywords:** Lengths are in metres, frequencies in hertz, and constitutive values are relative. Solver configuration uses keyword arguments.
- **Lifecycle:** Call ``mesh()`` to discretize (or let ``solve()`` build the mesh automatically), ``solve()`` to compute results, and ``show()``, ``plot()``, or ``save(path)`` explicitly. Geometry edits invalidate ``mesh_data`` and ``result``; remeshing invalidates ``result``.
- **Adaptive defaults:** ``max_refinements=2``, ``adaptive_tolerance=0.05``.
- **Plotting and display:** ``plot()`` returns a PyVista plotter in 3D or a Matplotlib Figure in 1D/2D without opening a window. With the ``viewer`` extra, ``show(block=True)`` opens the interactive viewer and waits until closed (``block=False`` returns immediately).
- **Persistence:** ``save(path)`` writes an atomic ``fem-results`` HDF5 archive (schema ``2.0``). Reopen any saved archive with ``fem.load(path)`` without re-solving.

Supported exports
-----------------

.. list-table:: Exports from fem.electrostatics
   :header-rows: 1
   :widths: 28 72

   * - Symbol
     - Role
   * - ``ElectrostaticResult``
     - Static solution exposing potential, E/D fields, energy, and conductor charges.
   * - ``ElectrostaticSolver``
     - 1D, 2D, and 3D continuous-Lagrange electrostatic solver.
   * - ``ElectrostaticsError``
     - Package-specific base error for ``fem.electrostatics`` (subclass of ``FEMError``).
   * - ``NotDiscretizedError``
     - Raised when mesh-dependent properties are accessed before ``mesh()``.

Solver construction and operations
----------------------------------

``ElectrostaticSolver``
~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ElectrostaticSolver(*, dim=2, x_range=1.0, y_range=None, z_range=None, background_material=materials.vacuum, outer_potential=0.0)

Solve ``-div(epsilon_0 epsilon_r grad(phi)) = rho`` with continuous Lagrange finite elements.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``dim``
     - ``int``
     - No
     - ``2``
     - Spatial dimension (1, 2, or 3).
   * - ``x_range``
     - ``float | Sequence[float]``
     - No
     - ``1.0``
     - Physical x extent or increasing bounds, in metres.
   * - ``y_range``
     - ``float | Sequence[float] | None``
     - No
     - ``None``
     - Physical y extent or increasing bounds, in metres.
   * - ``z_range``
     - ``float | Sequence[float] | None``
     - No
     - ``None``
     - Physical z extent or increasing bounds, in metres.
   * - ``background_material``
     - ``materials.Material``
     - No
     - ``materials.vacuum``
     - Bulk Material assigned to unfilled space.
   * - ``outer_potential``
     - ``float | None``
     - No
     - ``0.0``
     - Exterior potential in volts; None leaves exterior faces natural (zero normal displacement).

Returns: a configured ``ElectrostaticSolver``.

``ElectrostaticSolver.add_geometry``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ElectrostaticSolver.add_geometry(*, shape, material, name=None, clip=False)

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
     - Bulk dielectric Material or materials.PEC with a prescribed potential.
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

``ElectrostaticSolver.add_layer``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ElectrostaticSolver.add_layer(*, x_range, material, name=None, clip=False)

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
   * - ``material``
     - ``MaterialAssignment``
     - Yes
     - ``—``
     - Bulk dielectric Material or materials.PEC with a prescribed potential.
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

``ElectrostaticSolver.add_rectangle``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ElectrostaticSolver.add_rectangle(*, x_range, y_range, material, name=None, clip=False)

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
   * - ``material``
     - ``MaterialAssignment``
     - Yes
     - ``—``
     - Bulk dielectric Material or materials.PEC with a prescribed potential.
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

``ElectrostaticSolver.add_circle``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ElectrostaticSolver.add_circle(*, center, radius, material, name=None, clip=False)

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
     - Bulk dielectric Material or materials.PEC with a prescribed potential.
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

``ElectrostaticSolver.add_polygon``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ElectrostaticSolver.add_polygon(*, points, material, name=None, clip=False)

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
     - Bulk dielectric Material or materials.PEC with a prescribed potential.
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

``ElectrostaticSolver.add_box``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ElectrostaticSolver.add_box(*, x_range, y_range, z_range, material, name=None, clip=False)

Assign a material to an axis-aligned solid box.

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
     - Bulk dielectric Material or materials.PEC with a prescribed potential.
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

``ElectrostaticSolver.add_sphere``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ElectrostaticSolver.add_sphere(*, center, radius, material, name=None, clip=False)

Assign a material to a solid sphere.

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
     - Bulk dielectric Material or materials.PEC with a prescribed potential.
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

``ElectrostaticSolver.set_material``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ElectrostaticSolver.set_material(*, geometry, material)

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
     - Bulk dielectric Material or materials.PEC with a prescribed potential.

Returns: the configured geometry handle.

``ElectrostaticSolver.set_shape``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ElectrostaticSolver.set_shape(*, geometry, shape)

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

``ElectrostaticSolver.set_potential``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ElectrostaticSolver.set_potential(*, geometry, potential, name=None)

Bind volts to a conductor handle, fixed shape or named domain boundary.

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
     - A PEC handle, a shape, or a named outer face.
   * - ``potential``
     - ``float``
     - Yes
     - ``—``
     - Prescribed electric potential in volts.
   * - ``name``
     - ``str | None``
     - No
     - ``None``
     - Optional label for charge queries. A PEC handle uses its existing name.

Returns: the prescribed-potential assignment.

``ElectrostaticSolver.add_charge_density``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ElectrostaticSolver.add_charge_density(*, geometry, density, name=None)

Bind charge to a moving dielectric handle or a fixed spatial shape in C/m³.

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
     - A dielectric handle or a shape.
   * - ``density``
     - ``float``
     - Yes
     - ``—``
     - Volume charge density in coulombs per cubic metre.
   * - ``name``
     - ``str | None``
     - No
     - ``None``
     - Optional label for identification, charges, and diagnostics.

Returns: the volume charge assignment.

``ElectrostaticSolver.remove``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ElectrostaticSolver.remove(*, geometry)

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

``ElectrostaticSolver.mesh``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ElectrostaticSolver.mesh(*, max_element_size=None, element_order=2, geometry_order=2, quadrature_order=5, material_aware=True, interface_refinement=0.7, boundary_refinement=0.5, interface_refinement_width=None, boundary_refinement_width=None, geometry_tolerance=None)

Discretize after geometry; high-Dk regions and boundaries refine locally.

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
   * - ``material_aware``
     - ``bool``
     - No
     - ``True``
     - Scale initial mesh sizing by local material contrast/wavelength.
   * - ``interface_refinement``
     - ``float | None``
     - No
     - ``0.7``
     - Material-interface mesh-size multiplier in (0, 1]; None disables interface refinement.
   * - ``boundary_refinement``
     - ``float | None``
     - No
     - ``0.5``
     - Boundary mesh-size multiplier in (0, 1]; None disables boundary refinement.
   * - ``interface_refinement_width``
     - ``float | None``
     - No
     - ``None``
     - Transition width in metres for interface refinement; None uses the mesher default.
   * - ``boundary_refinement_width``
     - ``float | None``
     - No
     - ``None``
     - Transition width in metres for boundary refinement; None uses the mesher default.
   * - ``geometry_tolerance``
     - ``float | None``
     - No
     - ``None``
     - Target chord sagitta on curved CAD boundaries in metres; None uses curvature sizing.

Returns: the initial mesh stored in ``mesh_data``.

``ElectrostaticSolver.configure_adaptivity``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ElectrostaticSolver.configure_adaptivity(*, minimum_quality=None, max_growth=None, stagnation_window=3, minimum_reduction=0.01, anisotropic=False)

Set candidate simplex quality, per-pass growth and residual progress limits.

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

Returns: None.

``ElectrostaticSolver.configure_goal_convergence``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ElectrostaticSolver.configure_goal_convergence(observable=None, *, relative_tolerance=0.01, absolute_tolerance=0.0, minimum_passes=2, consecutive_checks=1)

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

``ElectrostaticSolver.solve``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ElectrostaticSolver.solve(*, linear_solver_tolerance=1e-10, max_refinements=2, adaptive_tolerance=0.05, marking_fraction=0.5, max_elements=200000, backend='auto')

Solve with bounded, solution-driven local refinement by default.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``linear_solver_tolerance``
     - ``float``
     - No
     - ``1e-10``
     - Algebraic linear-system residual tolerance.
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
   * - ``marking_fraction``
     - ``float``
     - No
     - ``0.5``
     - Fraction of squared error indicators marked for refinement.
   * - ``max_elements``
     - ``int``
     - No
     - ``200000``
     - Maximum element budget for adaptive refinement.
   * - ``backend``
     - ``str``
     - No
     - ``'auto'``
     - 'cpu' tries SPARTA on ARM64 or PARDISO on x86-64. 'gpu' tries Apple Metal or NVIDIA CUDA. 'auto' uses problem size and capabilities. 'scipy', 'pardiso', 'cuda-hybrid', 'cuda-resident', 'sparta-cpu' and 'sparta-metal' require the specified runtime. 'hybrid' requires CUDA.

Returns: the typed result stored in ``result``.

``ElectrostaticSolver.show``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ElectrostaticSolver.show(*, block=True)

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

``ElectrostaticResult.plot``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ElectrostaticResult.plot(*, component=None, quantity='real')

Return a Matplotlib figure in 1D or 2D, or a PyVista plotter in 3D.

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

Returns: a PyVista plotter in 3D or a Matplotlib Figure in 1D/2D.

``ElectrostaticResult.show``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ElectrostaticResult.show(*, block=True)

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

``ElectrostaticResult.save``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ElectrostaticResult.save(path)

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

``ElectrostaticResult.conductor_charge``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ElectrostaticResult.conductor_charge(name)

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``name``
     - ``str``
     - Yes
     - ``—``
     - Optional label for identification, charges, and diagnostics.

Returns: induced conductor charge (C/m² in 1D, C/m in 2D, C in 3D).

Result attributes and diagnostics
---------------------------------

.. list-table:: Key result properties
   :header-rows: 1
   :widths: 28 22 50

   * - Attribute
     - Type / units
     - Meaning
   * - ``potential``
     - 1D float array (V)
     - Nodal electric potential; ``potential_coefficients`` holds the full FE vector.
   * - ``electric_field`` / ``displacement_field``
     - float array (V/m, C/m²)
     - Recovered nodal E and D field arrays.
   * - ``element_electric_field`` / ``element_displacement_field``
     - float array (V/m, C/m²)
     - Cell-centre E and D field arrays.
   * - ``conductor_charges``
     - Mapping[str, float]
     - Mapping from named electrodes to induced charge (C/m² in 1D, C/m in 2D, C in 3D).
   * - ``energy``
     - float
     - Stored electrostatic energy (J/m² in 1D, J/m in 2D, J in 3D).
   * - ``mesh_data`` / ``solve_info``
     - MeshSnapshot / Mapping
     - Read-only mesh view, algebraic residual (``residual_norm``), and adaptive history.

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
