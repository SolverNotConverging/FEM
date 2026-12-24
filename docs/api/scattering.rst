fem.scattering API reference
============================

.. contents:: On this page
   :local:
   :depth: 2

Version 3.0.0. For guided walkthroughs and complete examples, see the `scattering solver guide <../solvers/scattering.rst>`_. Shared materials, shapes, constants, and errors are documented in the `common API <common.rst>`_, and adaptive refinement options in the `adaptivity API <adaptivity.rst>`_.

Overview and conventions
------------------------

Plane-wave scattering and bistatic RCS in vacuum for 2D TE/TM and 3D targets surrounded by a Cartesian PML. Supports passive isotropic bulk materials, PEC, constant surface impedance, and good-conductor SIBC.

- **Units and keywords:** Lengths are in metres, frequencies in hertz, and constitutive values are relative. Solver configuration uses keyword arguments.
- **Lifecycle:** Call ``mesh()`` to discretize (or let ``solve()`` build the mesh automatically), ``solve()`` to compute results, and ``show()``, ``plot()``, or ``save(path)`` explicitly. Geometry edits invalidate ``mesh_data`` and ``result``; remeshing invalidates ``result``.
- **Adaptive defaults:** ``max_refinements=8``, ``adaptive_tolerance=0.02`` (plus automatic PML layer-doubling checks).
- **Plotting and display:** ``plot()`` returns a PyVista plotter for 3D or full vector views, or a Matplotlib Figure for 2D planar fields and RCS without opening a window. With the ``viewer`` extra, ``show(block=True)`` opens the interactive viewer and waits until closed (``block=False`` returns immediately).
- **Persistence:** ``save(path)`` writes an atomic ``fem-results`` HDF5 archive (schema ``2.0``). Reopen any saved archive with ``fem.load(path)`` without re-solving.

Supported exports
-----------------

.. list-table:: Exports from fem.scattering
   :header-rows: 1
   :widths: 28 72

   * - Symbol
     - Role
   * - ``ScatteringResult``
     - 2D or 3D plane-wave scattering result with fields, RCS, surface currents, and VTK export.
   * - ``ScatteringSolver2D``
     - 2D plane-wave scattering solver (TE/Hz or TM/Ez) with Cartesian PML and NF2FF.
   * - ``ScatteringSolver3D``
     - 3D full-vector tetrahedral plane-wave scattering solver with PML, NF2FF, and VTK export.

Solver construction and operations
----------------------------------

``ScatteringSolver2D``
~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ScatteringSolver2D(*, frequency, x_range, y_range, polarization='TM', direction=(1, 0), pml_thickness=None, pml_layers=5)

Plane-wave scattering in the xy plane by infinite z-invariant targets.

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
   * - ``polarization``
     - ``str``
     - No
     - ``'TM'``
     - TE (Hz) or TM (Ez) relative to the invariant z axis.
   * - ``direction``
     - ``str | Sequence[float]``
     - No
     - ``(1, 0)``
     - Cartesian propagation direction, normalized internally.
   * - ``pml_thickness``
     - ``float | None``
     - No
     - ``None``
     - Exterior PML thickness per side in metres; None uses one third free-space wavelength.
   * - ``pml_layers``
     - ``int``
     - No
     - ``5``
     - Number of mesh layers normal to each face of the physical box.

Returns: a configured ``ScatteringSolver2D``.

``ScatteringSolver2D.add_geometry``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ScatteringSolver2D.add_geometry(*, shape, material)

Add a bounded inclusion. Later objects take precedence in overlaps.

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
     - Passive isotropic bulk Material, PEC, SurfaceImpedance, or GoodConductor.

Returns: None.

``ScatteringSolver2D.add_mesh_refinement``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ScatteringSolver2D.add_mesh_refinement(*, shape, max_element_size)

Set a local size in a rectangle, box, circle or sphere in physical coordinates.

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
   * - ``max_element_size``
     - ``float | None``
     - Yes
     - ``—``
     - Maximum initial element edge length in metres.

Returns: None.

``ScatteringSolver2D.add_pml``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ScatteringSolver2D.add_pml(*, thickness='auto', order=3, sigma_max=5.0, direction='all')

Add a polynomial PML on selected exterior sides. Auto thickness is one third wavelength.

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
     - PML thickness in metres inside each selected outer face, or 'auto' (one third free-space wavelength).
   * - ``order``
     - ``int``
     - No
     - ``3``
     - Polynomial order of the PML stretch profile.
   * - ``sigma_max``
     - ``float``
     - No
     - ``5.0``
     - PML stretch magnitude; outgoing stretch uses negative imaginary sign.
   * - ``direction``
     - ``str``
     - No
     - ``'all'``
     - One exterior face, an axis pair, or 'all' exterior faces.

Returns: the ``PMLSpec`` profile.

``ScatteringSolver2D.add_nf2ff``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ScatteringSolver2D.add_nf2ff(distance='auto', *, x_range=None, y_range=None, z_range=None)

Place a closed vacuum NF2FF surface by its inset from the PML or by axis ranges.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``distance``
     - ``float | Literal['auto']``
     - No
     - ``'auto'``
     - Inset in metres from each PML interface, or 'auto' for wavelength-based vacuum clearance.
   * - ``x_range``
     - ``float | tuple[float, float]``
     - No
     - ``None``
     - Physical x extent or increasing bounds, in metres.
   * - ``y_range``
     - ``float | tuple[float, float]``
     - No
     - ``None``
     - Physical y extent or increasing bounds, in metres.
   * - ``z_range``
     - ``float | tuple[float, float]``
     - No
     - ``None``
     - Physical z extent or increasing bounds, in metres.

Returns: None.

``ScatteringSolver2D.mesh``
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ScatteringSolver2D.mesh(preset=None, *, max_element_size=None, wavelength_elements=None, element_order=2, geometry_order=2, quadrature_order=5, geometry_tolerance=None, resolve_skin_depth=False)

Build a conforming triangular or tetrahedral mesh with a target size in metres.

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
   * - ``geometry_tolerance``
     - ``float | None``
     - No
     - ``None``
     - Target chord sagitta on curved CAD boundaries in metres; None uses curvature sizing.
   * - ``resolve_skin_depth``
     - ``bool``
     - No
     - ``False``
     - Size the exterior of bulk lossy RF domains to at most half an attenuation length.

Returns: the physical mesh.

``ScatteringSolver2D.configure_adaptivity``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ScatteringSolver2D.configure_adaptivity(*, minimum_quality=None, max_growth=None, stagnation_window=3, minimum_reduction=0.01, anisotropic=False, marking_strategy=None, marking_fraction=None, refinement_factor=None, target_growth=1.7, refinement_backend=None, marking_weights=None, refinement_region=None)

Configure residual-based cell selection and the driven remeshing backend.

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
     - ``None``
     - Divide marked element diameters by this factor (> 1) to set local target lengths.
   * - ``target_growth``
     - ``float``
     - No
     - ``1.7``
     - Target element-count ratio used by growth-based marking.
   * - ``refinement_backend``
     - ``str | None``
     - No
     - ``None``
     - 'auto' uses MMG with Gmsh fallback; 'gmsh' selects isotropic CAD remeshing.
   * - ``marking_weights``
     - ``Mapping[str, float] | None``
     - No
     - ``None``
     - Positive multipliers on local squared residual terms (all terms default to 1).
   * - ``refinement_region``
     - ``Shape | None``
     - No
     - ``None``
     - Optional physical shape restricting cell-center selection for driven refinement.

Returns: None.

``ScatteringSolver2D.configure_goal_convergence``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ScatteringSolver2D.configure_goal_convergence(observable=None, *, relative_tolerance=0.01, absolute_tolerance=0.0, minimum_passes=2, consecutive_checks=1)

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

``ScatteringSolver2D.solve``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ScatteringSolver2D.solve(*, backend='auto', max_refinements=8, adaptive_tolerance=0.02, max_elements=None, max_dofs=None, pml_tolerance=None, pml_observable=None, max_pml_refinements=3)

Refine the physical mesh by residual and the PML by observable change.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``backend``
     - ``str``
     - No
     - ``'auto'``
     - 'cpu' tries SPARTA on ARM64 or PARDISO on x86-64. 'gpu' tries Apple Metal or NVIDIA CUDA. 'auto' uses problem size and capabilities. 'scipy', 'pardiso', 'cuda-hybrid', 'cuda-resident', 'sparta-cpu' and 'sparta-metal' require the specified runtime. 'hybrid' requires CUDA.
   * - ``max_refinements``
     - ``int``
     - No
     - ``8``
     - Maximum mesh refinements after the initial solve; zero performs one fixed-mesh solve.
   * - ``adaptive_tolerance``
     - ``float | None``
     - No
     - ``0.02``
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
   * - ``pml_tolerance``
     - ``float | None``
     - No
     - ``None``
     - Relative observable tolerance when doubling PML layers; defaults to adaptive_tolerance.
   * - ``pml_observable``
     - ``Callable | None``
     - No
     - ``None``
     - Optional callable returning a finite scalar or array for the PML convergence check.
   * - ``max_pml_refinements``
     - ``int``
     - No
     - ``3``
     - Maximum PML shell doublings within the overall refinement budget.

Returns: a ``ScatteringResult``.

``ScatteringSolver2D.show``
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ScatteringSolver2D.show(*, block=True)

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

``ScatteringSolver3D``
~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ScatteringSolver3D(*, frequency, x_range, y_range, z_range, direction=(1, 0, 0), electric_vector=(0, 1, 0), pml_thickness=None, pml_layers=5)

Full-vector Maxwell scattering by bounded three-dimensional targets.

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
   * - ``direction``
     - ``str | Sequence[float]``
     - No
     - ``(1, 0, 0)``
     - Cartesian propagation direction, normalized internally.
   * - ``electric_vector``
     - ``tuple[float, float, float]``
     - No
     - ``(0, 1, 0)``
     - Real incident electric polarization perpendicular to propagation.
   * - ``pml_thickness``
     - ``float | None``
     - No
     - ``None``
     - Exterior PML thickness per side in metres; None uses one third free-space wavelength.
   * - ``pml_layers``
     - ``int``
     - No
     - ``5``
     - Number of mesh layers normal to each face of the physical box.

Returns: a configured ``ScatteringSolver3D``.

``ScatteringSolver3D.add_geometry``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ScatteringSolver3D.add_geometry(*, shape, material)

Add a bounded inclusion. Later objects take precedence in overlaps.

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
     - Passive isotropic bulk Material, PEC, SurfaceImpedance, or GoodConductor.

Returns: None.

``ScatteringSolver3D.add_mesh_refinement``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ScatteringSolver3D.add_mesh_refinement(*, shape, max_element_size)

Set a local size in a rectangle, box, circle or sphere in physical coordinates.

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
   * - ``max_element_size``
     - ``float | None``
     - Yes
     - ``—``
     - Maximum initial element edge length in metres.

Returns: None.

``ScatteringSolver3D.add_pml``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ScatteringSolver3D.add_pml(*, thickness='auto', order=3, sigma_max=5.0, direction='all')

Add a polynomial PML on selected exterior sides. Auto thickness is one third wavelength.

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
     - PML thickness in metres inside each selected outer face, or 'auto' (one third free-space wavelength).
   * - ``order``
     - ``int``
     - No
     - ``3``
     - Polynomial order of the PML stretch profile.
   * - ``sigma_max``
     - ``float``
     - No
     - ``5.0``
     - PML stretch magnitude; outgoing stretch uses negative imaginary sign.
   * - ``direction``
     - ``str``
     - No
     - ``'all'``
     - One exterior face, an axis pair, or 'all' exterior faces.

Returns: the ``PMLSpec`` profile.

``ScatteringSolver3D.add_nf2ff``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ScatteringSolver3D.add_nf2ff(distance='auto', *, x_range=None, y_range=None, z_range=None)

Place a closed vacuum NF2FF surface by its inset from the PML or by axis ranges.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``distance``
     - ``float | Literal['auto']``
     - No
     - ``'auto'``
     - Inset in metres from each PML interface, or 'auto' for wavelength-based vacuum clearance.
   * - ``x_range``
     - ``float | tuple[float, float]``
     - No
     - ``None``
     - Physical x extent or increasing bounds, in metres.
   * - ``y_range``
     - ``float | tuple[float, float]``
     - No
     - ``None``
     - Physical y extent or increasing bounds, in metres.
   * - ``z_range``
     - ``float | tuple[float, float]``
     - No
     - ``None``
     - Physical z extent or increasing bounds, in metres.

Returns: None.

``ScatteringSolver3D.mesh``
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ScatteringSolver3D.mesh(preset=None, *, max_element_size=None, wavelength_elements=None, element_order=2, geometry_order=2, quadrature_order=5, geometry_tolerance=None, resolve_skin_depth=False)

Build a conforming triangular or tetrahedral mesh with a target size in metres.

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
   * - ``geometry_tolerance``
     - ``float | None``
     - No
     - ``None``
     - Target chord sagitta on curved CAD boundaries in metres; None uses curvature sizing.
   * - ``resolve_skin_depth``
     - ``bool``
     - No
     - ``False``
     - Size the exterior of bulk lossy RF domains to at most half an attenuation length.

Returns: the physical mesh.

``ScatteringSolver3D.configure_adaptivity``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ScatteringSolver3D.configure_adaptivity(*, minimum_quality=None, max_growth=None, stagnation_window=3, minimum_reduction=0.01, anisotropic=False, marking_strategy=None, marking_fraction=None, refinement_factor=None, target_growth=1.7, refinement_backend=None, marking_weights=None, refinement_region=None)

Configure residual-based cell selection and the driven remeshing backend.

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
     - ``None``
     - Divide marked element diameters by this factor (> 1) to set local target lengths.
   * - ``target_growth``
     - ``float``
     - No
     - ``1.7``
     - Target element-count ratio used by growth-based marking.
   * - ``refinement_backend``
     - ``str | None``
     - No
     - ``None``
     - 'auto' uses MMG with Gmsh fallback; 'gmsh' selects isotropic CAD remeshing.
   * - ``marking_weights``
     - ``Mapping[str, float] | None``
     - No
     - ``None``
     - Positive multipliers on local squared residual terms (all terms default to 1).
   * - ``refinement_region``
     - ``Shape | None``
     - No
     - ``None``
     - Optional physical shape restricting cell-center selection for driven refinement.

Returns: None.

``ScatteringSolver3D.configure_goal_convergence``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ScatteringSolver3D.configure_goal_convergence(observable=None, *, relative_tolerance=0.01, absolute_tolerance=0.0, minimum_passes=2, consecutive_checks=1)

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

``ScatteringSolver3D.solve``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ScatteringSolver3D.solve(*, backend='auto', max_refinements=8, adaptive_tolerance=0.02, max_elements=None, max_dofs=None, pml_tolerance=None, pml_observable=None, max_pml_refinements=3)

Refine the physical mesh by residual and the PML by observable change.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``backend``
     - ``str``
     - No
     - ``'auto'``
     - 'cpu' tries SPARTA on ARM64 or PARDISO on x86-64. 'gpu' tries Apple Metal or NVIDIA CUDA. 'auto' uses problem size and capabilities. 'scipy', 'pardiso', 'cuda-hybrid', 'cuda-resident', 'sparta-cpu' and 'sparta-metal' require the specified runtime. 'hybrid' requires CUDA.
   * - ``max_refinements``
     - ``int``
     - No
     - ``8``
     - Maximum mesh refinements after the initial solve; zero performs one fixed-mesh solve.
   * - ``adaptive_tolerance``
     - ``float | None``
     - No
     - ``0.02``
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
   * - ``pml_tolerance``
     - ``float | None``
     - No
     - ``None``
     - Relative observable tolerance when doubling PML layers; defaults to adaptive_tolerance.
   * - ``pml_observable``
     - ``Callable | None``
     - No
     - ``None``
     - Optional callable returning a finite scalar or array for the PML convergence check.
   * - ``max_pml_refinements``
     - ``int``
     - No
     - ``3``
     - Maximum PML shell doublings within the overall refinement budget.

Returns: a ``ScatteringResult``.

``ScatteringSolver3D.show``
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ScatteringSolver3D.show(*, block=True)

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

``ScatteringResult.radar_cross_section``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ScatteringResult.radar_cross_section(directions)

Bistatic width (m) or area (m²) for each Cartesian observation direction.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``directions``
     - ``array-like``
     - Yes
     - ``—``
     - Cartesian observation directions, one per row.

Returns: an array of scattering widths (m, 2D) or areas (m², 3D).

``ScatteringResult.plot``
~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ScatteringResult.plot(*, component=None, quantity='real')

Plot a field such as 'Total Et' (TE) or 'Incident Ez' (TM), or 'RCS'.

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
     - Incident, total, or scattered field ('Et'/'Hz' in 2D TE, 'Ez'/'Ht' in 2D TM, 'E'/'H' in 3D, 'Total E vector'/'Total H vector'), 'RCS', or 'Surface current' (3D).
   * - ``quantity``
     - ``str | None``
     - No
     - ``'real'``
     - Real part, imaginary part, or magnitude.

Returns: a PyVista plotter for 3D or full vector views, or a Matplotlib Figure for 2D planar fields and RCS.

``ScatteringResult.show``
~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ScatteringResult.show(*, block=True)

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

``ScatteringResult.export_vtk``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ScatteringResult.export_vtk(path)

Write a .vtm collection with its field and angular RCS blocks for ParaView.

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
     - HDF5 path for save(), or .vtm path for export_vtk().

Returns: the written ``.vtm`` ``Path``.

``ScatteringResult.vtk_datasets``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ScatteringResult.vtk_datasets()

Return volume field vectors, a radial RCS surface and any conductor currents.

Returns: a VTK multiblock dataset.

``ScatteringResult.save``
~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ScatteringResult.save(path)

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
     - HDF5 path for save(), or .vtm path for export_vtk().

Returns: the written HDF5 ``Path``.

Result attributes and diagnostics
---------------------------------

.. list-table:: Key result properties
   :header-rows: 1
   :widths: 28 22 50

   * - Attribute
     - Type / units
     - Meaning
   * - ``incident`` / ``scattered`` / ``total``
     - complex array
     - 2D nodal Hz/Ez or 3D cell-centre E vectors with shape ``(tetrahedra, 3)`` (V/m).
   * - ``incident_transverse`` / ``scattered_transverse`` / ``total_transverse``
     - complex array (2D)
     - Triangle-centre transverse (x, y) field vectors (Et for TE, Ht for TM).
   * - ``incident_h`` / ``scattered_h`` / ``total_h``
     - complex array (3D)
     - Cell-centre magnetic field vectors with shape ``(tetrahedra, 3)`` (A/m).
   * - ``surface_current`` / ``surface_current_vertices``
     - complex array (3D)
     - Mean or per-corner conductor surface current vectors on PEC/SIBC facets (A/m).
   * - ``frequency`` / ``polarization`` / ``direction``
     - float / str / array
     - Operating frequency (Hz), polarization, and unit propagation direction.
   * - ``mesh_data`` / ``solve_info``
     - MeshSnapshot / Mapping
     - Read-only mesh view (including ``nf2ff_bounds``) and physical/PML refinement history.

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
