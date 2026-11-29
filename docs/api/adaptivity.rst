fem.adaptivity API reference
============================

.. contents:: On this page
   :local:
   :depth: 2

Version 2.2.0. Configure the shared adaptive refinement policy through each
solver's ``solve()``, ``sweep()`` (where supported), and ``configure_*`` methods.

For presets, marking strategies, and automatic PML tuning, see the
`adaptivity guide <../adaptivity.rst>`_.

Solve-time adaptive controls
----------------------------

Pass these keyword arguments to ``solver.solve(...)`` (or ``solver.sweep(...)``
where supported):

.. list-table:: Adaptive arguments on ``solve()`` and ``sweep()``
   :header-rows: 1
   :widths: 22 18 22 38

   * - Argument
     - Type
     - Default
     - Meaning
   * - ``max_refinements``
     - ``int``
     - ``2`` (modal / static), ``8`` (scattering / antenna)
     - Maximum mesh updates after the initial solve. Pass ``0`` for a single fixed-mesh solve.
   * - ``adaptive_tolerance``
     - ``float | None``
     - ``0.05`` (modal / static), ``0.02`` (scattering), ``None`` (antenna → ``0.02``)
     - Relative discretization-residual stopping threshold.
   * - ``max_elements``
     - ``int | None``
     - ``200000`` (static), ``None`` (RF solvers)
     - Upper limit on candidate mesh elements during adaptation.
   * - ``max_dofs``
     - ``int | None``
     - ``None``
     - Upper limit on candidate field-space DOFs before boundary elimination (RF solvers).
   * - ``marking_fraction``
     - ``float``
     - ``0.5``
     - Bulk error-marking fraction on ``ElectrostaticSolver.solve()`` (RF solvers configure this via ``configure_adaptivity``).
   * - ``pml_tolerance``
     - ``float | None``
     - ``None`` (uses ``adaptive_tolerance``)
     - Relative observable change threshold when doubling PML shell layers (scattering / antenna).
   * - ``pml_observable``
     - ``Callable | None``
     - ``None``
     - Custom function ``result -> scalar | array`` monitored during PML shell doubling (scattering / antenna).
   * - ``max_pml_refinements``
     - ``int``
     - ``3``
     - Maximum PML layer doublings counted within ``max_refinements`` (scattering / antenna).
   * - ``adaptation_frequencies``
     - ``Sequence[float] | None``
     - ``None``
     - Optional samples from the sweep at which to adapt before the highest
       frequency. The default considers the interior sample nearest the band
       centre. Use an empty sequence to adapt only at the highest frequency.

Solver configuration methods
----------------------------

Call these methods on a solver before ``solve()`` or ``sweep()`` to customize
marking, remeshing, and stopping criteria.

``configure_adaptivity``
~~~~~~~~~~~~~~~~~~~~~~~~

Supported on every solver. Controls simplex quality gates, stagnation checks,
directional MMG remeshing, and cell marking:

.. list-table:: ``configure_adaptivity`` arguments
   :header-rows: 1
   :widths: 22 18 16 44

   * - Argument
     - Type
     - Default
     - Meaning
   * - ``minimum_quality``
     - ``float | None``
     - ``None``
     - Optional lower bound on candidate simplex mean-ratio quality.
   * - ``max_growth``
     - ``float | None``
     - ``None``
     - Optional maximum candidate-to-previous element-count ratio.
   * - ``stagnation_window``
     - ``int | None``
     - ``3``
     - Consecutive insufficient residual reductions before stopping; ``None`` disables.
   * - ``minimum_reduction``
     - ``float``
     - ``0.01``
     - Minimum fractional residual reduction per pass for the stagnation check.
   * - ``anisotropic``
     - ``bool``
     - ``False``
     - Enable directional MMG metric remeshing from residual-density gradients (nonperiodic 2D/3D).
   * - ``marking_strategy``
     - ``str | None``
     - ``None``
     - RF solvers: ``'growth'``, ``'fraction_of_worst_error'``, ``'fraction_of_elements'``, or ``'bulk'``. Defaults to ``'growth'`` (or ``'bulk'`` when only ``marking_fraction`` is set).
   * - ``marking_fraction``
     - ``float | None``
     - ``None``
     - RF solvers: fraction in ``(0, 1]`` for error- or element-fraction marking (defaults to ``0.5``).
   * - ``refinement_factor``
     - ``float | None``
     - ``2.0`` (modal), ``None`` (driven)
     - RF solvers: local edge reduction factor (``> 1``).
   * - ``target_growth``
     - ``float``
     - ``1.7``
     - RF solvers: desired per-pass element growth ratio for ``'growth'`` marking.
   * - ``refinement_backend``
     - ``str | None``
     - ``None``
     - Scattering / antenna: ``'auto'`` (MMG with Gmsh fallback) or ``'gmsh'`` (isotropic CAD remeshing).
   * - ``marking_weights``
     - ``Mapping[str, float] | None``
     - ``None``
     - Scattering / antenna: positive multipliers on squared residual terms during marking.
   * - ``refinement_region``
     - ``Shape | None``
     - ``None``
     - Scattering / antenna: optional physical shape restricting cell selection during refinement.

``configure_goal_convergence``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Supported on every solver. Stops physical mesh refinement once every component
of a user-supplied observable stabilizes across successive physical meshes:

.. list-table:: ``configure_goal_convergence`` arguments
   :header-rows: 1
   :widths: 22 18 16 44

   * - Argument
     - Type
     - Default
     - Meaning
   * - ``observable``
     - ``Callable | None``
     - ``None``
     - Function ``result -> scalar | array`` evaluated after each physical solve; ``None`` disables goal stopping.
   * - ``relative_tolerance``
     - ``float | array-like``
     - ``0.01``
     - Allowed relative change per observable component between successive meshes.
       Arrays must broadcast to the observable's shape.
   * - ``absolute_tolerance``
     - ``float | array-like``
     - ``0.0``
     - Allowed additive change per observable component (in observable units).
   * - ``minimum_passes``
     - ``int``
     - ``2``
     - Minimum physical solves (including the initial mesh) before stopping.
   * - ``consecutive_checks``
     - ``int``
     - ``1``
     - Required consecutive passing mesh comparisons.

``configure_mode_refinement``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Supported on ``ModeSolver1D``, ``ModeSolver2D``, ``PeriodicModeSolver2D``, and
``PeriodicModeSolver3D``:

.. list-table:: ``configure_mode_refinement`` arguments
   :header-rows: 1
   :widths: 22 18 16 44

   * - Argument
     - Type
     - Default
     - Meaning
   * - ``weights``
     - ``Sequence[float] | None``
     - ``None``
     - Nonnegative relative error weight per returned mode (``0`` excludes a mode from adaptation; ``None`` weights equally).

``configure_s_parameter_convergence``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Supported on ``AntennaSolver3D``:

.. list-table:: ``configure_s_parameter_convergence`` arguments
   :header-rows: 1
   :widths: 22 18 16 44

   * - Argument
     - Type
     - Default
     - Meaning
   * - ``tolerance``
     - ``float | None``
     - ``None``
     - Maximum absolute complex S-matrix entry change between successive physical meshes; ``None`` restores residual convergence.
   * - ``minimum_passes``
     - ``int``
     - ``3``
     - Minimum physical solves (including the initial mesh) before stopping.
   * - ``consecutive_checks``
     - ``int``
     - ``1``
     - Required consecutive passing physical mesh comparisons.

Diagnostics in ``solve_info``
-----------------------------

Every solver records adaptive convergence diagnostics in ``result.solve_info``
(independently of algebraic solver residuals):

.. list-table:: Common ``solve_info`` adaptive fields
   :header-rows: 1
   :widths: 28 72

   * - Key
     - Meaning
   * - ``adaptive_converged``
     - Whether the physical (and, where enabled, PML) convergence criteria were satisfied.
   * - ``adaptive_history``
     - Per-pass records of element counts, residuals, and refinement decisions.
       Read ``solve_info["adaptive_history"][-1]["status"]`` for the stopping
       reason, such as ``tolerance``, ``refinement_limit``, or ``stagnation``.
   * - ``adaptive_residual``
     - Relative discretization residual on the final accepted mesh.
   * - ``pml_converged``
     - Automatic modal PML strength check status, when enabled. For driven
       layer-doubling checks, read ``pml_converged`` in the adaptive history.
