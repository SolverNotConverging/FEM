fem.antenna API reference
=========================

.. contents:: On this page
   :local:
   :depth: 2

Version 3.0.0. For guided walkthroughs and complete examples, see the `antenna solver guide <../solvers/antenna.rst>`_. Shared materials, shapes, constants, and errors are documented in the `common API <common.rst>`_, and adaptive refinement options in the `adaptivity API <adaptivity.rst>`_.

Overview and conventions
------------------------

Driven 3D antennas and multiport RF structures fed by numerical waveguide ports and discrete gap feeds. Supports passive isotropic bulk materials, PEC, constant surface impedance, and good-conductor SIBC.

- **Units and keywords:** Lengths are in metres, frequencies in hertz, and constitutive values are relative. Solver configuration uses keyword arguments.
- **Lifecycle:** Call ``mesh()`` to discretize (or let ``solve()`` build the mesh automatically), ``solve()`` or ``sweep()`` to compute results, and ``show()``, ``plot()``, or ``save(path)`` explicitly. Geometry edits invalidate ``mesh_data`` and ``result``; remeshing invalidates ``result``.
- **Adaptive defaults:** ``max_refinements=8``, ``adaptive_tolerance=None`` (uses a residual tolerance of 0.02 by default). Use ``configure_s_parameter_convergence`` to check complex S-parameter changes.
- **Plotting and display:** ``plot()`` returns a Matplotlib Figure for S-parameters or a PyVista plotter for 3D fields, currents, and patterns without opening a window. With the ``viewer`` extra, ``show(block=True)`` opens the interactive viewer and waits until closed (``block=False`` returns immediately).
- **Persistence:** ``save(path)`` writes an atomic ``fem-results`` HDF5 archive (schema ``2.0``). Reopen any saved archive with ``fem.load(path)`` without re-solving.

Supported exports
-----------------

.. list-table:: Exports from fem.antenna
   :header-rows: 1
   :widths: 28 72

   * - Symbol
     - Role
   * - ``AntennaSolver3D``
     - 3D driven antenna and multiport solver with waveguide and discrete ports.
   * - ``AntennaResult``
     - Single-frequency 3D driven result with S-parameters, fields, currents, and far-field evaluation.
   * - ``AntennaSweep``
     - Frequency-ordered collection of ``AntennaResult`` cases sharing an adapted mesh.
   * - ``RadiationPattern``
     - Far-field electric amplitude (V), intensity (W/sr), directivity, gain, and realized gain.

Solver construction and operations
----------------------------------

``AntennaSolver3D``
~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    AntennaSolver3D(*, frequency, x_range=None, y_range=None, z_range=None, pml_thickness=None, pml_layers=5, domain_frequency=None, pml_distance=None)

Omit all ranges to fit a radiation box around all solids and ports, or supply all three including the PML. Before meshing, inspect ``domain_bounds`` (outer box), ``physical_bounds`` (PML interface) and ``nf2ff_bounds`` (far-field monitor) as ``(xmin, xmax, ymin, ymax, zmin, zmax)`` in metres. The read-only ``pml_distance`` is the vacuum clearance in metres or None for fixed ranges.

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
     - ``float | tuple[float, float] | None``
     - No
     - ``None``
     - Total x extent or increasing bounds in metres, including the PML.
   * - ``y_range``
     - ``float | tuple[float, float] | None``
     - No
     - ``None``
     - Total y extent or increasing bounds in metres, including the PML.
   * - ``z_range``
     - ``float | tuple[float, float] | None``
     - No
     - ``None``
     - Total z extent or increasing bounds in metres, including the PML.
   * - ``pml_thickness``
     - ``float | Literal['auto'] | None``
     - No
     - ``None``
     - Exterior PML thickness per side in metres. None or 'auto' uses one third wavelength at the sizing frequency.
   * - ``pml_layers``
     - ``int``
     - No
     - ``5``
     - Number of mesh layers normal to each face of the physical box.
   * - ``domain_frequency``
     - ``float | None``
     - No
     - ``None``
     - Positive frequency in hertz for automatic box and absorber sizing. Omit to use frequency. Only available with automatic ranges.
   * - ``pml_distance``
     - ``float | None``
     - No
     - ``None``
     - Vacuum gap from every side of the model to the PML in metres. Defaults to a quarter wavelength at the sizing frequency. Only available with automatic ranges.

Returns: a configured ``AntennaSolver3D``.

``AntennaSolver3D.add_geometry``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    AntennaSolver3D.add_geometry(*, shape, material, face_impedances=None)

Add isotropic bulk, PEC, or impedance geometry inside the radiation box.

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
     - Solid in metres or a two-sided ``fem.shapes.Sheet``. Use PEC, SurfaceImpedance or GoodConductor on a sheet.
   * - ``material``
     - ``MaterialAssignment``
     - Yes
     - ``—``
     - Passive isotropic bulk Material, PEC, SurfaceImpedance, or GoodConductor.
   * - ``face_impedances``
     - ``Mapping[str, SurfaceImpedance | GoodConductor] | None``
     - No
     - ``None``
     - Override selected conductor faces with a SurfaceImpedance or GoodConductor. Boxes and rectangular extrusions accept x-, x+, y-, y+, z-, z+. Cylinders and other extrusions accept z caps.

Returns: None.

``AntennaSolver3D.add_mesh_refinement``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    AntennaSolver3D.add_mesh_refinement(*, shape, max_element_size)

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

``AntennaSolver3D.add_pml``
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    AntennaSolver3D.add_pml(*, thickness='auto', order=3, sigma_max=5.0, direction='all')

Configure an exterior PML. Automatic antenna domains require all six sides.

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
     - PML thickness per side in metres. 'auto' uses one third wavelength at the sizing frequency.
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
     - One exterior face, an axis pair, or 'all' exterior faces. Automatic ranges require 'all'.

Returns: the ``PMLSpec`` profile.

``AntennaSolver3D.add_nf2ff``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    AntennaSolver3D.add_nf2ff(distance='auto', *, x_range=None, y_range=None, z_range=None)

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

``AntennaSolver3D.add_waveguide_port``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    AntennaSolver3D.add_waveguide_port(*, name, axis, position, cross_section, mode=1, num_modes=None, polarization_axis=None, microstrip=False, amplitude=1.0, phase_deg=0.0)

Assign a wave port, retaining close partners of the requested channels.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``name``
     - ``str | None``
     - Yes
     - ``—``
     - Unique port name.
   * - ``axis``
     - ``Literal['x', 'y', 'z']``
     - Yes
     - ``—``
     - Waveguide or feed axis ('x', 'y', or 'z').
   * - ``position``
     - ``float``
     - Yes
     - ``—``
     - Reference plane coordinate in metres along the guide axis.
   * - ``cross_section``
     - ``Shape``
     - Yes
     - ``—``
     - 2D ``fem.shapes`` object selecting the conforming port aperture.
   * - ``mode``
     - ``int``
     - No
     - ``1``
     - One-based effective-index rank of the launched mode.
   * - ``num_modes``
     - ``int | None``
     - No
     - ``None``
     - Retained termination mode count; None defaults to the selected mode rank.
   * - ``polarization_axis``
     - ``array-like | None``
     - No
     - ``None``
     - Optional real two-vector for the first channel of a fundamental pair, in the remaining Cartesian axes in order.
   * - ``microstrip``
     - ``bool``
     - No
     - ``False``
     - Use a rectangular window on an unshielded board edge. Place one edge on ground and include the strip, substrate and additional air.
   * - ``amplitude``
     - ``float``
     - No
     - ``1.0``
     - Incident power-wave magnitude in square roots of watts.
   * - ``phase_deg``
     - ``float``
     - No
     - ``0.0``
     - Phase in degrees for the drive or displayed vector phasor.

Returns: None.

``AntennaSolver3D.add_discrete_port``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    AntennaSolver3D.add_discrete_port(*, name, axis, gap, impedance=50.0, amplitude=1.0, phase_deg=0.0)

Assign a box or cylindrical feed gap between conductors with a real reference impedance.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``name``
     - ``str | None``
     - Yes
     - ``—``
     - Unique port name.
   * - ``axis``
     - ``Literal['x', 'y', 'z']``
     - Yes
     - ``—``
     - Waveguide or feed axis ('x', 'y', or 'z').
   * - ``gap``
     - ``Box | Cylinder``
     - Yes
     - ``—``
     - ``Box`` or ``Cylinder`` spanning the two feed conductors along the port axis.
   * - ``impedance``
     - ``float``
     - No
     - ``50.0``
     - Positive real reference impedance in ohms.
   * - ``amplitude``
     - ``float``
     - No
     - ``1.0``
     - Incident power-wave magnitude in square roots of watts.
   * - ``phase_deg``
     - ``float``
     - No
     - ``0.0``
     - Phase in degrees for the drive or displayed vector phasor.

Returns: None.

``AntennaSolver3D.solve_port_modes``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    AntennaSolver3D.solve_port_modes(*, port, frequency=None, backend='cpu', tracking=False, reference=None, selection=None)

Compute the selected port's 2D ModeSet for inspection before a driven solve.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``port``
     - ``str``
     - Yes
     - ``—``
     - Name of a configured waveguide port.
   * - ``frequency``
     - ``float``
     - No
     - ``None``
     - Operating frequency in hertz; finite and positive.
   * - ``backend``
     - ``str``
     - No
     - ``'cpu'``
     - 'cpu' tries SPARTA on ARM64 or PARDISO on x86-64. 'gpu' tries Apple Metal or NVIDIA CUDA. 'auto' uses problem size and capabilities. 'scipy', 'pardiso', 'cuda-hybrid', 'cuda-resident', 'sparta-cpu' and 'sparta-metal' require the specified runtime. 'hybrid' requires CUDA.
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

Returns: a 2D waveguide ``ModeSet``.

``AntennaSolver3D.set_excitation``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    AntennaSolver3D.set_excitation(*, port, amplitude, phase_deg=0.0)

Set the incident power-wave magnitude in sqrt(W) and phase in degrees.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``port``
     - ``str``
     - Yes
     - ``—``
     - Name of a configured waveguide port.
   * - ``amplitude``
     - ``float``
     - Yes
     - ``—``
     - Incident power-wave magnitude in square roots of watts.
   * - ``phase_deg``
     - ``float``
     - No
     - ``0.0``
     - Phase in degrees for the drive or displayed vector phasor.

Returns: None.

``AntennaSolver3D.mesh``
~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    AntennaSolver3D.mesh(preset=None, *, max_element_size=None, wavelength_elements=None, cad_point_size=None, element_order=2, geometry_order=2, quadrature_order=5, geometry_tolerance=None, resolve_skin_depth=False)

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
   * - ``cad_point_size``
     - ``float | None``
     - No
     - ``None``
     - Optional CAD vertex edge length in metres, capped by wavelength, material, and feed-gap sizing.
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

``AntennaSolver3D.configure_adaptivity``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    AntennaSolver3D.configure_adaptivity(*, minimum_quality=None, max_growth=None, stagnation_window=3, minimum_reduction=0.01, anisotropic=False, marking_strategy=None, marking_fraction=None, refinement_factor=None, target_growth=1.7, refinement_backend=None, marking_weights=None, refinement_region=None)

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

``AntennaSolver3D.configure_goal_convergence``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    AntennaSolver3D.configure_goal_convergence(observable=None, *, relative_tolerance=0.01, absolute_tolerance=0.0, minimum_passes=2, consecutive_checks=1)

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
     - Required consecutive physical mesh changes below tolerance.

Returns: None.

``AntennaSolver3D.configure_s_parameter_convergence``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    AntennaSolver3D.configure_s_parameter_convergence(*, tolerance=None, minimum_passes=3, consecutive_checks=1)

Stop physical adaptation on the maximum change in the complex port matrix.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``tolerance``
     - ``float | None``
     - No
     - ``None``
     - Maximum absolute complex S-matrix entry change between physical meshes; None restores residual convergence.
   * - ``minimum_passes``
     - ``int``
     - No
     - ``3``
     - Minimum physical mesh solves including the initial solve.
   * - ``consecutive_checks``
     - ``int``
     - No
     - ``1``
     - Required consecutive physical mesh changes below tolerance.

Returns: None.

``AntennaSolver3D.solve``
~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    AntennaSolver3D.solve(*, backend='auto', max_refinements=8, adaptive_tolerance=None, max_elements=None, max_dofs=None, pml_tolerance=None, pml_observable=None, max_pml_refinements=3, tracking=False, reference=None)

Adapt against all independent port excitations, then report their coherent superposition.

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
     - ``None``
     - Physical residual tolerance. With None, the default is 0.02. If S-parameter convergence is configured, its tolerance also supplies the default PML tolerance.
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

Returns: an ``AntennaResult``.

``AntennaSolver3D.sweep``
~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    AntennaSolver3D.sweep(*, frequencies, backend='auto', max_refinements=8, adaptive_tolerance=None, max_elements=None, max_dofs=None, pml_tolerance=None, pml_observable=None, max_pml_refinements=3, adaptation_frequencies=None, tracking=False, reference=None)

Adapt at representative frequencies and evaluate all ports on the final shared mesh.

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
     - ``None``
     - Physical residual tolerance. With None, the default is 0.02. If S-parameter convergence is configured, its tolerance also supplies the default PML tolerance.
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

Returns: an ``AntennaSweep``.

``AntennaSolver3D.show``
~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    AntennaSolver3D.show(*, block=True)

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

``AntennaResult.far_field``
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    AntennaResult.far_field(directions)

Coherent far electric amplitude (V), intensity (W/sr), and linear power ratios.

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

Returns: a ``RadiationPattern``.

``AntennaResult.show_port_modes``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    AntennaResult.show_port_modes(*, port, block=True)

Inspect the numerical port modes in the 2D waveguide viewer.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 18 20 12 16 34

   * - Argument
     - Type
     - Required
     - Default
     - Meaning
   * - ``port``
     - ``str``
     - Yes
     - ``—``
     - Name of a configured waveguide port.
   * - ``block``
     - ``bool``
     - No
     - ``True``
     - Wait for the interactive viewer window to close when true.

Returns: the 2D waveguide mode viewer.

``AntennaResult.plot``
~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    AntennaResult.plot(*, component='S-parameters', quantity=None, phase_deg=0.0)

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
     - ``'S-parameters'``
     - 'S-parameters', 'Total E', 'Total H', 'Surface current', 'Directivity', 'Gain', or 'Realized gain'.
   * - ``quantity``
     - ``str | None``
     - No
     - ``None``
     - Network magnitude (dB) or phase (deg); real or imaginary vector field.
   * - ``phase_deg``
     - ``float``
     - No
     - ``0.0``
     - Phase in degrees for the drive or displayed vector phasor.

Returns: a Matplotlib Figure for S-parameters or a PyVista plotter for 3D fields, currents, and patterns.

``AntennaResult.show``
~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    AntennaResult.show(*, block=True)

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

``AntennaResult.save``
~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    AntennaResult.save(path)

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
     - Destination HDF5 archive path.

Returns: the written HDF5 ``Path``.

``AntennaSweep.plot``
~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    AntennaSweep.plot(*, component='S-parameters', case=0, quantity=None, phase_deg=0.0)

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
     - ``'S-parameters'``
     - 'S-parameters', 'Total E', 'Total H', 'Surface current', 'Directivity', 'Gain', or 'Realized gain'.
   * - ``case``
     - ``int``
     - No
     - ``0``
     - Zero-based sweep case index.
   * - ``quantity``
     - ``str | None``
     - No
     - ``None``
     - Network magnitude (dB) or phase (deg); real or imaginary vector field.
   * - ``phase_deg``
     - ``float``
     - No
     - ``0.0``
     - Phase in degrees for the drive or displayed vector phasor.

Returns: a Matplotlib Figure for S-parameters or a PyVista plotter for 3D fields, currents, and patterns.

``AntennaSweep.show``
~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    AntennaSweep.show(*, block=True)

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

``AntennaSweep.save``
~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    AntennaSweep.save(path)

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
     - Destination HDF5 archive path.

Returns: the written HDF5 ``Path``.

Result attributes and diagnostics
---------------------------------

.. list-table:: Key result properties
   :header-rows: 1
   :widths: 28 22 50

   * - Attribute
     - Type / units
     - Meaning
   * - ``s_parameters`` / ``active_s_parameters``
     - complex arrays
     - Multiport S-matrix (rows receive, columns launch) and active reflection ``(Sa)_i / a_i``.
   * - ``modal_s_parameters`` / ``channels`` / ``outgoing``
     - dict / tuple / dict
     - Outgoing rows for all retained propagating modes, ``(port, mode)`` ordering, and coherent waves.
   * - ``port_modes[name]``
     - ModeSet
     - Native port eigenpairs and the transformation from channels to native modes. Use ``channel_fields(rank)`` for the physical channel at the reference plane.
   * - ``port_voltage`` / ``port_current``
     - dict[str, complex]
     - Peak complex terminal voltage (V) and current (A) at each discrete gap port.
   * - ``radiated_power`` / ``accepted_power`` / ``incident_power``
     - float (W)
     - Integrated NF2FF radiated power, net port accepted power, and total incident power.
   * - ``electric_field`` / ``magnetic_field`` / ``surface_current``
     - complex arrays
     - Cell-averaged E (V/m), H (A/m), and conductor surface currents (A/m).
   * - ``RadiationPattern`` (from ``far_field``)
     - dataclass
     - ``electric`` (V), ``intensity`` (W/sr), ``directivity``, ``gain``, and ``realized_gain``.
   * - ``sweep.frequencies`` / ``sweep.s_parameters``
     - float / complex arrays
     - Ascending sweep frequencies (Hz) and stacked S-parameter tensor.
   * - ``mesh_data`` / ``solve_info``
     - MeshSnapshot / dict
     - Read-only mesh view (including ``nf2ff_bounds``) and physical/PML refinement history.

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
