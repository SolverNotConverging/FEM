fem.scattering user API
=======================

Version 2.2.0. This reference covers the deliberately supported user API.
Implementation helpers are documented in their source modules.

Plane-wave scattering
---------------------

See the `solver guide <../solvers/scattering.rst>`_ for field conventions and examples.

``ScatteringResult``, ``ScatteringSolver2D``, ``ScatteringSolver3D``.

``ScatteringSolver2D``
~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ScatteringSolver2D(*, frequency, x_range, y_range, polarization='TM', direction=(1, 0), pml_thickness=None, pml_layers=5)

Plane-wave scattering in the xy plane by infinite z-invariant targets.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 16 20 12 16 36

   * - Argument
     - Type / units
     - Required / optional
     - Default
     - Meaning
   * - ``frequency``
     - ``array-like or scalar``
     - Required
     - ``—``
     - Operating frequency in hertz; finite and positive.
   * - ``x_range``
     - ``float | tuple[float, float] / m``
     - Required
     - ``—``
     - Physical x extent or increasing bounds, in metres.
   * - ``y_range``
     - ``float | tuple[float, float] / m``
     - Required
     - ``—``
     - Physical y extent or increasing bounds, in metres.
   * - ``polarization``
     - ``str``
     - Optional
     - ``'TM'``
     - TE (Hz) or TM (Ez) relative to the invariant z axis.
   * - ``direction``
     - ``tuple``
     - Optional
     - ``(1, 0)``
     - Cartesian propagation direction, normalized internally.
   * - ``pml_thickness``
     - ``array-like or scalar``
     - Optional
     - ``None``
     - Exterior PML thickness per side in metres. Defaults to one third of the free-space wavelength at the constructor frequency.
   * - ``pml_layers``
     - ``int``
     - Optional
     - ``5``
     - Number of mesh layers normal to each face of the physical box.

Returns: the configured solver.

``ScatteringSolver2D.add_geometry``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ScatteringSolver2D.add_geometry(*, shape, material)

Add a bounded inclusion. Later objects take precedence in overlaps.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 16 20 12 16 36

   * - Argument
     - Type / units
     - Required / optional
     - Default
     - Meaning
   * - ``shape``
     - ``array-like or scalar``
     - Required
     - ``—``
     - A predefined fem.common.shapes object in metres.
   * - ``material``
     - ``array-like or scalar``
     - Required
     - ``—``
     - Isotropic bulk material, PEC, surface impedance or good conductor.

Returns: None.

``ScatteringSolver2D.add_mesh_refinement``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ScatteringSolver2D.add_mesh_refinement(*, shape, max_element_size)

Set a local size in a rectangle, box, circle or sphere in physical coordinates.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 16 20 12 16 36

   * - Argument
     - Type / units
     - Required / optional
     - Default
     - Meaning
   * - ``shape``
     - ``array-like or scalar``
     - Required
     - ``—``
     - A predefined fem.common.shapes object in metres.
   * - ``max_element_size``
     - ``array-like or scalar``
     - Required
     - ``—``
     - Maximum initial element edge length in metres.

Returns: None.

``ScatteringSolver2D.add_pml``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ScatteringSolver2D.add_pml(*, thickness: "float | Literal['auto']" = 'auto', order: 'int' = 3, sigma_max: 'float' = 5.0, direction: 'str' = 'all') -> 'PMLSpec'

Add a polynomial PML on selected exterior sides. Auto thickness is one third wavelength.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 16 20 12 16 36

   * - Argument
     - Type / units
     - Required / optional
     - Default
     - Meaning
   * - ``thickness``
     - ``float | Literal['auto']``
     - Optional
     - ``'auto'``
     - Thickness in metres inside each selected outer face. Auto uses one third of the free-space wavelength.
   * - ``order``
     - ``int``
     - Optional
     - ``3``
     - Polynomial order of the PML profile.
   * - ``sigma_max``
     - ``float``
     - Optional
     - ``5.0``
     - Backend PML-strength magnitude; the outgoing stretch has negative imaginary sign.
   * - ``direction``
     - ``str``
     - Optional
     - ``'all'``
     - One face, an axis pair, or all exterior faces.

Returns: the PML profile.

``ScatteringSolver2D.add_nf2ff``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ScatteringSolver2D.add_nf2ff(distance='auto', *, x_range=None, y_range=None, z_range=None)

Place a closed vacuum NF2FF surface by its inset from the PML or by axis ranges.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 16 20 12 16 36

   * - Argument
     - Type / units
     - Required / optional
     - Default
     - Meaning
   * - ``distance``
     - ``str``
     - Optional
     - ``'auto'``
     - Inset in metres from each PML interface, or 'auto' for a wavelength-based vacuum clearance.
   * - ``x_range``
     - ``float | tuple[float, float] / m``
     - Optional
     - ``None``
     - Physical x extent or increasing bounds, in metres.
   * - ``y_range``
     - ``float | tuple[float, float] / m``
     - Optional
     - ``None``
     - Physical y extent or increasing bounds, in metres.
   * - ``z_range``
     - ``array-like or scalar``
     - Optional
     - ``None``
     - Physical z extent or increasing bounds, in metres.

Returns: None.

``ScatteringSolver2D.mesh``
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ScatteringSolver2D.mesh(preset: str | None = None, *, max_element_size=None, wavelength_elements=None, element_order=2, quadrature_order=5, geometry_tolerance=None, resolve_skin_depth=False)

Build a conforming triangular or tetrahedral mesh with a target size in metres.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 16 20 12 16 36

   * - Argument
     - Type / units
     - Required / optional
     - Default
     - Meaning
   * - ``preset``
     - ``str | None``
     - Optional
     - ``None``
     - Initial RF mesh resolution, from Extremely coarse through Normal to Extremely fine. Automatic sizing uses Normal.
   * - ``max_element_size``
     - ``array-like or scalar``
     - Optional
     - ``None``
     - Maximum initial element edge length in metres.
   * - ``wavelength_elements``
     - ``array-like or scalar``
     - Optional
     - ``None``
     - Minimum number of initial elements per local wavelength.
   * - ``element_order``
     - ``int``
     - Optional
     - ``2``
     - Finite-element polynomial order supported by this backend.
   * - ``quadrature_order``
     - ``int``
     - Optional
     - ``5``
     - Polynomial integration degree for finite-element assembly. Defaults to five.
   * - ``geometry_tolerance``
     - ``array-like or scalar``
     - Optional
     - ``None``
     - Target chord sagitta on curved CAD boundaries, in metres. None uses curvature-based sizing.
   * - ``resolve_skin_depth``
     - ``bool``
     - Optional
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
   :widths: 16 20 12 16 36

   * - Argument
     - Type / units
     - Required / optional
     - Default
     - Meaning
   * - ``minimum_quality``
     - ``array-like or scalar``
     - Optional
     - ``None``
     - Optional lower bound on candidate simplex mean-ratio quality.
   * - ``max_growth``
     - ``array-like or scalar``
     - Optional
     - ``None``
     - Optional maximum candidate-to-previous element-count ratio.
   * - ``stagnation_window``
     - ``int``
     - Optional
     - ``3``
     - Consecutive insufficient reductions before stopping. None disables the check.
   * - ``minimum_reduction``
     - ``float``
     - Optional
     - ``0.01``
     - Minimum fractional residual reduction per refinement for the stagnation check.
   * - ``anisotropic``
     - ``bool``
     - Optional
     - ``False``
     - Use a directional MMG metric based on local residual-density gradients in nonperiodic 2D and 3D.
   * - ``marking_strategy``
     - ``array-like or scalar``
     - Optional
     - ``None``
     - Cell selection rule: growth, fraction_of_worst_error, fraction_of_elements, or bulk. Defaults to growth, or bulk when only a fraction is supplied.
   * - ``marking_fraction``
     - ``array-like or scalar``
     - Optional
     - ``None``
     - Fraction in (0, 1] for the selected error or element fraction rule. Defaults to 0.5.
   * - ``refinement_factor``
     - ``array-like or scalar``
     - Optional
     - ``None``
     - Divide marked element diameters by this factor to set local target lengths. Must exceed one.
   * - ``target_growth``
     - ``float``
     - Optional
     - ``1.7``
     - Desired element-count ratio used to estimate the growth marking budget.
   * - ``refinement_backend``
     - ``array-like or scalar``
     - Optional
     - ``None``
     - Auto uses MMG with Gmsh fallback. Select gmsh for isotropic CAD remeshing.
   * - ``marking_weights``
     - ``array-like or scalar``
     - Optional
     - ``None``
     - Positive multipliers on local squared residual terms. All terms default to one.
   * - ``refinement_region``
     - ``array-like or scalar``
     - Optional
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
   :widths: 16 20 12 16 36

   * - Argument
     - Type / units
     - Required / optional
     - Default
     - Meaning
   * - ``observable``
     - ``array-like or scalar``
     - Optional
     - ``None``
     - Function returning one scalar or a fixed-shape array from a solved result. None disables this stopping test.
   * - ``relative_tolerance``
     - ``float``
     - Optional
     - ``0.01``
     - Relative change allowed for each observable component across physical meshes.
   * - ``absolute_tolerance``
     - ``float``
     - Optional
     - ``0.0``
     - Additive change allowed in the units of each observable component, as a scalar or broadcastable array.
   * - ``minimum_passes``
     - ``int``
     - Optional
     - ``2``
     - Minimum physical mesh solves including the initial solve.
   * - ``consecutive_checks``
     - ``int``
     - Optional
     - ``1``
     - Number of consecutive passing physical mesh comparisons.

Returns: None.

``ScatteringSolver2D.solve``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ScatteringSolver2D.solve(*, backend='auto', max_refinements=8, adaptive_tolerance=0.02, max_elements=None, max_dofs=None, pml_tolerance=None, pml_observable=None, max_pml_refinements=3)

Refine the physical mesh by residual and the PML by observable change.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 16 20 12 16 36

   * - Argument
     - Type / units
     - Required / optional
     - Default
     - Meaning
   * - ``backend``
     - ``str``
     - Optional
     - ``'auto'``
     - SciPy CPU or NVIDIA cuDSS (gpu or hybrid). Auto probes cuDSS.
   * - ``max_refinements``
     - ``int``
     - Optional
     - ``8``
     - Maximum mesh refinements after the initial solve; zero means one solve.
   * - ``adaptive_tolerance``
     - ``float``
     - Optional
     - ``0.02``
     - Relative discretization-residual stopping threshold.
   * - ``max_elements``
     - ``array-like or scalar``
     - Optional
     - ``None``
     - Adaptive mesh element budget.
   * - ``max_dofs``
     - ``array-like or scalar``
     - Optional
     - ``None``
     - Maximum field-space size on an adaptive candidate mesh before eliminating boundary DOFs.
   * - ``pml_tolerance``
     - ``array-like or scalar``
     - Optional
     - ``None``
     - Relative tolerance on the observable change after doubling shell layers. Defaults to adaptive_tolerance.
   * - ``pml_observable``
     - ``array-like or scalar``
     - Optional
     - ``None``
     - Optional function returning a finite scalar or array from a result for the shell convergence check.
   * - ``max_pml_refinements``
     - ``int``
     - Optional
     - ``3``
     - Maximum shell doublings within the overall refinement budget.

Returns: a ScatteringResult.

``ScatteringSolver2D.show``
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ScatteringSolver2D.show(*, block: 'bool' = True)

.. list-table:: Arguments
   :header-rows: 1
   :widths: 16 20 12 16 36

   * - Argument
     - Type / units
     - Required / optional
     - Default
     - Meaning
   * - ``block``
     - ``bool``
     - Optional
     - ``True``
     - Wait for the interactive viewer to close when true.

Returns: the displayed figure or plotter.

``ScatteringSolver3D``
~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ScatteringSolver3D(*, frequency, x_range, y_range, z_range, direction=(1, 0, 0), electric_vector=(0, 1, 0), pml_thickness=None, pml_layers=5)

Full-vector Maxwell scattering by bounded three-dimensional targets.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 16 20 12 16 36

   * - Argument
     - Type / units
     - Required / optional
     - Default
     - Meaning
   * - ``frequency``
     - ``array-like or scalar``
     - Required
     - ``—``
     - Operating frequency in hertz; finite and positive.
   * - ``x_range``
     - ``float | tuple[float, float] / m``
     - Required
     - ``—``
     - Physical x extent or increasing bounds, in metres.
   * - ``y_range``
     - ``float | tuple[float, float] / m``
     - Required
     - ``—``
     - Physical y extent or increasing bounds, in metres.
   * - ``z_range``
     - ``array-like or scalar``
     - Required
     - ``—``
     - Physical z extent or increasing bounds, in metres.
   * - ``direction``
     - ``tuple``
     - Optional
     - ``(1, 0, 0)``
     - Cartesian propagation direction, normalized internally.
   * - ``electric_vector``
     - ``tuple``
     - Optional
     - ``(0, 1, 0)``
     - Real incident electric polarization perpendicular to propagation.
   * - ``pml_thickness``
     - ``array-like or scalar``
     - Optional
     - ``None``
     - Exterior PML thickness per side in metres. Defaults to one third of the free-space wavelength at the constructor frequency.
   * - ``pml_layers``
     - ``int``
     - Optional
     - ``5``
     - Number of mesh layers normal to each face of the physical box.

Returns: the configured solver.

``ScatteringSolver3D.add_geometry``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ScatteringSolver3D.add_geometry(*, shape, material)

Add a bounded inclusion. Later objects take precedence in overlaps.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 16 20 12 16 36

   * - Argument
     - Type / units
     - Required / optional
     - Default
     - Meaning
   * - ``shape``
     - ``array-like or scalar``
     - Required
     - ``—``
     - A predefined fem.common.shapes object in metres.
   * - ``material``
     - ``array-like or scalar``
     - Required
     - ``—``
     - Isotropic bulk material, PEC, surface impedance or good conductor.

Returns: None.

``ScatteringSolver3D.add_mesh_refinement``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ScatteringSolver3D.add_mesh_refinement(*, shape, max_element_size)

Set a local size in a rectangle, box, circle or sphere in physical coordinates.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 16 20 12 16 36

   * - Argument
     - Type / units
     - Required / optional
     - Default
     - Meaning
   * - ``shape``
     - ``array-like or scalar``
     - Required
     - ``—``
     - A predefined fem.common.shapes object in metres.
   * - ``max_element_size``
     - ``array-like or scalar``
     - Required
     - ``—``
     - Maximum initial element edge length in metres.

Returns: None.

``ScatteringSolver3D.add_pml``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ScatteringSolver3D.add_pml(*, thickness: "float | Literal['auto']" = 'auto', order: 'int' = 3, sigma_max: 'float' = 5.0, direction: 'str' = 'all') -> 'PMLSpec'

Add a polynomial PML on selected exterior sides. Auto thickness is one third wavelength.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 16 20 12 16 36

   * - Argument
     - Type / units
     - Required / optional
     - Default
     - Meaning
   * - ``thickness``
     - ``float | Literal['auto']``
     - Optional
     - ``'auto'``
     - Thickness in metres inside each selected outer face. Auto uses one third of the free-space wavelength.
   * - ``order``
     - ``int``
     - Optional
     - ``3``
     - Polynomial order of the PML profile.
   * - ``sigma_max``
     - ``float``
     - Optional
     - ``5.0``
     - Backend PML-strength magnitude; the outgoing stretch has negative imaginary sign.
   * - ``direction``
     - ``str``
     - Optional
     - ``'all'``
     - One face, an axis pair, or all exterior faces.

Returns: the PML profile.

``ScatteringSolver3D.add_nf2ff``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ScatteringSolver3D.add_nf2ff(distance='auto', *, x_range=None, y_range=None, z_range=None)

Place a closed vacuum NF2FF surface by its inset from the PML or by axis ranges.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 16 20 12 16 36

   * - Argument
     - Type / units
     - Required / optional
     - Default
     - Meaning
   * - ``distance``
     - ``str``
     - Optional
     - ``'auto'``
     - Inset in metres from each PML interface, or 'auto' for a wavelength-based vacuum clearance.
   * - ``x_range``
     - ``float | tuple[float, float] / m``
     - Optional
     - ``None``
     - Physical x extent or increasing bounds, in metres.
   * - ``y_range``
     - ``float | tuple[float, float] / m``
     - Optional
     - ``None``
     - Physical y extent or increasing bounds, in metres.
   * - ``z_range``
     - ``array-like or scalar``
     - Optional
     - ``None``
     - Physical z extent or increasing bounds, in metres.

Returns: None.

``ScatteringSolver3D.mesh``
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ScatteringSolver3D.mesh(preset: str | None = None, *, max_element_size=None, wavelength_elements=None, element_order=2, quadrature_order=5, geometry_tolerance=None, resolve_skin_depth=False)

Build a conforming triangular or tetrahedral mesh with a target size in metres.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 16 20 12 16 36

   * - Argument
     - Type / units
     - Required / optional
     - Default
     - Meaning
   * - ``preset``
     - ``str | None``
     - Optional
     - ``None``
     - Initial RF mesh resolution, from Extremely coarse through Normal to Extremely fine. Automatic sizing uses Normal.
   * - ``max_element_size``
     - ``array-like or scalar``
     - Optional
     - ``None``
     - Maximum initial element edge length in metres.
   * - ``wavelength_elements``
     - ``array-like or scalar``
     - Optional
     - ``None``
     - Minimum number of initial elements per local wavelength.
   * - ``element_order``
     - ``int``
     - Optional
     - ``2``
     - Finite-element polynomial order supported by this backend.
   * - ``quadrature_order``
     - ``int``
     - Optional
     - ``5``
     - Polynomial integration degree for finite-element assembly. Defaults to five.
   * - ``geometry_tolerance``
     - ``array-like or scalar``
     - Optional
     - ``None``
     - Target chord sagitta on curved CAD boundaries, in metres. None uses curvature-based sizing.
   * - ``resolve_skin_depth``
     - ``bool``
     - Optional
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
   :widths: 16 20 12 16 36

   * - Argument
     - Type / units
     - Required / optional
     - Default
     - Meaning
   * - ``minimum_quality``
     - ``array-like or scalar``
     - Optional
     - ``None``
     - Optional lower bound on candidate simplex mean-ratio quality.
   * - ``max_growth``
     - ``array-like or scalar``
     - Optional
     - ``None``
     - Optional maximum candidate-to-previous element-count ratio.
   * - ``stagnation_window``
     - ``int``
     - Optional
     - ``3``
     - Consecutive insufficient reductions before stopping. None disables the check.
   * - ``minimum_reduction``
     - ``float``
     - Optional
     - ``0.01``
     - Minimum fractional residual reduction per refinement for the stagnation check.
   * - ``anisotropic``
     - ``bool``
     - Optional
     - ``False``
     - Use a directional MMG metric based on local residual-density gradients in nonperiodic 2D and 3D.
   * - ``marking_strategy``
     - ``array-like or scalar``
     - Optional
     - ``None``
     - Cell selection rule: growth, fraction_of_worst_error, fraction_of_elements, or bulk. Defaults to growth, or bulk when only a fraction is supplied.
   * - ``marking_fraction``
     - ``array-like or scalar``
     - Optional
     - ``None``
     - Fraction in (0, 1] for the selected error or element fraction rule. Defaults to 0.5.
   * - ``refinement_factor``
     - ``array-like or scalar``
     - Optional
     - ``None``
     - Divide marked element diameters by this factor to set local target lengths. Must exceed one.
   * - ``target_growth``
     - ``float``
     - Optional
     - ``1.7``
     - Desired element-count ratio used to estimate the growth marking budget.
   * - ``refinement_backend``
     - ``array-like or scalar``
     - Optional
     - ``None``
     - Auto uses MMG with Gmsh fallback. Select gmsh for isotropic CAD remeshing.
   * - ``marking_weights``
     - ``array-like or scalar``
     - Optional
     - ``None``
     - Positive multipliers on local squared residual terms. All terms default to one.
   * - ``refinement_region``
     - ``array-like or scalar``
     - Optional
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
   :widths: 16 20 12 16 36

   * - Argument
     - Type / units
     - Required / optional
     - Default
     - Meaning
   * - ``observable``
     - ``array-like or scalar``
     - Optional
     - ``None``
     - Function returning one scalar or a fixed-shape array from a solved result. None disables this stopping test.
   * - ``relative_tolerance``
     - ``float``
     - Optional
     - ``0.01``
     - Relative change allowed for each observable component across physical meshes.
   * - ``absolute_tolerance``
     - ``float``
     - Optional
     - ``0.0``
     - Additive change allowed in the units of each observable component, as a scalar or broadcastable array.
   * - ``minimum_passes``
     - ``int``
     - Optional
     - ``2``
     - Minimum physical mesh solves including the initial solve.
   * - ``consecutive_checks``
     - ``int``
     - Optional
     - ``1``
     - Number of consecutive passing physical mesh comparisons.

Returns: None.

``ScatteringSolver3D.solve``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ScatteringSolver3D.solve(*, backend='auto', max_refinements=8, adaptive_tolerance=0.02, max_elements=None, max_dofs=None, pml_tolerance=None, pml_observable=None, max_pml_refinements=3)

Refine the physical mesh by residual and the PML by observable change.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 16 20 12 16 36

   * - Argument
     - Type / units
     - Required / optional
     - Default
     - Meaning
   * - ``backend``
     - ``str``
     - Optional
     - ``'auto'``
     - SciPy CPU or NVIDIA cuDSS (gpu or hybrid). Auto probes cuDSS.
   * - ``max_refinements``
     - ``int``
     - Optional
     - ``8``
     - Maximum mesh refinements after the initial solve; zero means one solve.
   * - ``adaptive_tolerance``
     - ``float``
     - Optional
     - ``0.02``
     - Relative discretization-residual stopping threshold.
   * - ``max_elements``
     - ``array-like or scalar``
     - Optional
     - ``None``
     - Adaptive mesh element budget.
   * - ``max_dofs``
     - ``array-like or scalar``
     - Optional
     - ``None``
     - Maximum field-space size on an adaptive candidate mesh before eliminating boundary DOFs.
   * - ``pml_tolerance``
     - ``array-like or scalar``
     - Optional
     - ``None``
     - Relative tolerance on the observable change after doubling shell layers. Defaults to adaptive_tolerance.
   * - ``pml_observable``
     - ``array-like or scalar``
     - Optional
     - ``None``
     - Optional function returning a finite scalar or array from a result for the shell convergence check.
   * - ``max_pml_refinements``
     - ``int``
     - Optional
     - ``3``
     - Maximum shell doublings within the overall refinement budget.

Returns: a ScatteringResult.

``ScatteringSolver3D.show``
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ScatteringSolver3D.show(*, block: 'bool' = True)

.. list-table:: Arguments
   :header-rows: 1
   :widths: 16 20 12 16 36

   * - Argument
     - Type / units
     - Required / optional
     - Default
     - Meaning
   * - ``block``
     - ``bool``
     - Optional
     - ``True``
     - Wait for the interactive viewer to close when true.

Returns: the displayed figure or plotter.

``ScatteringResult.radar_cross_section``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ScatteringResult.radar_cross_section(directions)

Bistatic width (m) or area (m²) for each Cartesian observation direction.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 16 20 12 16 36

   * - Argument
     - Type / units
     - Required / optional
     - Default
     - Meaning
   * - ``directions``
     - ``array-like or scalar``
     - Required
     - ``—``
     - Cartesian observation directions, one per row.

Returns: an array of widths (m) or areas (m²).

``ScatteringResult.plot``
~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ScatteringResult.plot(*, component=None, quantity='real')

Plot a field such as 'Total Et' (TE) or 'Incident Ez' (TM), or 'RCS'.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 16 20 12 16 36

   * - Argument
     - Type / units
     - Required / optional
     - Default
     - Meaning
   * - ``component``
     - ``str | None``
     - Optional
     - ``None``
     - Incident, total or scattered field. Choose Et/Hz for 2D TE, Ez/Ht for 2D TM, or E/H in 3D. Full 2D arrows include 'Total E vector' and 'Total H vector'. RCS in either dimension, or Surface current on a 3D conductor.
   * - ``quantity``
     - ``str``
     - Optional
     - ``'real'``
     - Real part, imaginary part, or magnitude.

Returns: a PyVista plotter for 3D or full vector views and a Matplotlib figure for planar fields and scattering width.

``ScatteringResult.show``
~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ScatteringResult.show(*, block: 'bool' = True)

.. list-table:: Arguments
   :header-rows: 1
   :widths: 16 20 12 16 36

   * - Argument
     - Type / units
     - Required / optional
     - Default
     - Meaning
   * - ``block``
     - ``bool``
     - Optional
     - ``True``
     - Wait for the interactive viewer to close when true.

Returns: the displayed figure or plotter.

``ScatteringResult.export_vtk``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    ScatteringResult.export_vtk(path)

Write a .vtm collection with its field and angular RCS blocks for ParaView.

.. list-table:: Arguments
   :header-rows: 1
   :widths: 16 20 12 16 36

   * - Argument
     - Type / units
     - Required / optional
     - Default
     - Meaning
   * - ``path``
     - ``str | PathLike``
     - Required
     - ``—``
     - HDF5 result path for save, or .vtm path for export_vtk.

Returns: the VTM path.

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
   :widths: 16 20 12 16 36

   * - Argument
     - Type / units
     - Required / optional
     - Default
     - Meaning
   * - ``path``
     - ``str | PathLike``
     - Required
     - ``—``
     - HDF5 result path for save, or .vtm path for export_vtk.

Returns: the HDF5 path.
