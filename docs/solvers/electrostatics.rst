Electrostatic Solver
====================

.. contents:: On this page
   :local:
   :depth: 2

Overview
--------

``fem.ElectrostaticSolver`` computes the static electric potential :math:`\phi`,
electric field :math:`\mathbf{E}`, electric displacement :math:`\mathbf{D}`,
induced conductor charges, and stored electrostatic energy in 1D, 2D, and 3D
domains. It models arbitrary dielectric regions (isotropic, diagonal, or
symmetric positive-definite permittivity tensors), prescribed electrode
potentials on domain faces or embedded conductors, and volume space-charge
densities.

All lengths are in metres, potentials in volts, charge densities in C/m³, and
permittivities are relative to :math:`\varepsilon_0`.

First example
-------------

This 1D parallel-plate capacitor holds two plates 10 mm apart at 0 V and 1 V
across vacuum and computes the stored charge and energy:

.. code-block:: python

    import fem

    solver = fem.ElectrostaticSolver(dim=1, x_range=0.01, outer_potential=None)
    solver.set_potential(geometry="left", potential=0.0, name="ground")
    solver.set_potential(geometry="right", potential=1.0, name="signal")
    solver.mesh(max_element_size=0.0005)
    result = solver.solve(max_refinements=2, backend="auto")

    print(f"charge = {result.conductor_charge('signal'):.6e} C/m^2")
    print(f"energy = {result.energy:.6e} J/m^2")

    result.save("electrostatics.h5")
    loaded = fem.load("electrostatics.h5")
    loaded.show()

Step-by-step walkthrough
~~~~~~~~~~~~~~~~~~~~~~~~

1. **Create the solver:** ``ElectrostaticSolver(dim=1, x_range=0.01, outer_potential=None)``
   defines a 1D interval :math:`x \in [0, 0.01]` m filled with vacuum. Setting
   ``outer_potential=None`` leaves exterior boundaries free (natural zero-flux)
   unless assigned explicitly.
2. **Assign electrode potentials:** ``set_potential(...)`` fixes the left
   endpoint at 0 V and the right endpoint at 1 V. Giving each electrode a
   ``name`` enables querying its induced charge on the result.
3. **Build the initial mesh:** ``mesh(max_element_size=0.0005)`` creates a
   conforming 1D mesh of quadratic Lagrange elements with maximum element length
   0.5 mm.
4. **Solve with adaptive refinement:** ``solve(max_refinements=2, backend="auto")``
   assembles and solves the linear system, evaluates local error indicators, and
   refines up to twice until the relative residual drops below 0.05.
5. **Inspect, save, and display:** ``conductor_charge("signal")`` returns the
   surface charge density (C/m² in 1D), ``save(...)`` writes an atomic HDF5
   archive, ``fem.load(...)`` reopens it without re-solving, and ``show()``
   opens the interactive viewer.

Workflow
--------

Every electrostatic simulation follows five stages:

1. **Construct** ``fem.ElectrostaticSolver`` with dimension, physical bounds,
   background material, and exterior potential condition.
2. **Build the scene** by placing dielectrics (``add_geometry``, ``add_layer``,
   ``add_rectangle``, ``add_circle``, ``add_polygon``, ``add_box``,
   ``add_sphere``), prescribing potentials (``set_potential``), and adding
   volume charge (``add_charge_density``).
3. **Discretize** with ``mesh(...)``, or let ``solve()`` generate the mesh
   automatically using defaults.
4. **Solve** with ``solve(...)`` (optionally after ``configure_adaptivity`` or
   ``configure_goal_convergence``). Set ``max_refinements=0`` for a single
   fixed-mesh solve.
5. **Post-process** via result attributes, ``conductor_charge(...)``,
   ``plot(...)``, ``save(...)``, and ``show()``.

Editing geometry invalidates ``mesh_data`` and ``result``; remeshing invalidates
``result``. ``solve()`` automatically rebuilds an invalidated mesh using the
last explicit mesh settings and never saves files or opens windows on its own.

Key API
-------

.. list-table:: Important solver and result API
   :header-rows: 1
   :widths: 24 38 38

   * - Function / Method
     - Arguments and defaults
     - Usage
   * - ``ElectrostaticSolver``
     - ``dim=2``, ``x_range=1.0``, ``y_range=None``, ``z_range=None``,
       ``background_material=vacuum``, ``outer_potential=0.0``
     - Create a 1D, 2D, or 3D electrostatic solver. Set ``outer_potential=None``
       for natural (zero normal displacement) outer walls.
   * - ``add_geometry``
     - ``shape``, ``material``, ``name=None``, ``clip=False``
     - Place any ``fem.shapes`` object with a ``Material`` or ``materials.PEC``.
       Shortcuts: ``add_layer``, ``add_rectangle``, ``add_circle``,
       ``add_polygon``, ``add_box``, ``add_sphere``.
   * - ``set_potential``
     - ``geometry``, ``potential``, ``name=None``
     - Fix voltage (V) on a PEC handle, shape, or named outer face (``left``/``right``,
       ``bottom``/``top``, or ``x-``/``x+``/``y-``/``y+``/``z-``/``z+``).
       A PEC handle uses its existing name for charge queries.
   * - ``add_charge_density``
     - ``geometry``, ``density``, ``name=None``
     - Assign volume space charge density (C/m³) to a dielectric handle or shape.
   * - ``mesh``
     - ``max_element_size=None``, ``element_order=2``, ``geometry_order=2``, ``quadrature_order=5``,
       ``material_aware=True``, ``interface_refinement=0.7``,
       ``boundary_refinement=0.5``
     - Generate the initial conforming mesh. Use ``element_order=1`` for linear
       elements.
   * - ``configure_goal_convergence``
     - ``observable=None``, ``relative_tolerance=0.01``,
       ``absolute_tolerance=0.0``, ``minimum_passes=2``, ``consecutive_checks=1``
     - Stop adaptive refinement once a user-defined observable (such as
       electrode charge or energy) stabilizes across meshes.
   * - ``solve``
     - ``linear_solver_tolerance=1e-10``, ``max_refinements=2``,
       ``adaptive_tolerance=0.05``, ``marking_fraction=0.5``,
       ``max_elements=200000``, ``backend='auto'``
     - Assemble, solve, and adaptively refine; returns ``ElectrostaticResult``.
   * - ``result.conductor_charge``
     - ``name``
     - Return induced charge on a named electrode (C/m² in 1D, C/m in 2D, C in 3D).
   * - ``result.plot``
     - ``component=None``, ``quantity='real'``
     - Return a Matplotlib figure (1D/2D) or PyVista plotter (3D) for
       ``'potential'``, ``'E'``, or ``'D'``.
   * - ``result.save`` / ``result.show``
     - ``path`` / ``block=True``
     - Save to HDF5 (reopen with ``fem.load(path)``) or open the interactive
       Qt/PyVista viewer.

For every method signature, optional parameter, and exception type, see the full
`electrostatics API reference <../api/electrostatics.rst>`_ and the
`materials and shapes guide <../materials_and_shapes.rst>`_.

Execution, formulation, and outputs
-----------------------------------

Mathematical formulation and discretization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``ElectrostaticSolver`` solves Gauss's law in potential form:

.. math::

   -\nabla \cdot \left(\varepsilon_0 \boldsymbol{\varepsilon}_r \nabla \phi\right) = \rho ,
   \qquad \mathbf{E} = -\nabla \phi ,
   \qquad \mathbf{D} = \varepsilon_0 \boldsymbol{\varepsilon}_r \mathbf{E} .

- **Materials:** Relative permittivity :math:`\boldsymbol{\varepsilon}_r` accepts
  a positive scalar, a positive diagonal tuple, or a real symmetric
  positive-definite matrix (2×2 in 2D, 3×3 in 3D).
- **Elements:** Continuous Lagrange finite elements on line segments (1D),
  triangles (2D), and tetrahedra (3D). The default is quadratic
  (``element_order=2``) with degree-5 quadrature; pass ``element_order=1`` to
  ``mesh()`` for linear elements.
- **Boundary conditions:** ``set_potential`` enforces Dirichlet values
  :math:`\phi = V_0`. Unconstrained exterior boundaries default to
  ``outer_potential`` (0 V), or satisfy the natural homogeneous Neumann condition
  :math:`\mathbf{D} \cdot \hat{\mathbf{n}} = 0` when ``outer_potential=None``.
- **Energy and charge:** Stored energy
  :math:`W = \tfrac{1}{2}\int \mathbf{E} \cdot \mathbf{D}\, d\Omega` is
  integrated directly from element gradients. Conductor charges are computed
  from the discrete finite-element reaction vector on each named Dirichlet set.

Execution, adaptivity, and acceleration
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **Adaptive refinement:** ``solve()`` runs up to ``max_refinements`` (default 2)
  local refinement passes driven by cell-level residual indicators until the
  relative error indicator meets ``adaptive_tolerance`` (default 0.05) or a
  configured goal observable converges. See the `adaptivity guide <../adaptivity.rst>`_
  for anisotropic MMG remeshing and marking rules.
- **Electrode identity.** Assign each PEC a potential using its geometry
  handle. The electrode uses the conductor name. Boundary and charge
  labels cannot reuse that name.
  The name ``outer`` is reserved for the implicit outer boundary.
  Charge assigned to a dielectric handle moves with it and is removed on
  deletion. Use a shape for a charge fixed in space. The reported
  ``charge_imbalance`` adds electrode reactions and integrated volume charge.
- **CPU and GPU backends.** ``backend="auto"`` keeps small systems on CPU and
  checks accelerator availability and memory for larger sparse systems.
  Use ``backend="scipy"`` or ``backend="pardiso"`` for a specific CPU solver.
  ``backend="cuda-resident"`` requires cuDSS. The solver checks each
  right-hand side before recovering fields. See
  `CPU and GPU acceleration <../acceleration.md>`_.

Outputs, visualization, and persistence
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``ElectrostaticResult`` exposes:

- ``potential`` — nodal potential array (V) and ``potential_coefficients`` (full
  FE coefficient vector).
- ``electric_field`` / ``displacement_field`` — recovered nodal arrays (V/m, C/m²).
- ``element_electric_field`` / ``element_displacement_field`` — cell-centre
  field arrays (V/m, C/m²).
- ``energy`` — electrostatic energy (J/m² in 1D, J/m in 2D, J in 3D).
- ``conductor_charges`` — mapping of electrode names to charge; query a single
  name with ``result.conductor_charge(name)``.
- ``residual_norm`` and ``solve_info`` — algebraic residual and adaptive history.

**Interactive viewer (``show()``):** Opens the shared Qt viewer in all
dimensions. Select **E** or **D** for signed cell-centre arrows coloured by
magnitude, or **potential** for a 1D curve, 2D voltage map, or three orthogonal
3D slices. Toggle **Material** to show regions and prescribed electrode voltages,
and **Mesh** to overlay the finite-element grid. In 3D, ``result.plot(component="E").show()``
opens a standalone PyVista window.

**Persistence:** ``result.save(path)`` writes an atomic ``fem-results`` HDF5
archive (schema ``2.0``). Reopen saved results with ``fem.load(path)`` or from
the command line with ``fem view path.h5``.

More examples
-------------

2D anisotropic dielectric with an embedded electrode
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This 2D model embeds a circular PEC electrode held at 100 V inside an
anisotropic rectangular substrate whose off-diagonal permittivity couples the
:math:`x` and :math:`y` fields, and stops adaptive refinement once the electrode
charge stabilizes within 1%:

.. code-block:: python

    import fem

    substrate = fem.Material(
        name="anisotropic substrate",
        epsilon=((9.0, 0.4), (0.4, 6.0)),
    )
    solver = fem.ElectrostaticSolver(
        dim=2, x_range=(0.0, 0.02), y_range=(0.0, 0.01), outer_potential=0.0,
    )
    solver.add_rectangle(
        x_range=(0.006, 0.014), y_range=(0.002, 0.008),
        name="high_dk_substrate", material=substrate,
    )
    electrode = solver.add_circle(
        center=(0.01, 0.005), radius=0.001, material=fem.materials.PEC, name="electrode",
    )
    solver.set_potential(geometry=electrode, potential=100.0)

    solver.mesh(max_element_size=0.0005)
    solver.configure_goal_convergence(
        lambda case: case.conductor_charge("electrode"), relative_tolerance=0.01,
    )
    result = solver.solve(max_refinements=2, backend="auto")

    print(f"nodes={len(result.coordinates)}, triangles={len(result.elements)}")
    print(f"electrode charge = {result.conductor_charge('electrode'):.6e} C/m")
    result.show()

``add_circle(..., material=fem.materials.PEC)`` removes the interior of the
conductor from the mesh and returns a handle that ``set_potential`` binds to
100 V. Because ``material_aware=True`` and ``boundary_refinement=0.5`` are on by
default, the mesher automatically refines inside the high-permittivity block and
around the circular electrode perimeter.

3D parallel-plate capacitor
~~~~~~~~~~~~~~~~~~~~~~~~~~~

In 3D, exterior faces are named ``x-``, ``x+``, ``y-``, ``y+``, ``z-``, and
``z+``. Leaving the four side walls unconstrained (``outer_potential=None``)
enforces zero normal displacement and reproduces the exact uniform-field
capacitor across a dielectric slab of :math:`\varepsilon_r = 4`:

.. code-block:: python

    import fem

    solver = fem.ElectrostaticSolver(
        dim=3, x_range=0.006, y_range=0.008, z_range=0.004,
        background_material=fem.Material(name="dielectric", epsilon=4.0),
        outer_potential=None,
    )
    solver.set_potential(geometry="z-", potential=0.0, name="ground")
    solver.set_potential(geometry="z+", potential=3.0, name="drive")
    solver.mesh(max_element_size=0.0015)
    result = solver.solve(max_refinements=2, backend="auto")

    print(f"charge = {result.conductor_charge('drive'):.6e} C")
    print(f"energy = {result.energy:.6e} J")
    result.show()

For embedded 3D conductors, add a solid PEC shape with ``add_box``,
``add_sphere``, or ``add_geometry`` and pass its handle to ``set_potential``.

Additional runnable scripts live in the
`electrostatics example index <../../examples/electrostatics/README.rst>`_, and
analytical capacitor and Poisson convergence checks are documented in the
`benchmark guide <../../benchmarks/README.md>`_.
