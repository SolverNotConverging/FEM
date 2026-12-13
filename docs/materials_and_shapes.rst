Materials and shapes
====================

Define reusable materials and shapes with ``fem.Material``, ``fem.materials``
and ``fem.shapes``. Assign each shape a material through ``add_geometry()``
or use a shortcut such as ``add_rectangle()`` where available. This
waveguide example places a lossy dielectric core and a copper strip.

.. code-block:: python

   import fem

   solver = fem.ModeSolver2D(frequency=10e9, x_range=(-5e-3, 5e-3), y_range=(-3e-3, 3e-3))
   substrate = fem.Material(
       name="microwave substrate",
       epsilon=3.55 * (1.0 - 0.0027j),
       mu=1.0,
   )
   core = fem.shapes.RoundedRectangle(
       bounds=((-1e-3, 1e-3), (-0.5e-3, 0.5e-3)),
       radius=0.1e-3,
   )

   strip = fem.shapes.Rectangle(bounds=((-0.5e-3, 0.5e-3), (0.6e-3, 0.7e-3)))
   solver.add_geometry(shape=core, material=substrate, name="core")
   solver.add_geometry(shape=strip, material=fem.materials.copper, name="strip")

Material values
---------------

``Material`` stores relative permittivity (``epsilon``) and permeability
(``mu``). Use a scalar for an isotropic material, a sequence for a diagonal
tensor, or a square array for a full tensor. The permitted forms depend on
the solver. See the `solver family table <conventions.md#solver-families>`_.
With the ``exp(+i*omega*t)`` convention, passive bulk materials have
nonpositive imaginary constitutive values.

``materials.vacuum`` and ``materials.air`` are lossless bulk presets.
``materials.PEC`` and ``materials.PMC`` are ideal boundary assignments. Metal
presets including ``materials.copper``, ``materials.aluminium``,
``materials.gold``, and ``materials.silver`` are frequency-dependent
surface-impedance models. Assign them to conductor geometry in 2D waveguide,
scattering and antenna models.

Geometry values
---------------

All geometry coordinates are in metres. The available primitives are
``Interval``, ``Rectangle``, ``RoundedRectangle``, ``Circle``, ``Annulus``,
``Ellipse``, ``Polygon``, ``Box``, ``Sphere``, ``Cylinder``, ``Ellipsoid``, and
``Extrusion``. ``Union``, ``Intersection``, and ``Difference``
compose shapes. ``translated()`` and ``rotated()`` return transformed immutable
shapes. A solver checks dimensions and backend capabilities when geometry is
assigned.

For antenna conductors, ``Sheet(shape=profile, axis="z", position=0.0)`` places
a zero-thickness 2D profile in 3D. Transform or combine the profile before
placement. The `antenna guide <solvers/antenna.rst>`_ describes how to apply
the same impedance material to a sheet or a solid.

In electrostatic, waveguide and periodic models, ``add_geometry()`` returns a
handle with ``name``, ``shape``, ``material``, and ``clip``. Pass the
handle to ``set_material()``, ``set_shape()``, or ``remove()`` using the
``geometry`` keyword. These edits invalidate the current mesh and result.
In scattering and antenna models, ``add_geometry()`` takes a shape and
material and adds the region directly.

Errors and result metadata
--------------------------

Applications may catch ``FEMError`` across solver families. Its public
subclasses distinguish configuration, geometry, backend capability, meshing,
solving, missing results, and persistence failures. ``MeshSnapshot`` is
the common read-only mesh view stored on completed FEM results.

See the `API reference <api/common.rst>`_ for supported constructors and
units. Solver-specific capabilities are documented in each solver guide.

Numeric controls and diagnostics
--------------------------------

Use Python or NumPy numbers for scalar controls. Counts also accept integral
floats. On completed results, inspect ``mesh_data`` for coordinates and
connectivity and ``solve_info`` for available diagnostics. See the
`adaptivity API <api/adaptivity.rst>`_ for the adaptive history fields.
