FEM Electrostatic Solver
========================

.. contents:: On this page
   :local:
   :depth: 2

First example
-------------

After ``pip install -e .`` (see `getting started <../getting_started.md>`_), run from
the repository root::

    python examples/electrostatics/1d_parallel_plate_capacitor.py

The default field basis is quadratic on line segments, triangles and tetrahedra.
Use ``mesh(element_order=1)`` to select linear elements. The solver integrates
energy from the element gradients. Results expose potential and recovered
fields at mesh vertices and the full finite-element ``potential_coefficients``.

The script prints node count and electrostatic energy, then opens the field and potential viewer.

A Matplotlib GUI backend is needed to display the figures.
For numerical runs without windows, omit ``show()`` or the plotting call;
FEM results also offer ``plot()`` for static figures.

Open the `first example <../../examples/electrostatics/1d_parallel_plate_capacitor.py>`_ to change
geometry and controls. The `example index <../../examples/electrostatics/README.rst>`_
provides a learning order and more physical problems. Scripts run from any working directory once FEM is installed.

Scripts that save results write to ``examples/electrostatics/outputs/<example>/``.

Working with the solver
-----------------------

Compare the solver with analytical capacitor and Poisson solutions using::

    python benchmarks/analytical/parallel_plate_electrostatics.py --check

The `benchmark guide <../../benchmarks/README.md>`_ explains capacitance
units, the no-fringing boundary conditions, and interpolation-error convergence.

1. Construct the solver with keyword arguments and physical lengths in metres.
2. Add geometry, material properties, and boundary or excitation conditions.
3. Optionally call ``mesh(...)`` to specify an initial mesh size or element order.
4. Call ``solve(...)`` to generate the mesh automatically and adapt it. Set ``max_refinements=0`` for a fixed mesh.
5. Inspect diagnostics, then call ``show()``, ``plot()``, or ``save(path)`` explicitly.


Workflow
--------

.. code-block:: python

    import fem

    solver = fem.ElectrostaticSolver(dim=1, x_range=.01, outer_potential=None)
    solver.set_potential(geometry="left", potential=0., name="ground")
    solver.set_potential(geometry="right", potential=1., name="signal")
    solver.mesh(max_element_size=.0005)
    result = solver.solve(max_refinements=2)
    result.save("electrostatics.h5")
    loaded = fem.load("electrostatics.h5")
    print(loaded.conductor_charge("signal"))
    loaded.show()

``solve()`` automatically meshes when needed and never saves or opens a window.
The adaptive defaults are two refinements and a relative tolerance of 0.05.
The example allows two adaptive refinements. Geometry edits invalidate
``mesh_data`` and ``result``; an automatic rebuild reuses explicit mesh settings.

In all dimensions, ``show()`` opens the shared Qt result viewer. Select **E** for electric-field
arrows in V/m or **D** for displacement-field arrows in C/m². The arrows show
signed cell values at element centres and use magnitude for colour. Select
**potential** for the voltage along a 1D interval or a signed voltage map in 2D.
**Material** shows the regions and lists the voltages prescribed on boundaries and electrodes.
On a voltage map, region outlines preserve the voltage colours. **Mesh** overlays
the elements independently.
Relative epsilon may be scalar, diagonal, or symmetric positive-definite.

Three-dimensional capacitor
---------------------------

The two z faces of this dielectric slab are electrodes. The four remaining
faces have zero normal displacement, giving the parallel-plate solution::

    import fem

    solver = fem.ElectrostaticSolver(dim=3, x_range=.006, y_range=.008, z_range=.004,
                                     background_material=fem.Material(epsilon=4.),
                                     outer_potential=None)
    solver.set_potential(geometry="z-", potential=0., name="ground")
    solver.set_potential(geometry="z+", potential=3., name="drive")
    solver.mesh(max_element_size=.0015)
    result = solver.solve(max_refinements=2)
    print(result.conductor_charge("drive"), result.energy)  # coulombs, joules
    result.show()

Use ``x-``, ``x+``, ``y-``, ``y+``, ``z-`` and ``z+`` for named faces.
Solid dielectric, charge and electrode regions use the same CAD geometry as
the tetrahedral mesh. For an embedded conductor, pass a PEC geometry handle
to ``set_potential``.

In the 3D viewer, select ``E`` for electric-field arrows in V/m or ``D`` for
electric displacement in C/m². Each arrow uses its tetrahedron's field and
is coloured by magnitude. Select **potential** to see the voltage on three
orthogonal slices. **Mesh** and **Material** work with all three field views.
To open an individual 3D plot, use ``result.plot(component="E").show()``.

Persistence and API
-------------------

Results use the ``fem-results`` HDF5 envelope, schema ``1.0``. Old archives
are rejected. Loading supports inspection, plotting, and saving, not solver
restart or Python callback restoration. Mode indices are zero-based.

See the `API reference <../api/electrostatics.rst>`_ for supported configuration,
results, units, defaults, and exceptions. Run bundled examples from the repository
root with ``python examples/electrostatics/<example>.py``.

See the `family example index <../../examples/electrostatics/README.rst>`_
for learning order, output locations, and viewer requirements.

CUDA acceleration
-----------------

``backend="auto"`` (the default) selects GPU when CuPy, an NVIDIA device and
cuDSS are available, otherwise SciPy CPU; ``backend="gpu"`` requires the GPU.
Assembly, meshing and adaptive refinement stay on the CPU. See
`acceleration <../acceleration.md>`_ for installation and device checks.
