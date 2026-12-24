Plane-Wave Scattering Solver
============================

.. contents:: On this page
   :local:
   :depth: 2

Overview
--------

``fem.ScatteringSolver2D`` and ``fem.ScatteringSolver3D`` compute the scattered
and total electromagnetic fields and bistatic radar cross section (RCS) of
bounded targets illuminated by a single time-harmonic plane wave in vacuum.
Both solvers enclose the target in a vacuum box surrounded by a Cartesian
perfectly matched layer (PML) and integrate equivalent currents on a closed
near-to-far-field (NF2FF) Huygens surface.

- ``ScatteringSolver2D`` models infinite :math:`z`-invariant targets in the
  :math:`x\text{–}y` plane for TE (:math:`H_z`) or TM (:math:`E_z`) incidence,
  returning bistatic scattering width in metres.
- ``ScatteringSolver3D`` models arbitrary bounded 3D targets with full-vector
  tetrahedral edge elements, returning bistatic radar cross section in m²,
  volume :math:`\mathbf{E}` and :math:`\mathbf{H}` fields, conductor surface
  currents, and ParaView VTK exports.

All lengths are in metres, frequencies in hertz, and constitutive parameters are
relative. Phasors use :math:`\exp(+i\omega t)` and the incident plane wave has
spatial phase :math:`\exp(-i k_0 \hat{\mathbf{d}} \cdot \mathbf{x})` with phase
origin at the coordinate origin.

First example
-------------

This 2D example illuminates a 20 mm radius dielectric cylinder
(:math:`\varepsilon_r = 2.25`) at 3 GHz with a TE plane wave travelling along
:math:`+x`, computes backscatter and forward scattering width, and opens the
viewer:

.. code-block:: python

    import fem

    solver = fem.ScatteringSolver2D(
        frequency=3e9, x_range=(-0.163, 0.163), y_range=(-0.163, 0.163),
        polarization="TE", direction=(1, 0),
    )
    rod = fem.shapes.Circle(center=(0, 0), radius=0.02)
    solver.add_geometry(shape=rod, material=fem.Material(name="dielectric", epsilon=2.25))
    solver.add_pml(thickness="auto")
    solver.add_nf2ff(distance="auto")

    solver.mesh("Fine")
    result = solver.solve(max_refinements=3, backend="auto")

    rcs = result.radar_cross_section([[-1, 0], [1, 0]])
    print(f"backscatter = {rcs[0]:.5g} m, forward = {rcs[1]:.5g} m")

    result.save("cylinder.h5")
    result.show()

Step-by-step walkthrough
~~~~~~~~~~~~~~~~~~~~~~~~

1. **Create the solver:** ``ScatteringSolver2D(frequency=3e9, x_range=(-0.163, 0.163), y_range=(-0.163, 0.163), polarization="TE", direction=(1, 0))``
   defines the computational box (which includes the outer PML), the operating
   frequency, TE (:math:`H_z`) polarization, and the incident wave direction.
2. **Add the scatterer:** ``add_geometry(shape=rod, material=...)`` places the
   dielectric cylinder inside the vacuum physical box.
3. **Configure PML and NF2FF:** ``add_pml(thickness="auto")`` allocates one
   third of a free-space wavelength per exterior face (five layers by default);
   ``add_nf2ff(distance="auto")`` places a closed vacuum contour around the
   cylinder inside the PML interface. Both automatic settings also apply if
   omitted.
4. **Mesh and solve:** ``mesh("Fine")`` generates quadratic triangles sized to
   the shorter wavelength inside the dielectric; ``solve(max_refinements=3, backend="auto")``
   refines the physical mesh by local residual and then checks RCS convergence
   against a finer PML shell.
5. **Evaluate RCS, save, and visualize:** ``radar_cross_section([[-1, 0], [1, 0]])``
   integrates the NF2FF contour for backscatter (:math:`-\hat{\mathbf{d}}`) and
   forward scattering (:math:`+\hat{\mathbf{d}}`). ``save(...)`` writes an HDF5
   archive and ``show()`` opens the interactive field and polar-RCS viewer.

Workflow
--------

Every scattering simulation follows five stages:

1. **Construct** ``fem.ScatteringSolver2D`` or ``fem.ScatteringSolver3D`` with
   frequency, domain box bounds, incident direction, and polarization.
2. **Build the target** with ``add_geometry``, optional ``add_mesh_refinement``,
   and optional explicit ``add_pml`` and ``add_nf2ff`` settings.
3. **Discretize** with ``mesh("Normal")`` (or another preset / explicit size),
   or let ``solve()`` build the mesh automatically.
4. **Solve** with ``solve(...)`` (optionally after ``configure_adaptivity`` or
   ``configure_goal_convergence``).
5. **Post-process** via ``radar_cross_section(...)``, ``plot(...)``,
   ``export_vtk(...)`` (3D), ``save(...)``, and ``show()``.

Geometry edits invalidate ``mesh_data`` and ``result``; remeshing invalidates
``result``. ``solve()`` never saves files or opens windows automatically.

Key API
-------

.. list-table:: Important solver and result API
   :header-rows: 1
   :widths: 24 38 38

   * - Function / Method
     - Arguments and defaults
     - Usage
   * - ``ScatteringSolver2D``
     - ``frequency``, ``x_range``, ``y_range``, ``polarization='TM'``,
       ``direction=(1, 0)``, ``pml_thickness=None``, ``pml_layers=5``
     - Create a 2D plane-wave scattering solver (``'TE'`` solves :math:`H_z`;
       ``'TM'`` solves :math:`E_z`). Box bounds include the exterior PML.
   * - ``ScatteringSolver3D``
     - ``frequency``, ``x_range``, ``y_range``, ``z_range``,
       ``direction=(1, 0, 0)``, ``electric_vector=(0, 1, 0)``,
       ``pml_thickness=None``, ``pml_layers=5``
     - Create a 3D full-vector scattering solver with linear incident
       polarization ``electric_vector`` perpendicular to ``direction``.
   * - ``add_geometry``
     - ``shape``, ``material``
     - Add a bounded scatterer inside the physical box with isotropic
       ``Material``, ``PEC``, ``SurfaceImpedance``, or ``GoodConductor``. Later
       objects take precedence in overlaps.
   * - ``add_mesh_refinement``
     - ``shape``, ``max_element_size``
     - Force a smaller element size inside a rectangle/circle (2D) or
       box/sphere (3D).
   * - ``add_pml``
     - ``thickness='auto'``, ``order=3``, ``sigma_max=5.0``, ``direction='all'``
     - Configure exterior polynomial PML profiles. Omitting ``add_pml`` uses
       automatic one-third-wavelength PML on all faces.
   * - ``add_nf2ff``
     - ``distance='auto'``, ``x_range=None``, ``y_range=None``, ``z_range=None``
     - Place the closed vacuum Huygens surface by inset from the PML or by
       explicit axis ranges. Omitting ``add_nf2ff`` places it automatically.
   * - ``mesh``
     - ``preset=None``, ``max_element_size=None``, ``wavelength_elements=None``,
       ``element_order=2``, ``geometry_order=2``, ``quadrature_order=5``, ``geometry_tolerance=None``,
       ``resolve_skin_depth=False``
     - Build the conforming triangular (2D) or tetrahedral (3D) mesh.
   * - ``solve``
     - ``backend='auto'``, ``max_refinements=8``, ``adaptive_tolerance=0.02``,
       ``max_elements=None``, ``max_dofs=None``, ``pml_tolerance=None``,
       ``pml_observable=None``, ``max_pml_refinements=3``
     - Solve the scattered field with physical adaptive refinement and PML
       layer-doubling checks; returns ``ScatteringResult``.
   * - ``result.radar_cross_section``
     - ``directions``
     - Return bistatic scattering width (m, 2D) or area (m², 3D) for Cartesian
       observation direction rows (negative incident direction = backscatter).
   * - ``result.plot``
     - ``component=None``, ``quantity='real'``
     - Plot incident/total/scattered fields, ``'RCS'``, or ``'Surface current'``
       (3D). Returns a Matplotlib figure (2D planar/RCS) or PyVista plotter
       (3D / full vector views).
   * - ``result.export_vtk`` / ``result.save`` / ``result.show``
     - ``path`` / ``path`` / ``block=True``
     - Export ParaView ``.vtm`` multiblock datasets (3D), save HDF5 (reloadable
       with ``fem.load``), or open the interactive viewer.

For complete signatures, adaptivity controls (``configure_adaptivity``,
``configure_goal_convergence``), and VTK helpers, see the
`scattering API reference <../api/scattering.rst>`_ and
`materials and shapes <../materials_and_shapes.rst>`_.

Execution, formulation, and outputs
-----------------------------------

Mathematical formulation and discretization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The total field splits into a known vacuum plane wave and an unknown scattered
field, :math:`\mathbf{E} = \mathbf{E}_{\text{inc}} + \mathbf{E}_{\text{scat}}`,
with unit incident amplitude (1 V/m for 2D TM and 3D; 1 A/m for 2D TE).

- **2D scalar Helmholtz (TE / TM):** Solves for :math:`H_z` (TE) or :math:`E_z`
  (TM) on quadratic triangles (``element_order=2``, degree-5 quadrature) and
  recovers the transverse vector field at triangle centres.
- **3D vector curl-curl:** Solves

  .. math::

     \nabla \times \left(\mu_r^{-1} \nabla \times \mathbf{E}_{\text{scat}}\right)
     - k_0^2 \varepsilon_r \mathbf{E}_{\text{scat}}
     = \text{material / surface contrast source}

  on second-order Nédélec tetrahedra (``element_order=2``, degree-5 quadrature;
  pass ``element_order=1`` to ``mesh()`` for first order). Total
  :math:`\mathbf{H}` is recovered from the curl of total :math:`\mathbf{E}`
  using each cell's permeability.
- **Materials and boundaries:** Bulk regions accept passive isotropic
  ``Material(epsilon=..., mu=...)`` and retain interior fields. ``PEC``,
  ``SurfaceImpedance``, and ``GoodConductor`` (e.g. ``materials.copper``) mesh
  only the exterior and enforce Dirichlet or Leontovich surface-impedance
  conditions directly on the target surface. All objects must fit inside the
  physical box with a vacuum margin.
- **PML and NF2FF:** Each exterior face defaults to five stretched layers
  spanning :math:`\lambda_0 / 3` with zero scattered field on the outer wall.
  ``add_nf2ff(distance="auto")`` places each Huygens face :math:`0.3\lambda_0`
  inside the PML interface (capped at half the clearance to the target); the
  resolved box is stored in ``mesh_data.info["nf2ff_bounds"]``.
  ``radar_cross_section(directions)`` integrates equivalent currents on the
  NF2FF surface to evaluate :math:`\lim_{r\to\infty} 2\pi r |u_s/u_i|^2` (2D,
  metres) or :math:`\lim_{r\to\infty} 4\pi r^2 |\mathbf{E}_s|^2/|\mathbf{E}_i|^2`
  (3D, m²).

Execution, adaptivity, and acceleration
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **Two-stage adaptive loop:** ``solve(max_refinements=8, adaptive_tolerance=0.02)``
  first refines physical cells with the largest volume, interface-jump, and
  boundary residuals (or until a ``configure_goal_convergence`` observable
  stabilizes). Once the physical residual meets tolerance, it doubles the PML
  layer count on the same physical mesh and checks relative RCS change against
  ``pml_tolerance`` (up to ``max_pml_refinements=3`` doublings). Both stages
  count toward ``max_refinements``; inspect ``result.solve_info`` for the
  residual history and stopping reason.
- **Initial sizing:** Default ``Normal`` targets 8 quadratic elements per local
  wavelength in 2D and 5 in 3D, with material-based sizing inside dielectrics.
  Pass ``resolve_skin_depth=True`` to ``mesh()`` for bulk lossy conductors. See
  the `adaptivity guide <../adaptivity.rst>`_.
- **CPU and GPU backends.** ``backend="auto"`` keeps small systems on CPU and
  checks accelerator availability and memory for larger sparse systems.
  Use ``backend="scipy"`` or ``backend="pardiso"`` for a specific CPU solver.
  ``backend="cuda-resident"`` requires cuDSS. The solver checks each
  right-hand side before recovering fields. See
  `CPU and GPU acceleration <../acceleration.md>`_.

Outputs, visualization, and persistence
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **2D arrays:** Complex nodal arrays ``incident``, ``scattered``, and ``total``
  (for :math:`H_z` or :math:`E_z`), plus triangle-centre transverse arrays
  ``incident_transverse``, ``scattered_transverse``, and ``total_transverse``.
- **3D arrays:** Complex cell-centre arrays ``incident``, ``scattered``, and
  ``total`` for :math:`\mathbf{E}` (V/m) and ``incident_h``, ``scattered_h``,
  and ``total_h`` for :math:`\mathbf{H}` (A/m), each of shape ``(tetrahedra, 3)``.
- **Interactive viewer (``show()``):** Opens on **Total E** with **Mesh** and
  **Material** overlays enabled. Switch between Incident, Scattered, and Total
  **E** or **H**, **Surface current** (3D PEC/SIBC targets), or **RCS** (2D
  polar width / 3D radial surface). Click **Animate phase** or set **Phase**
  (degrees) to step any field or surface current through :math:`\exp(+i\omega t)`
  with fixed scales. The RCS view computes samples in the background and
  keeps a separate camera from the field view.
- **RCS overlays:** **Show structure** centres and uniformly scales the target
  on the 2D polar plot or inside the translucent 3D surface. **Incident wave**
  draws an arrow pointing towards the target along the plane wave's propagation
  direction. Both overlays start enabled and can be toggled independently,
  including after reopening an HDF5 result. The overlays leave the scattering
  samples unchanged. The radial scale measures scattering width in metres
  (2D) or radar cross section in square metres (3D).
- **ParaView export (3D):** ``result.export_vtk("outputs/sphere.vtm")`` writes
  a VTM multiblock collection with the ``vtk`` or ``viewer`` extra.
  It contains volume :math:`\mathbf{E}` and
  :math:`\mathbf{H}` vectors (real, imaginary, and magnitude), the radial RCS
  block (with ``direction`` vectors), and per-corner ``surface_current`` vectors
  on conductors. Keep the accompanying dataset directory alongside the ``.vtm``
  file.
- **Persistence:** ``result.save(path)`` writes an atomic ``fem-results`` HDF5
  archive containing the mesh, fields, and equivalent NF2FF sources.
  ``fem.load(path)`` restores full visualization and allows querying
  ``radar_cross_section(...)`` at new observation directions without re-solving.

More examples
-------------

3D copper sphere with SIBC and ParaView export
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This 3D example computes plane-wave scattering from a 15 mm radius copper
sphere at 3 GHz using the frequency-dependent copper SIBC. It evaluates
monostatic backscatter and exports ParaView VTK datasets. The automatic
backend considers cuDSS for large sparse systems. Install the ``vtk``
extra for ParaView export.

.. code-block:: python

    import fem

    solver = fem.ScatteringSolver3D(
        frequency=3e9,
        x_range=(-0.093, 0.093), y_range=(-0.093, 0.093), z_range=(-0.093, 0.093),
        direction=(1, 0, 0), electric_vector=(0, 1, 0),
    )
    sphere = fem.shapes.Sphere(center=(0, 0, 0), radius=0.015)
    solver.add_geometry(shape=sphere, material=fem.materials.copper)

    solver.mesh("Normal")
    result = solver.solve(max_refinements=2, backend="auto")

    print(f"monostatic RCS = {result.radar_cross_section([[-1, 0, 0]])[0]:.5g} m^2")
    result.save("sphere.h5")
    result.export_vtk("outputs/sphere.vtm")
    result.show()

In the viewer, select **Total H** to inspect the magnetic field, **Surface
current** for the conductor current on the sphere, or **RCS** for the 3D
bistatic scattering surface.

Goal-driven RCS convergence in 2D
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To stop physical mesh refinement once backscatter converges within 1% across
successive meshes (before running the automatic PML layer-doubling check), pair
``configure_goal_convergence`` with ``radar_cross_section``:

.. code-block:: python

    import fem

    solver = fem.ScatteringSolver2D(
        frequency=3e9, x_range=(-0.163, 0.163), y_range=(-0.163, 0.163),
        polarization="TM", direction=(1, 0),
    )
    solver.add_geometry(
        shape=fem.shapes.Circle(center=(0, 0), radius=0.02),
        material=fem.Material(name="dielectric", epsilon=2.25),
    )
    solver.add_mesh_refinement(
        shape=fem.shapes.Circle(center=(0, 0), radius=0.03),
        max_element_size=0.008,
    )
    solver.mesh("Fine")
    solver.configure_goal_convergence(
        lambda case: case.radar_cross_section([[-1, 0]]),
        relative_tolerance=0.01,
    )
    result = solver.solve(max_refinements=4, backend="auto")
    print("stop reason:", result.solve_info["adaptive_history"][-1]["status"])
    print("TM backscatter width:", result.radar_cross_section([[-1, 0]])[0], "m")

More runnable scattering scripts and post-processors live in the
`scattering example index <../../examples/scattering/README.rst>`_, and Mie and
PML convergence benchmarks are documented in the
`benchmark guide <../../benchmarks/README.md>`_.
