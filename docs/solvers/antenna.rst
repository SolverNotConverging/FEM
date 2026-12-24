Antenna and Multiport 3D Solver
===============================

.. contents:: On this page
   :local:
   :depth: 2

Overview
--------

``fem.AntennaSolver3D`` solves the driven 3D time-harmonic curl-curl Maxwell
system for radiating antennas and multiport RF structures fed by numerical
waveguide ports, discrete lumped-gap ports, or both. It computes full multiport
S-parameters, active S-parameters under coherent multi-port excitation, terminal
voltages and currents, volume :math:`\mathbf{E}` and :math:`\mathbf{H}` fields,
conductor surface currents, and 3D far-field directivity, gain, and realized
gain.

All lengths are in metres, frequencies in hertz, impedances in ohms, drive
amplitudes in :math:`\sqrt{\text{W}}`, phases in degrees, and constitutive
parameters are relative. Phasors use :math:`\exp(+i\omega t)`.

First example
-------------

This two-port example excites the fundamental :math:`\text{TE}_{10}` mode of a
straight dielectric-filled (:math:`\varepsilon_r = 2.25`) rectangular PEC
waveguide across five frequencies from 7 to 9 GHz and prints :math:`S_{11}` and
:math:`S_{21}`:

.. code-block:: python

    import numpy as np
    import fem

    frequencies = np.linspace(7e9, 9e9, 5)
    solver = fem.AntennaSolver3D(
        frequency=frequencies[-1], domain_frequency=frequencies[0],
    )
    u, v, ends = (-0.010, 0.010), (-0.004, 0.004), (-0.015, 0.015)
    bore = fem.shapes.Box(bounds=(u, v, ends))
    housing = fem.shapes.Box(bounds=((-0.012, 0.012), (-0.006, 0.006), (-0.017, 0.017)))
    solver.add_geometry(shape=housing, material=fem.materials.PEC)
    solver.add_geometry(
        shape=bore,
        material=fem.Material(name="Dielectric", epsilon=2.25),
    )
    for name, z, drive in (("input", ends[0], 1.0), ("output", ends[1], 0.0)):
        solver.add_waveguide_port(
            name=name, axis="z", position=z,
            cross_section=fem.shapes.Rectangle(bounds=(u, v)),
            num_modes=3, mode=1, amplitude=drive,
        )

    solver.add_pml(thickness="auto")
    solver.add_nf2ff(distance="auto")
    solver.mesh("Normal")
    sweep = solver.sweep(frequencies=frequencies, max_refinements=8, backend="auto")

    for case in sweep:
        print(
            f"{case.frequency / 1e9:g} GHz   "
            f"S11={case.s_parameters[0, 0]:.4f}   S21={case.s_parameters[1, 0]:.4f}"
        )

    sweep.save("through_guide.h5")
    sweep.show()

Step-by-step walkthrough
~~~~~~~~~~~~~~~~~~~~~~~~

1. **Create the solver** using 9 GHz to size the mesh and 7 GHz to size
   the vacuum gap and six-sided exterior PML. The radiation box grows to
   enclose the geometry and ports as you add them.
2. **Build the structure** by adding the PEC housing first. The second
   ``add_geometry`` replaces metal inside the bore with
   :math:`\varepsilon_r = 2.25` dielectric. Where solids overlap, the last
   material added wins.
3. **Assign ports:** ``add_waveguide_port`` places conforming 2D modal ports on
   both flat ends of the bore (``axis="z"``), retaining three termination modes
   (``num_modes=3``) and launching mode rank 1 (``mode=1``, fundamental
   :math:`\text{TE}_{10}`) with 1 W incident at ``input`` and a passive matched
   load (``amplitude=0.0``) at ``output``.
4. **Configure PML, NF2FF, and mesh:** ``add_pml(thickness="auto")`` and
   ``add_nf2ff(distance="auto")`` configure the absorbing shell and Huygens
   box (these defaults also apply if omitted). ``mesh("Normal")`` builds
   second-order Nédélec tetrahedra.
5. **Sweep, inspect, save, and display:** ``sweep(frequencies=..., max_refinements=8, backend="auto")``
   adapts the mesh near the band centre and at the highest frequency, then
   solves all five frequencies on the shared mesh. It prints complex :math:`S_{11}` and
   :math:`S_{21}`, saves to HDF5, and opens the interactive viewer.

Workflow
--------

Every antenna or multiport simulation follows five stages:

1. **Construct** ``fem.AntennaSolver3D`` with the reference frequency.
   Optionally supply all three axis ranges to fix the outer box including the PML.
2. **Build the geometry and feeds** with ``add_geometry``, ``add_waveguide_port``,
   ``add_discrete_port``, optional ``set_excitation``, ``add_mesh_refinement``,
   ``add_pml``, and ``add_nf2ff``. Optionally call ``solve_port_modes(port=...)``
   to inspect port modes before running the full 3D solve.
3. **Discretize** with ``mesh("Normal")`` (or another preset / explicit sizing),
   or let ``solve()`` / ``sweep()`` build the mesh automatically.
4. **Solve or sweep** with ``solve(...)`` at one frequency or
   ``sweep(frequencies=...)`` across a band (optionally after
   ``configure_s_parameter_convergence``, ``configure_goal_convergence``, or
   ``configure_adaptivity``).
5. **Post-process** via ``s_parameters``, ``active_s_parameters``,
   ``far_field(directions)``, ``show_port_modes(...)``, ``plot(...)``,
   ``save(...)``, and ``show()``.

Geometry edits invalidate ``mesh_data`` and ``result``; remeshing invalidates
``result``. ``solve()`` and ``sweep()`` never save files or open windows
automatically.

Automatic radiation box
-----------------------

``fem.AntennaSolver3D(frequency=2.4e9)`` fits the box to the outermost
coordinates of all solids, including vacuum regions, and all ports. Only an
empty model uses the origin as its centre. Each side has a vacuum gap of
one quarter of the free-space wavelength followed by a PML one third of a
wavelength thick. For a sweep, set ``domain_frequency`` to the lowest frequency
in hertz to size both layers using the longest wavelength. It defaults to
``frequency``.

Set ``pml_distance`` to a positive length in metres to choose a different gap.
For example, this model uses 15 mm of vacuum and a 25 mm absorber on every side.

.. code-block:: python

    solver = fem.AntennaSolver3D(frequency=2.4e9, pml_distance=0.015)
    solver.add_pml(thickness=0.025)
    solver.add_geometry(
        shape=fem.shapes.Box(bounds=((0.08, 0.10), (-0.01, 0.01), (0, 0.001))),
        material=fem.materials.PEC,
    )
    print(solver.pml_distance, solver.physical_bounds)
    print(solver.domain_bounds, solver.nf2ff_bounds)

You can set ``add_pml`` before or after adding geometry. With automatic
ranges, it applies to all six sides and extends outwards from the vacuum gap.
The automatic near-to-far-field monitor stays inside this gap. The three
read-only bounds give ``(xmin, xmax, ymin, ymax, zmin, zmax)`` in metres for
the physical region, outer box and monitor, respectively, even before meshing.

To fix the outer bounds instead, supply ``x_range``, ``y_range`` and ``z_range``
together. These bounds include the PML. Omit ``domain_frequency`` and
``pml_distance`` in this mode. The property ``solver.pml_distance`` returns
``None`` because the clearances can differ on each side.

Key API
-------

.. list-table:: Important solver and result API
   :header-rows: 1
   :widths: 24 38 38

   * - Function / Method
     - Arguments and defaults
     - Usage
   * - ``AntennaSolver3D``
     - ``frequency``, ``x_range=None``, ``y_range=None``, ``z_range=None``,
       ``pml_thickness=None``, ``pml_layers=5``, ``domain_frequency=None``,
       ``pml_distance=None``
     - Create a driven antenna or multiport solver with an automatic box
       or three fixed ranges including the PML.
   * - ``add_geometry``
     - ``shape``, ``material``, ``face_impedances=None``
     - Add an isotropic bulk ``Material``, ``PEC``, ``SurfaceImpedance``, or
       ``GoodConductor`` (e.g. ``materials.copper``) inside the physical box.
   * - ``add_waveguide_port``
     - ``name``, ``axis``, ``position``, ``cross_section``, ``mode=1``,
       ``num_modes=None``, ``amplitude=1.0``, ``phase_deg=0.0``,
       ``polarization_axis=None``, ``microstrip=False``
     - Assign a conforming 2D numerical modal port on a flat conductor end face
       or an unshielded microstrip at the board edge.
       ``mode`` selects a one-based port channel. ``num_modes`` requests
       termination modes and may expand to complete a cluster.
   * - ``add_discrete_port``
     - ``name``, ``axis``, ``gap``, ``impedance=50.0``, ``amplitude=1.0``,
       ``phase_deg=0.0``
     - Assign a lumped-gap feed (box or cylinder spanning two conductors along
       ``axis``) with real reference impedance in ohms.
   * - ``solve_port_modes`` / ``set_excitation``
     - ``port``, ``frequency=None``, ``tracking=False``, ``reference=None``, ``selection=None`` / ``port``, ``amplitude``, ``phase_deg=0.0``
     - Inspect a waveguide port's 2D ``ModeSet`` before solving, or update a
       port's coherent incident wave (:math:`\sqrt{\text{W}}`, degrees).
   * - ``add_pml`` / ``add_nf2ff`` / ``add_mesh_refinement``
     - ``thickness='auto'``, ``order=3``, ``sigma_max=5.0``, ``direction='all'``
       / ``distance='auto'``, ``x_range=None``, ... / ``shape``,
       ``max_element_size``
     - Customize the exterior PML, the closed vacuum Huygens box, or local mesh
       refinement (box/sphere) near feeds and apertures.
   * - ``mesh``
     - ``preset=None``, ``max_element_size=None``, ``wavelength_elements=None``,
       ``cad_point_size=None``, ``element_order=2``, ``geometry_order=2``, ``quadrature_order=5``,
       ``geometry_tolerance=None``, ``resolve_skin_depth=False``
     - Generate the tetrahedral mesh. ``Normal`` targets 5 quadratic elements
       per local wavelength; port faces inherit the refined triangles.
   * - ``configure_s_parameter_convergence``
     - ``tolerance=None``, ``minimum_passes=3``, ``consecutive_checks=1``
     - Stop physical adaptation when the largest absolute change in any complex
       S-matrix entry drops below ``tolerance`` (pass ``None`` to use residual
       convergence).
   * - ``solve`` / ``sweep``
     - ``backend='auto'``, ``max_refinements=8``, ``adaptive_tolerance=None``,
       ``max_elements=None``, ``max_dofs=None``, ``pml_tolerance=None``,
       ``pml_observable=None``, ``max_pml_refinements=3`` (``sweep`` adds
       ``frequencies``, ``adaptation_frequencies=None``)
     - Factor once per frequency, solve all independent port excitations, and
       return ``AntennaResult`` or ``AntennaSweep``.
   * - ``result.far_field`` / ``result.show_port_modes``
     - ``directions`` / ``port``, ``block=True``
     - Evaluate complex far-field amplitude (V), radiation intensity (W/sr),
       directivity, gain, and realized gain; or open a port's 2D mode viewer.
   * - ``result.plot`` / ``result.save`` / ``result.show``
     - ``component='S-parameters'``, ``quantity=None``, ``phase_deg=0.0`` /
       ``path`` / ``block=True``
     - Plot S-parameters, fields, surface current, or 3D patterns; save to HDF5
       (reloadable with ``fem.load``); or open the interactive viewer.

For complete signatures, ``configure_adaptivity``, ``configure_goal_convergence``,
and ``RadiationPattern`` fields, see the
`antenna API reference <../api/antenna.rst>`_ and
`materials and shapes <../materials_and_shapes.rst>`_.

Conducting sheets and solids
----------------------------

Assign ``SurfaceImpedance`` or ``GoodConductor`` directly to a shape to
apply a surface impedance boundary condition (SIBC). A solid excludes its
interior from the field mesh. Its exposed faces, including curved surfaces,
receive the boundary condition. A zero-thickness ``Sheet`` has a separate
tangential field on each exposed side. This models an opaque conductor.
The fields can couple around a free edge. PEC uses the same geometry rules.

.. code-block:: python

    film = fem.SurfaceImpedance(impedance=0.2 + 0.1j)
    footprint = fem.shapes.Rectangle(bounds=((-0.005, 0.005), (-0.006, 0.006)))
    patch = fem.shapes.Sheet(shape=footprint, axis="z", position=0.0015)
    solver.add_geometry(shape=patch, material=film)

The profile coordinates are the two remaining axes in x, y, z order. Place a
substrate first to embed a sheet in it. A later solid replaces a sheet inside
its volume. A sheet placed on a solid metal surface has one exposed side.
For overlapping coplanar sheets the later assignment wins on the overlap.

The result metadata includes the time-averaged conductor loss in watts under
``surface_loss_w`` and totals by region under ``region_surface_losses_w``.
``bulk_loss_w`` reports electric and magnetic absorption integrated over the
physical cells at the field quadrature points. It excludes the PML.
Regions are numbered from 1 in insertion order. For the sheet above, when
added as region 1, ``result.metadata["face_impedance_losses_w"][1]`` gives
the loss on each exposed side under ``"z+"`` and ``"z-"``. The positive
side faces the half-space above the sheet.

Impedance on selected conductor faces
-------------------------------------

Use ``face_impedances`` to set the surface impedance of an exposed face while
keeping the original conductor on the other faces. For example, this plate has
a coating on its upper face and copper on its lower face. The four side
walls remain PEC.

.. code-block:: python

    plate = fem.shapes.Box(bounds=((-0.01, 0.01), (-0.005, 0.005), (0, 0.001)))
    solver.add_geometry(
        shape=plate,
        material=fem.materials.PEC,
        face_impedances={
            "z+": fem.materials.SurfaceImpedance(impedance=2 + 2j),
            "z-": fem.materials.copper,
        },
    )

For a box or a rectangular extrusion, ``x-`` and ``x+`` denote its minimum and
maximum x faces. The same rule applies to y and z. Cylinders and other
extrusions support the two z caps. Transformed solids use global face names
for faces that remain axis-aligned. Subtraction preserves exposed portions
of the original faces. Interior cut surfaces cannot be selected this way.
The base material must be PEC,
``GoodConductor`` or ``SurfaceImpedance``. A waveguide port replaces the
condition on its aperture and inherits the adjoining side walls. Every
selected face must retain some exposed area after geometry and port assignment.

For an override on the upper face of the first region, inspect
``result.metadata["face_impedance_losses_w"][1]["z+"]`` in watts and
``result.mesh_data.metadata["face_impedance_facets"][1]["z+"]`` for the
corresponding triangles. Regions are numbered from 1 in insertion order.

Execution, formulation, and outputs
-----------------------------------

Circular waveguide ports
~~~~~~~~~~~~~~~~~~~~~~~~

Add the housing first and the filling second. Use the filling's centre,
radius and end position for the port. This example previews both fundamental
polarizations without assembling the driven 3D system.

.. code-block:: python

    import fem

    solver = fem.AntennaSolver3D(frequency=8e9)
    housing = fem.shapes.Cylinder(center=(0, 0), radius=0.014, z_range=(-0.0005, 0.0205))
    bore = fem.shapes.Cylinder(center=(0, 0), radius=0.013, z_range=(0, 0.020))
    solver.add_geometry(shape=housing, material=fem.materials.PEC)
    solver.add_geometry(shape=bore, material=fem.materials.vacuum)
    solver.add_waveguide_port(
        name="Input", axis="z", position=0.0, num_modes=2,
        cross_section=fem.shapes.Circle(center=bore.center, radius=bore.radius),
    )
    solver.mesh(max_element_size=0.010, element_order=1)
    modes = solver.solve_port_modes(port="Input")
    print(modes.neff)

The preview uses the selected port's conforming mesh and checks its conducting
rim. It also accepts a flush opening between the filling and exterior vacuum.
In this case ``modes.metadata["port_has_backing"]`` is false. A driven solve
requires conducting backing at each conventional guide port and a propagating launch
mode. A below-cutoff preview still returns evanescent modes.

Unshielded microstrip ports
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use ``microstrip=True`` with a rectangular window at the end of a substrate.
The ground must span one complete edge of the window. Keep the strip inside
the aperture and leave background air behind the board. Both conducting
sheets and finite-thickness conductors work. For the board in
``examples/antenna/microstrip_patch.py``, the ground is at z = 0 and the
3 mm strip lies on 1.6 mm of FR-4.

.. code-block:: python

    solver.add_waveguide_port(
        name="microstrip", axis="x", position=-0.029, microstrip=True,
        cross_section=fem.shapes.Rectangle(bounds=((-0.0225, 0.0225), (0, 0.020))),
        mode=1, num_modes=3,
    )

The 2D mode solve inherits the strip and ground materials. Its three open
edges use a magnetic boundary approximation. The mesh refines around the
strip independently of the width of the air window. Check the fundamental
field near the line and compare its effective index and the driven reflection
as you enlarge the window. Higher modes can depend strongly on its size.

The 3D model has no enclosing metal or backing plate. The solver separates
the two traces of the window, applies the modal condition on the board side
and uses a first-order vacuum absorbing condition on the exterior trace.
``modes.metadata["port_microstrip"]`` distinguishes this driveable port from
a flush guide preview. In a power balance, include
``result.metadata["port_rear_power_w"]`` separately from radiated power
and material losses.

Mathematical formulation, ports, and far fields
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``AntennaSolver3D`` solves the driven vector Helmholtz equation on 20-function
second-order Nédélec tetrahedra (two tangential DOFs per edge and two per face,
degree-5 quadrature; pass ``element_order=1`` to ``mesh()`` for first order):

.. math::

   \nabla \times \left(\mu_r^{-1} \nabla \times \mathbf{E}\right)
   - k_0^2 \varepsilon_r \mathbf{E} = -i \omega \mu_0 \mathbf{J}_{\text{port}} .

- **Numerical waveguide ports:** Each wave port runs the 2D full-vector
  waveguide eigensolver on its conforming triangular aperture face (inheriting
  adjoining dielectric tags and PEC/SIBC wall conditions) and enforces a
  multimode Dirichlet-to-Neumann port boundary condition. Port ranks start at 1
  (propagating modes ordered by decreasing :math:`\operatorname{Re}(n_{\text{eff}})`,
  followed by evanescent modes by increasing attenuation); Python ``ModeSet``
  indexing starts at 0. Increase ``num_modes`` to capture evanescent higher-order
  modes near discontinuities.
- A degenerate fundamental pair uses power-normalized channels along the
  two transverse Cartesian axes. For a z port, ``polarization_axis=(0, 1)``
  selects y for the first channel. Opposite faces use the same convention.
  Higher modes use longitudinal fields and their gradients when these resolve
  the basis. Check ``modes.metadata["channel_methods"]`` for unresolved pairs.
  ``modes.channel_fields(1)`` returns the launch fields at the reference plane.
  ``modes[0]`` retains the native eigenfield and propagation constant. The
  boundary operator uses all retained propagation constants individually.
- **Discrete gap feeds:** A box or cylinder of vacuum or bulk material whose
  two end faces normal to ``axis`` fully contact conductors. Terminal voltage is
  the area-averaged line integral of :math:`\mathbf{E}` along the positive axis
  with a uniform reciprocal current distribution; accepted power is
  :math:`\tfrac{1}{2}\operatorname{Re}(V I^*)`. Keep the gap small compared to
  the local wavelength. Waveguide and discrete ports may be combined freely in
  the same model.
- **S-parameters and coherent drive:** Each solve factors the matrix once and
  computes one unit-drive column per port. ``result.channels`` lists the
  ``(port, mode)`` order of ``result.s_parameters`` (rows receive, columns
  launch), while ``result.modal_s_parameters[(port, mode)]`` exposes outgoing
  rows for every retained propagating mode. Combined fields use the complex
  incident vector :math:`\mathbf{a}`; ``result.active_s_parameters`` gives
  :math:`(S\mathbf{a})_i / a_i` (NaN at undriven ports, whose outgoing wave
  remains in ``result.outgoing``).
- **PML and NF2FF far fields** use a polynomial Cartesian absorber with five
  layers and a PEC outer wall by default. A closed vacuum Huygens box sits
  :math:`0.3\lambda_0` inside each PML face at the reference ``frequency``,
  capped at half the clearance to the model. The solver records the box in
  ``mesh_data.info["nf2ff_bounds"]`` and samples :math:`\hat{\mathbf{n}} \times \mathbf{H}`
  and :math:`-\hat{\mathbf{n}} \times \mathbf{E}`. ``result.far_field(directions)``
  returns the complex coefficient of :math:`\exp(-ik_0 r)/r` (V), intensity
  :math:`U` (W/sr), directivity (:math:`4\pi U / P_{\text{rad}}`), gain
  (:math:`4\pi U / P_{\text{acc}}`), and realized gain
  (:math:`4\pi U / P_{\text{inc}}`). Comparing integrated radiated power against
  accepted power gives an independent energy-conservation check on lossless
  antennas.

Execution, adaptivity, sweeps, and acceleration
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **Adaptive refinement:** ``solve()`` and ``sweep()`` allow up to
  ``max_refinements=8`` updates. By default, physical convergence uses the
  normalized Maxwell residual across all independent port excitations with a
  tolerance of 0.02. Call ``configure_s_parameter_convergence(tolerance=...)``
  to stop on the maximum complex S-matrix change between passes instead. For an
  excited PML, a second stage doubles shell layers on the converged physical
  mesh and checks S-matrix (or ``pml_observable``) stability.
- **Frequency sweeps:** ``sweep(frequencies=...)`` sizes the mesh for the
  highest frequency, adapts near the band centre when the budget allows, then
  adapts at the highest frequency. It evaluates every frequency on the final shared mesh while
  recomputing port modes and frequency-dependent surface impedances at each
  frequency. For wide sweeps, verify PML thickness at the lowest frequency and
  layer count at the highest. With ``tracking=True`` the highest frequency
  defines the port channels. Each subsequent solve follows the fields down
  in frequency before applying the excitation. The returned cases remain
  in increasing frequency order. A full-rank unresolved span uses unitary
  Procrustes transport in power-normalized channel coordinates. This keeps
  the port boundary operator unchanged. A lost driven span, insufficient
  overlap or cutoff stops the excitation. Inspect ``channel_tracking_overlap`` in the port mode metadata
  to check the squared overlaps with the preceding solve.
- **CPU and GPU backends.** ``backend="auto"`` keeps small systems on CPU and
  checks accelerator availability and memory for larger sparse systems.
  Use ``backend="scipy"`` or ``backend="pardiso"`` for a specific CPU solver.
  ``backend="cuda-resident"`` requires cuDSS. The solver checks each
  right-hand side before recovering fields. See
  `CPU and GPU acceleration <../acceleration.md>`_.

Outputs, visualization, and persistence
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``AntennaResult`` exposes ``s_parameters``, ``active_s_parameters``,
``modal_s_parameters``, ``channels``, ``outgoing``, ``port_voltage``,
``port_current``, ``radiated_power``, ``accepted_power``, ``incident_power``,
cell-averaged ``electric_field`` / ``magnetic_field``, ``surface_current``
(area-weighted face mean) and ``surface_current_vertices`` (three one-sided
corner vectors per conducting triangle for quadratic fields or curved meshes),
and ``solve_info``. ``AntennaSweep``
provides indexing (``sweep[i]``), ``sweep.frequencies``, and stacked
``sweep.s_parameters``.

**Interactive viewer (``show()``):** Select frequency (for sweeps) and switch
between **S-parameters** (magnitude in dB or phase in degrees), **Frequency
sweep**, **Total E**, **Total H**, **Surface current**, **Directivity**,
**Gain**, and **Realized gain**. Choose **3D far field** on the toolbar
for a plot with linear radius and dBi colour. Toggle **Show structure**
to display the antenna's conductor faces and
dielectric regions at the centre, uniformly scaled for display. Choose
**1D polar cut** for a direct 1° sampling of an XY, XZ, YZ or custom vertical
cut. Custom azimuth rotates from +X toward +Y around the Z axis. Select
dBi or linear power ratios. Click **View port modes** from the network
or field view (or call ``case.show_port_modes(port=...)``)
to inspect any waveguide port in the 2D mode viewer. For all vector views, set
**Phase** in degrees or click **Animate phase** to cycle through one RF period
with fixed arrow and colour scales. The frequency sweep keeps its horizontal
zoom when switching between dB and phase and uses separate vertical limits.
The three radiation quantities share a background calculation for each
set of directions. The viewer caches the 3D pattern and the last cut for the selected case.

**Persistence:** ``result.save(path)`` and ``sweep.save(path)`` write atomic
``fem-results`` HDF5 archives (schema ``2.0``). Reopen them with
``fem.load(path)`` or ``fem view path.h5``.
S-parameters, active reflections and frequency indices are available immediately.
The reader fetches the 3D fields and port modes when you select a case.

More examples
-------------

Round-wire PEC dipole with a 50-ohm discrete gap port
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This model builds a half-wave cylindrical PEC dipole centred at 300 MHz
(:math:`\lambda_0 = 1` m) fed across a 4 mm cylindrical gap port, sweeps five
frequencies around resonance, and reports :math:`S_{11}`, terminal voltage,
terminal current, and broadside realized gain:

.. code-block:: python

    import numpy as np
    import fem

    frequencies = fem.C_0 * np.linspace(0.9, 1.1, 5)
    solver = fem.AntennaSolver3D(
        frequency=frequencies[-1],
        x_range=(-0.75, 0.75), y_range=(-0.75, 0.75), z_range=(-0.75, 0.75),
    )
    radius = 0.003
    for arm in ((-0.235, -0.002), (0.002, 0.235)):
        solver.add_geometry(
            shape=fem.shapes.Cylinder(center=(0, 0), radius=radius, z_range=arm),
            material=fem.materials.PEC,
        )
    solver.add_discrete_port(
        name="feed", axis="z",
        gap=fem.shapes.Cylinder(center=(0, 0), radius=radius, z_range=(-0.002, 0.002)),
        impedance=50.0,
    )

    solver.add_pml(thickness="auto")
    solver.add_nf2ff(distance="auto")
    solver.mesh("Extremely coarse", element_order=1)
    sweep = solver.sweep(frequencies=frequencies, max_refinements=0, backend="auto")

    for case in sweep:
        gain = case.far_field([[1, 0, 0]]).realized_gain[0]
        print(
            f"{case.frequency / 1e6:.1f} MHz   S11={case.s_parameters[0, 0]:.4f}   "
            f"V={case.port_voltage['feed']:.4g} V   I={case.port_current['feed']:.4g} A   "
            f"broadside realized gain={gain:.3f}"
        )

    sweep.save("dipole_sweep.h5")
    sweep.show()

The sweep uses a fixed first-order mesh sized at its highest frequency.
The port still supplies local mesh sizing across the feed gap.

To align a cylindrical gap port along :math:`x` or :math:`y`, rotate the
``Cylinder`` shape with ``.rotated(...)`` so its end faces touch the conductor
terminals perpendicular to ``axis``.

Inspecting port modes and S-parameter convergence control
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use an existing port solution to continue at another frequency. A driven
solve or sweep takes a mapping from port names to reference mode sets.
The inspection call ``solve_port_modes`` accepts ``fem.ModeSelection`` with
forward propagation relative to the port. Its default includes decaying
modes for the multimode boundary operator. The automatic clustering window
for a linear port mesh is :math:`10^{-3}`. Set ``degeneracy_tolerance`` in
``fem.ModeTracking`` to override it.
For the guide above, the following calls use the same launch convention.

.. code-block:: python

    feed = solver.solve_port_modes(port="input", frequency=9e9, tracking=True)
    lower = solver.solve_port_modes(port="input", frequency=8.9e9, reference=feed)
    fields = lower.channel_fields(1)
    network = solver.sweep(frequencies=[8.9e9, 9e9], reference={"input": feed})

The reference must describe the same port and physical aperture. An
unreferenced port starts its own basis. Use ``mode.mode_id`` to inspect
the native branches and ``channel_fields(rank)`` to inspect the launched
field. The channel rank is one-based.

Before running a large 3D solve, verify a waveguide port's modal ranking and
field polarization directly with ``solve_port_modes``; then configure
anisotropic refinement and an S-parameter stopping threshold:

.. code-block:: python

    import fem

    solver = fem.AntennaSolver3D(
        frequency=10e9,
        x_range=(-0.035, 0.035), y_range=(-0.030, 0.030), z_range=(-0.040, 0.040),
    )
    u, v, ends = (-0.01143, 0.01143), (-0.00508, 0.00508), (-0.015, 0.015)
    bore = fem.shapes.Box(bounds=(u, v, ends))
    housing = fem.shapes.Box(bounds=((-0.013, 0.013), (-0.007, 0.007), (-0.017, 0.017)))
    solver.add_geometry(shape=fem.shapes.Difference(shape=housing, tool=bore), material=fem.materials.PEC)
    solver.add_waveguide_port(
        name="input", axis="z", position=ends[0],
        cross_section=fem.shapes.Rectangle(bounds=(u, v)),
        num_modes=3, mode=1, amplitude=1.0,
    )
    solver.add_waveguide_port(
        name="output", axis="z", position=ends[1],
        cross_section=fem.shapes.Rectangle(bounds=(u, v)),
        num_modes=3, mode=1, amplitude=0.0,
    )

    solver.mesh(wavelength_elements=4, element_order=2)
    port_modes = solver.solve_port_modes(port="input")
    print("Port neff:", port_modes.neff)

    solver.configure_adaptivity(anisotropic=True)
    solver.configure_s_parameter_convergence(tolerance=0.02, minimum_passes=3, consecutive_checks=1)
    result = solver.solve(max_refinements=7, backend="auto")
    print("S21:", result.s_parameters[1, 0])
    print("Stop reason:", result.solve_info["adaptive_history"][-1]["status"])

More complete 3D antenna scripts (including an inset-fed microstrip patch and
sectoral horn) live in the
`antenna example index <../../examples/antenna/README.rst>`_, and analytical
short-dipole and two-port mesh benchmarks are documented in the
`benchmark guide <../../benchmarks/README.md>`_.
