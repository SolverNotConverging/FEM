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
        frequency=8e9,
        x_range=(-0.036, 0.036), y_range=(-0.030, 0.030), z_range=(-0.040, 0.040),
    )
    u, v, ends = (-0.010, 0.010), (-0.004, 0.004), (-0.015, 0.015)
    bore = fem.shapes.Box(bounds=(u, v, ends))
    housing = fem.shapes.Box(bounds=((-0.012, 0.012), (-0.006, 0.006), (-0.017, 0.017)))
    solver.add_geometry(
        shape=fem.shapes.Difference(shape=housing, tool=bore),
        material=fem.materials.PEC,
    )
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

1. **Create the solver:** ``AntennaSolver3D(frequency=8e9, x_range=..., y_range=..., z_range=...)``
   allocates the radiation box (which includes the six-sided exterior PML) and
   sets the reference frequency used for default PML sizing.
2. **Build the structure:** A Boolean ``Difference`` creates a hollow PEC
   waveguide shell around ``bore``, and the second ``add_geometry`` fills the
   bore with :math:`\varepsilon_r = 2.25` dielectric.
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

1. **Construct** ``fem.AntennaSolver3D`` with reference frequency and total box
   bounds (including PML).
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

Key API
-------

.. list-table:: Important solver and result API
   :header-rows: 1
   :widths: 24 38 38

   * - Function / Method
     - Arguments and defaults
     - Usage
   * - ``AntennaSolver3D``
     - ``frequency``, ``x_range``, ``y_range``, ``z_range``,
       ``pml_thickness=None``, ``pml_layers=5``
     - Create a 3D driven antenna/multiport solver. Box ranges include the
       exterior PML (default :math:`\lambda_0 / 3` per side, 5 layers).
   * - ``add_geometry``
     - ``shape``, ``material``
     - Add an isotropic bulk ``Material``, ``PEC``, ``SurfaceImpedance``, or
       ``GoodConductor`` (e.g. ``materials.copper``) inside the physical box.
   * - ``add_waveguide_port``
     - ``name``, ``axis``, ``position``, ``cross_section``, ``mode=1``,
       ``num_modes=None``, ``amplitude=1.0``, ``phase_deg=0.0``,
       ``polarization_axis=None``
     - Assign a conforming 2D numerical modal port on a flat conductor end face.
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
       ``cad_point_size=None``, ``element_order=2``, ``quadrature_order=5``,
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

Execution, formulation, and outputs
-----------------------------------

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
- **PML and NF2FF far fields:** A six-sided polynomial Cartesian PML (default
  :math:`\lambda_0 / 3`, 5 layers, PEC outer wall) absorbs outgoing radiation.
  A closed vacuum Huygens box (default :math:`0.3\lambda_0` inside each PML
  face, capped at half the clearance to the structure; coordinates recorded in
  ``mesh_data.info["nf2ff_bounds"]``) samples :math:`\hat{\mathbf{n}} \times \mathbf{H}`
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
(face mean) and ``surface_current_vertices`` (three one-sided corner vectors per
conducting triangle at second order), and ``solve_info``. ``AntennaSweep``
provides indexing (``sweep[i]``), ``sweep.frequencies``, and stacked
``sweep.s_parameters``.

**Interactive viewer (``show()``):** Select frequency (for sweeps) and switch
between **S-parameters** (magnitude in dB or phase in degrees), **Frequency
sweep**, **Total E**, **Total H**, **Surface current**, **Directivity**,
**Gain**, and **Realized gain** (3D surfaces with linear radius and dBi colour
scale). Click **View port modes** (or call ``case.show_port_modes(port=...)``)
to inspect any waveguide port in the 2D mode viewer. For all vector views, set
**Phase** in degrees or click **Animate phase** to cycle through one RF period
with fixed arrow and colour scales. The frequency sweep keeps its horizontal
zoom when switching between dB and phase and uses separate vertical limits.
The three radiation views share one background calculation per selected case.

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
