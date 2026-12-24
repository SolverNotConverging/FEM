Adaptive mesh refinement
========================

Adaptive refinement solves the model, estimates discretization error, then
updates the mesh where the error is concentrated. Set a mesh update budget
and a residual tolerance when you call ``solve()``::

    result = solver.solve(max_refinements=2, adaptive_tolerance=0.05)
    history = result.solve_info["adaptive_history"]
    print(history[-1]["status"], result.solve_info["adaptive_converged"])

Electrostatic and modal solves default to two updates and a tolerance of
0.05. Scattering and antenna solves default to eight updates, including
PML updates, and a physical residual tolerance of 0.02. Set
``max_refinements=0`` to solve on a fixed mesh. Automatic modal PML checks
can still compare strengths on that mesh.

The pass history includes element counts, discretization residuals and the
stopping status. See the `adaptivity API <api/adaptivity.rst>`_ for controls and
diagnostic fields.

Mesh and estimator controls
---------------------------

Waveguide and periodic modal solvers add the normalized squared cell errors
from all returned modes with equal weight. The largest individual modal
residual controls convergence. By default, marked cells get half the local
edge target. Nonperiodic 2D and 3D refinement typically uses MMG2D or MMG3D
to remesh CAD region interiors while preserving shared interfaces, conductor
walls, port apertures and far-field monitors. Gmsh builds initial CAD meshes
and handles periodic refinement. The 1D path bisects intervals. Driven PML
updates double the number of shell layers.

Each attempted refinement records ``refinement_backend`` in its starting
history entry. If MMG fails, changes a protected interface, or produces cells
below the configured quality floor, the solver
retries using Gmsh and records ``fallback_reason``. The same element, DOF,
and mesh-quality limits apply. An exceeded resource or growth limit stops
refinement and retains the accepted mesh. Use
``solver.configure_adaptivity(anisotropic=True)`` to request a tensor metric
in MMG. Its shortest direction follows the local gradient of the squared
residual indicator per unit cell measure. The maximum directional size
ratio is two. The default uses scalar size targets.

Periodic nodes share the smaller target across each seam. The new mesh
supplies a fresh constraint map.
Manual refinement and failed-eigensolve recovery scale the local sizes on
the current mesh, including regions refined in previous passes.

Each remesh retains the selected ``geometry_order`` and rebuilds the curved
edges and faces from the CAD geometry. Q2 is the default. Where supported,
``mesh(geometry_tolerance=...)`` sets the chord-sagitta target in metres
for the underlying corner mesh. The family mesh API lists the settings and defaults.
In periodic 2D, ``pml_layers`` sets the number of normal subdivisions per
absorbing layer (default three).

Modal and driven solves accept ``max_elements`` and ``max_dofs`` as optional
limits on refinement candidates. DOFs count the field space before constraints
and include the absorbing shell for driven problems. The last accepted solve
is returned when the next mesh exceeds a limit. The history records the
stopping reason, edge extrema, and minimum and fifth-percentile simplex
mean-ratio quality (one for a regular simplex, approaching zero at collapse).

For multidimensional Maxwell problems, ``residual_components`` reports
normalized interface, element-equation, divergence (where applicable), and
natural-boundary contributions for the mode or excitation with the largest
indicator. Interior constitutive values come from the CAD cell tag. The
volume terms differentiate local polynomial reconstructions, including within
a PML. Modal histories with a PML also partition the squared indicator into
physical-domain and absorbing-layer contributions. Use the field error, charge, energy or transmission relevant to the
problem to calibrate an estimator threshold. Each modal pass records the
effective indices. Electrostatic histories record energy and conductor charge.

Driven scattering and antenna solves report separate residuals for the physical
domain, the PML volume and the entrance to the PML. Once the physical convergence
criterion is met, the solver holds the physical mesh fixed and doubles the
number of shell layers. By default it compares scattering width or RCS in
36 directions, or the full complex antenna S-matrix. Pass
``pml_observable=lambda result: ...`` to track another scalar or array.
The relative change is the norm of the difference divided by the larger of
the two observable norms. Set ``pml_tolerance`` to control this check. Its
default is ``adaptive_tolerance``.

Shell doublings count toward ``max_refinements`` and have a separate cap,
``max_pml_refinements`` (default three). An excited shell needs two solutions
on the same physical mesh to establish convergence. ``pml_limit`` indicates
that the physical mesh met its stopping criterion and the shell comparison still needs
more refinement. Inspect the pass history for ``physical_converged``,
``pml_converged`` and the sampled observable. The comparison measures
sensitivity to shell discretization at the configured thickness and
absorption profile.

Use ``solver.configure_adaptivity(minimum_quality=..., max_growth=...)`` to
reject a candidate mesh before assembly. For driven problems the quality floor
applies to the physical mesh and the growth limit includes the shell. By
default three consecutive physical refinements with less than one percent
residual reduction stop the solve with ``stagnation``. Set
``stagnation_window=None`` to disable this check.

Scattering, antenna, periodic and waveguide solvers use growth-based marking
by default. They rank cells by estimated error and target an element-count
ratio of 1.7. For example, halving a triangle's target edge predicts four
children, so marking roughly 0.7/3 of the triangles budgets 70% growth.
CAD constraints, shared vertices and the remesher determine the actual count.
Before assembling operators, a 2D or 3D growth-controlled pass retries a candidate
more than 10% above target with weaker local refinement, up to twice. The accepted
physical cell count adjusts the marking strength on the next pass. History records
``achieved_growth`` and ``growth_retries``. Hard resource and quality limits still apply.
Use ``target_growth`` to adjust the budget and ``max_growth`` to reject a
candidate that grows too far. Inspect the element counts in
``result.solve_info["adaptive_history"]`` to see the achieved growth.

Other selection rules in ``configure_adaptivity()`` are:

* ``marking_strategy="fraction_of_worst_error"`` selects cells whose local
  error exceeds ``marking_fraction`` times the largest local error. At one,
  all cells tied for the maximum are selected.
* ``marking_strategy="fraction_of_elements"`` selects the specified fraction
  of the highest-error cells, rounding the count up.
* ``marking_strategy="bulk"`` selects cells until their squared errors account
  for the specified fraction of the total. Supplying only ``marking_fraction``
  also selects this rule.

The fraction defaults to 0.5. The local edge divisor ``refinement_factor``
defaults to two. The 1D waveguide bisects intervals. These selection rules
follow the options in COMSOL's
`stationary and eigenvalue adaptation guide <https://doc.comsol.com/6.4/doc/com.comsol.help.comsol/comsol_ref_solver.36.160.html>`_.
FEM uses its Maxwell residual estimators and the remeshers described above.

For driven solvers,
use ``marking_weights={"interface": 4, "element_pde": 4}`` to give
flux jumps and the cell equation four times their usual weight when selecting
cells. Each multiplier applies to the squared local contribution. Other
terms use 1. The physical stopping residual and reported component norms
always use unit weights. Available terms are ``interface``, ``element_pde``,
``divergence``, ``natural_boundary`` and ``port_boundary``. Only terms present
in the field formulation contribute.
Use ``refinement_backend="gmsh"`` for scalar CAD remeshing, or ``"auto"``
for MMG with the Gmsh fallback. Directional metrics require ``"auto"``.
An antenna can also use successive complex port matrices for physical
convergence through ``configure_s_parameter_convergence()``.

Automatic PML for effective-index solves
----------------------------------------

Waveguide and periodic solvers accept the following configuration after
the materials and boundaries have been placed::

    solver.add_pml(thickness="auto", sigma_max="auto", direction="x+")
    modes = solver.solve(direction="forward", num_modes=1)
    print(modes.solve_info["pml_converged"], modes.solve_info["pml_profiles"])

The PML direction selects exterior faces. The solve direction selects the
propagation branch along z. Automatic width uses up to one third of the
background wavelength, one quarter of the transverse span, and half the
clearance to an interior feature. The mesh includes at least six intervals
through each automatic layer. The default cubic stretch is initialized for
a normal-incidence round-trip **field amplitude** of
``target_reflection=1e-4``. For order :math:`p`, width :math:`d` and reference
wavenumber :math:`k`, its peak strength is
:math:`-(p+1)\log(R)/(2kd)`. Sweeps keep the physical width and recalculate
strength at each frequency.

On each mesh, the solver increases automatic strengths by a factor of 1.5
and compares modes by field overlap outside the layers. Each real and imaginary
index component must independently satisfy
:math:`|a-b|\leq a_{\rm tol}+r_{\rm tol}\max(|a|,|b|)`.
The defaults are ``neff_absolute_tolerance=1e-5``,
``neff_relative_tolerance=0.01`` and ``max_pml_checks=3``. Reduce the
absolute tolerance when the leakage of interest is below that scale.
``pml_history`` records the strengths, matched indices, overlaps and changes.
A failed or unmatched comparison yields ``pml_converged=False``.
``adaptive_converged`` also requires the spatial stopping criterion.
To check the same two index components across physical mesh refinements,
set the spatial observable before calling ``solve()``::

    solver.configure_goal_convergence(lambda modes: (modes.neff.real, modes.neff.imag),
                                      relative_tolerance=0.01, absolute_tolerance=1e-5)

Finite strength comparisons measure sensitivity to the absorber. Accuracy
near grazing incidence or cutoff can also depend on air clearance, layer
width and mesh resolution. The dependence on incidence angle and
discretization follows the coordinate-stretch construction in
`Johnson's notes on PML <https://arxiv.org/abs/2108.05348>`_.

For periodic modes, each absorbing face with quadrature samples in both
measurement bands is screened for outward field growth. The outer fifth
must have at most 1.1 times the RMS amplitude of
the inner fifth on each excited face. The 2D check uses the scalar primary
field. The 3D check uses tangential electric and magnetic fields and excludes
corners. Each accepted mode records the maximum ratio as ``pml_rms_ratio``
in its metadata. A fixed numerical strength retains manual PML control.

Study-specific refinement controls
----------------------------------

A goal can determine when to stop physical refinement. The solver still
selects cells using its local field or flux residual. COMSOL describes this
combination in its `study-step settings <https://doc.comsol.com/6.4/doc/com.comsol.help.comsol/comsol_ref_solver.36.012.html>`_.
An adjoint-weighted functional estimator would additionally use the
sensitivity of the goal to locate mesh error. FEM uses the goal for termination.

* **Scattering.** Track a direction or an angular pattern with
  ``configure_goal_convergence(lambda r: r.radar_cross_section(directions))``.
  The driven PML check compares consecutive shell meshes independently.
* **Antennas.** The dedicated COMSOL RF study monitors S-parameter magnitude
  and supports spatially focused adaptation. For a single-port model use
  ``lambda r: abs(r.s_parameters[0, 0])`` as the goal. Use
  ``configure_s_parameter_convergence()`` with a tolerance to track the
  entire complex matrix including phase. If both checks are enabled,
  both must pass. See the `RF adaptive mesh study <https://doc.comsol.com/6.4/doc/com.comsol.help.comsol/comsol_ref_solver.36.031.html>`_.
* **Waveguide and periodic modes.** Use
  ``configure_mode_refinement(weights=[2, 1, 0])`` with three requested
  modes to weight their normalized squared cell errors. Positive-weight
  modes contribute to marking and the largest of their unweighted residuals
  controls residual stopping. All three modes are returned. Weights follow
  returned order on each mesh, so equal weights suit a cluster whose order
  can change. A single isolated branch can use ``lambda r: r.neff[0]`` as a
  convergence goal. Both solvers compute propagation constants at fixed
  frequency. The weighting follows COMSOL's `eigenvalue adaptation settings <https://doc.comsol.com/6.4/doc/com.comsol.help.comsol/comsol_ref_solver.36.160.html>`_.
* **Electrostatics.** Choose stored energy with ``lambda r: r.energy`` or
  electrode charge with ``lambda r: r.conductor_charge("drive")`` as the
  convergence goal. Local marking still uses Gauss-law residuals and jumps
  in the normal electric displacement.

For each component the stopping test is
``abs(new - old) <= absolute_tolerance + relative_tolerance * max(abs(new), abs(old))``.
Supply an absolute tolerance in the output's units for values close to zero.
Each tolerance may be a scalar or an array matching the observable components.
``minimum_passes`` counts physical mesh solves and ``consecutive_checks`` counts
successive passing comparisons. Their defaults are two and one.
The first physical solution supplies the reference. Fixed-mesh absorber
updates do not count as physical comparisons. History entries report
``goal_values``, ``goal_absolute_change`` and ``goal_converged``. Call
``configure_goal_convergence(None)`` to disable the goal.

For scattering and antennas, ``configure_adaptivity(refinement_region=shape)``
restricts the marking candidates to physical cells with centers inside the
shape. Place a box around a feed, slot, or scatterer to focus the available
marking budget. The remesher can also adjust adjacent cells for conformity.
The residual stopping test still covers the full physical domain.

Initial RF mesh presets
-----------------------

Scattering, antenna, periodic and waveguide solvers accept all nine labels
in COMSOL's `mesh size menu <https://doc.comsol.com/6.3/doc/com.comsol.help.comsol/comsol_ref_mesh.24.07.html>`_.
For example::

    solver.mesh("Extra fine")
    solver.configure_adaptivity(marking_strategy="fraction_of_worst_error",
                                marking_fraction=0.5)
    result = solver.solve(max_refinements=2)

``solver.mesh(preset="Extra fine")`` is equivalent. Labels are case insensitive.
``mesh()`` and an implicit initial mesh from ``solve()`` select ``Normal``.
Choose an explicit global size, resolution or wavelength divisor to specify
the starting target numerically. Local refinement regions remain active.

=================  =============================  =============================
Preset             1D/2D elements per wavelength  3D elements per wavelength
=================  =============================  =============================
Extremely fine     20                             12.5
Extra fine         16                             10
Finer              12                             7.5
Fine               10                             6.25
Normal             8                              5
Coarse             7                              4.375
Coarser            6                              3.75
Extra coarse       5                              3.125
Extremely coarse   4                              2.5
=================  =============================  =============================

The table gives quadratic targets. Linear elements double each wavelength
divisor. The normal 2D and 3D targets follow COMSOL's
`RF physics-controlled sizing <https://doc.comsol.com/6.3/doc/com.comsol.help.rf/rf_ug_radio_frequency.07.002.html>`_.
The 1D extension and the spacing between presets are FEM choices. Material
wavelengths, geometric size limits, ports, mesh refinement regions and
PML layers can set a smaller local size. The preset scales the geometric size limit and the wavelength target. In
antennas and scattering models it supplies the default CAD vertex size. A frequency sweep sizes a preset mesh for
the highest requested frequency when that frequency requires a finer mesh.

For antennas and scattering, the default RF mesh grades away from metal edges.
It targets half the background size at these edges. Antenna apertures and feed
volumes target at most 70% of the background size and one third of their narrow
dimension. Presets also limit chord sagitta to 1/64 of the background size.
Pass ``geometry_tolerance`` in metres to specify the geometric accuracy or
``resolve_skin_depth=True`` to target half the attenuation length on bulk lossy
boundaries. Surface-impedance metals use boundary fields and need no volume skin mesh.
These local sizing factors are FEM choices inspired by the
`COMSOL RF physics-controlled mesh <https://doc.comsol.com/6.3/doc/com.comsol.help.rf/rf_ug_radio_frequency.07.002.html>`_.

Modal sweeps retain accepted intervals and local size targets when sizing for
a higher frequency. Antenna and modal sweeps with at least three samples share
their update budget between the sampled frequency nearest the band centre and
the highest frequency. A single available update goes to the highest frequency.
Use ``adaptation_frequencies=[...]`` to nominate known resonances in the sweep,
or an empty list to dedicate the budget to its highest frequency. Every returned
case uses the final shared mesh. ``mesh_adaptation_frequencies`` lists the samples
visited for adaptation.
