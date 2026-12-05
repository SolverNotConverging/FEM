Cavity and Bloch eigenfrequencies
=================================

``fem.EigenfrequencySolver2D`` and ``fem.EigenfrequencySolver3D`` return
complex resonant frequencies in hertz. In 2D the mesh lies in the x-z plane,
with Ey for TE and Hy for TM. In 3D the electric field uses tetrahedral
Nédélec elements. A scalar potential enforces the weak divergence constraint
to remove curl-free gradient modes. Both solvers support linear and quadratic
elements, scalar or diagonal complex permittivity and permeability, PEC and
PMC. The linear pencil uses frequency-independent bulk constitutive values.

Closed cavity
-------------

.. code-block:: python

    import fem

    cavity = fem.EigenfrequencySolver3D(
        x_range=0.10, y_range=0.04, z_range=0.08,
        background_material=fem.Material(name="dielectric", epsilon=2.25 - 0.045j),
    )
    cavity.mesh(max_element_size=0.015, element_order=2)
    modes = cavity.solve(num_modes=4, backend="auto")
    print(modes[0].frequency, modes[0].quality_factor)
    modes.show()

The default exterior wall is PEC. An untargeted solve returns the lowest modes.
Supply ``target_frequency`` in hertz to select resonances near a frequency of
interest. Physical E and H are sampled at cell centers and share the arbitrary
normalization and phase of the eigenvector. At zero frequency only the primary
field is defined and the complementary field is stored as zero.

Bloch cells and bands
---------------------

Set ``periodic_axes=("x", "z")`` before meshing a 2D square or rectangular
lattice. Translated faces have matching mesh traces. At solve time, pass
``kpoint=(0.5, 0.0)`` in reciprocal-lattice units, or equivalently
``phase_rad={"x": 3.141592653589793, "z": 0.0}``. Coordinate order follows
``periodic_axes``. A positive phase advance multiplies the physical field on
the positive face by exp(-i phase). Omission selects zero phase on every pair.

Use ``solver.sweep(kpoints=points, num_modes=6)`` to solve all points on a
shared mesh. By default the sweep uses the current mesh. A positive
``max_refinements`` halves the requested element size once at the first
wavevector. The sweep keeps that refined solution and uses the same mesh for
every remaining point. Only the first point has a mesh convergence estimate
when both its coarse and refined solves succeed.

The console reports the backend, mesh size and independent field
unknowns. A tqdm bar shows the current reduced wavevector and advances after
each completed wavevector solve on that mesh. A single solve prints each
accepted mode's complex frequency, Q and residual.

Open ``sweep.show()`` or ``fem.load("sweep.h5").show()`` to see
the band diagram. Shaded intervals give the sampled gaps, with their edge
frequencies and relative widths in the legend. Select E or H to inspect a
field at an individual wavevector and mode. For a standalone Matplotlib
figure use ``sweep.plot_dispersion()``. Targeted and lossy sweeps display
the real parts of the sampled poles as points. For a grid, ``sampled_gaps()`` reports adjacent band
edges in Hz and the wavevectors attaining them. Refine the zone interior and
include both polarizations when looking for a complete 2D gap. Gap extraction
requires a lossless lowest-band sweep. The
`rod-lattice example <../../examples/eigenfrequency/2d_photonic_bands.py>`_
computes the gap for electric fields parallel to the rods.
The `3D Bragg stack <../../examples/eigenfrequency/3d_bragg_bands.py>`_
sweeps the wavevector along the layer normal and finds the directional stop
band between the second and third vector bands.

Open resonators and total Q
---------------------------

Call ``add_pml(direction="z", thickness=0.18)`` for absorbing layers inside
both z faces. A face name such as ``"z+"`` selects one side. The interior of
each layer should continue the exterior medium along its normal. On a photonic
slab, pair the in-plane faces and apply PML along the open axis. Automatic
stretch strength uses the real target frequency for a nominal vacuum
round-trip reflection of 1e-6. An explicit positive ``sigma_max`` fixes the
dimensionless stretch directly. Each solve keeps the stretch fixed, so the
complex Maxwell pencil remains linear in squared frequency.

With the repository convention exp(+i omega t), positive imaginary frequency
means decay. Total Q equals Re(f)/(2 Im(f)). Radiation is the only loss for
an open resonator made of lossless materials. Adding material absorption
gives the combined linewidth. The `open-slab example
<../../examples/eigenfrequency/2d_open_slab.py>`_ includes both mechanisms.

By default the solver repeats the PML solve with 35 percent stronger
absorption, matches fields in the physical domain, and checks both the real and imaginary changes against
``pml_tolerance``. Each accepted mode records ``pml_frequency_change`` in Hz
and ``pml_fraction``, the fraction of sampled squared primary field in the
layer. ``check_pml=False`` exposes unfiltered candidates for inspection.
Check high-Q values against layer thickness, exterior clearance and mesh size.
An unresolved linewidth in a PML stability check gives NaN for Q. Pass
``max_refinements`` to halve the global size and compare both parts of the
frequency. The default refinement budget is zero. Inspect
``solve_info["mesh_converged"]`` after a refinement study.

The shared shift-invert backend uses SciPy, optional PyPardiso/MKL, CUDA/cuDSS
(hybrid or resident Arnoldi), or SPARTA CPU/Metal according to the
`backend policy <../acceleration.md>`_. The selected numerical method is
reported in ``solve_info["method"]``. Mode sets and sweeps support
``save(path)`` and ``fem.load(path)``.
