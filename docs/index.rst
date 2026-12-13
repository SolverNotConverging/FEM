fem
===

FEM solves electrostatic, waveguide, periodic, scattering and antenna problems.
Start with the `installation and first solve <getting_started.md>`_ or choose a
solver below.

Measured results and reproduction scripts are in the
`benchmark catalog <../benchmarks/README.md>`_.

.. list-table::
   :header-rows: 1
   :widths: 24 34 42

   * - Guide
     - Solver class
     - Problem
   * - `Electrostatics <solvers/electrostatics.rst>`_
     - ``fem.ElectrostaticSolver``
     - Potentials, fields, charges and energies in 1D, 2D or 3D
   * - `Waveguide modes <solvers/waveguide.rst>`_
     - ``fem.ModeSolver1D``, ``fem.ModeSolver2D``
     - Guided modes of a z-invariant slab or cross-section
   * - `Cavity and Bloch eigenfrequencies <solvers/eigenfrequency.rst>`_
     - ``fem.EigenfrequencySolver2D``, ``fem.EigenfrequencySolver3D``
     - Complex resonance frequencies, quality factors and photonic bands
   * - `Periodic modes <solvers/periodic.rst>`_
     - ``fem.PeriodicModeSolver2D``, ``fem.PeriodicModeSolver3D``
     - Complex Bloch modes of structures periodic along z
   * - `Scattering <solvers/scattering.rst>`_
     - ``fem.ScatteringSolver2D``, ``fem.ScatteringSolver3D``
     - Plane-wave scattering fields and bistatic RCS for 2D TE/TM and 3D targets
   * - `Antenna and multiport <solvers/antenna.rst>`_
     - ``fem.AntennaSolver3D``
     - Numerical waveguide and discrete feeds, active S-parameters and radiation patterns

.. toctree::
   :maxdepth: 2
   :caption: Guide

   getting_started
   workbench
   conventions
   materials_and_shapes
   adaptivity
   acceleration

.. toctree::
   :maxdepth: 2
   :caption: Solvers

   solvers/electrostatics
   solvers/waveguide
   solvers/periodic
   solvers/eigenfrequency
   solvers/scattering
   solvers/antenna

.. toctree::
   :maxdepth: 1
   :caption: Reference

   api/common
   api/electrostatics
   api/waveguide
   api/periodic
   api/eigenfrequency
   api/scattering
   api/antenna
   api/adaptivity
   changelog
