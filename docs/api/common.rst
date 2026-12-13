fem.common API reference
========================

.. contents:: On this page
   :local:
   :depth: 2

Version 2.2.0. Shared materials, shapes, constants, errors, and top-level
helpers used across the solver families. Import materials, shapes, and errors
from ``fem``, as in ``fem.Material``, ``fem.materials.copper``, and
``fem.shapes.Circle``. Import ``ETA_0`` and ``MeshSnapshot`` from ``fem.common``.

For conceptual usage and examples, see
`materials and shapes <../materials_and_shapes.rst>`_ and
`conventions <../conventions.md>`_.

Materials
---------

All material objects are immutable, keyword-only dataclasses. Constitutive
values are relative and use the ``exp(+i*omega*t)`` time convention, where
passive media have nonpositive imaginary parts.

.. list-table:: Material classes and constructors
   :header-rows: 1
   :widths: 20 34 46

   * - Class
     - Arguments and defaults
     - Usage and methods
   * - ``Material``
     - ``name='material'``, ``epsilon=1.0``, ``mu=1.0``
     - Bulk dielectric or magnetic medium. ``epsilon`` and ``mu`` accept a
       scalar, diagonal tuple, or square 2×2 / 3×3 tensor. Exposes
       ``is_passive`` and ``tensor(component, *, dimension=3)``.
   * - ``SurfaceImpedance``
     - ``impedance``, ``name='surface impedance'``
     - Constant passive scalar surface impedance (ohms; finite, nonzero,
       ``Re(Z) >= 0``). Exposes ``at_frequency(*, frequency)``.
   * - ``GoodConductor``
     - ``name``, ``conductivity``, ``mu=1.0``
     - Frequency-dependent Leontovich SIBC with conductivity (S/m) and positive
       relative permeability ``mu``. Excludes the metal interior from the volume
       mesh. ``at_frequency(*, frequency)`` returns
       :math:`(1 + i)\sqrt{\pi f \mu_0 \mu_r / \sigma}` in ohms.

.. list-table:: Built-in presets in ``fem.materials``
   :header-rows: 1
   :widths: 26 24 50

   * - Preset
     - Type
     - Value / notes
   * - ``materials.vacuum``
     - ``Material``
     - ``epsilon=1.0``, ``mu=1.0``.
   * - ``materials.air``
     - ``Material``
     - ``epsilon=1.0``, ``mu=1.0`` (vacuum approximation).
   * - ``materials.PEC``
     - ``IdealBoundary``
     - Ideal perfect electric conductor boundary (``kind='pec'``).
   * - ``materials.PMC``
     - ``IdealBoundary``
     - Ideal perfect magnetic conductor boundary (``kind='pmc'``).
   * - ``materials.silver``
     - ``GoodConductor``
     - Reference resistivity :math:`1.586 \times 10^{-8}\;\Omega\cdot\text{m}`
       (:math:`\sigma \approx 6.305 \times 10^7` S/m).
   * - ``materials.copper``
     - ``GoodConductor``
     - Reference resistivity :math:`1.676 \times 10^{-8}\;\Omega\cdot\text{m}`
       (:math:`\sigma \approx 5.967 \times 10^7` S/m).
   * - ``materials.gold``
     - ``GoodConductor``
     - Reference resistivity :math:`2.192 \times 10^{-8}\;\Omega\cdot\text{m}`
       (:math:`\sigma \approx 4.562 \times 10^7` S/m).
   * - ``materials.aluminium``
     - ``GoodConductor``
     - Reference resistivity :math:`2.650 \times 10^{-8}\;\Omega\cdot\text{m}`
       (:math:`\sigma \approx 3.774 \times 10^7` S/m).
   * - ``materials.tungsten``
     - ``GoodConductor``
     - Reference resistivity :math:`5.280 \times 10^{-8}\;\Omega\cdot\text{m}`
       (:math:`\sigma \approx 1.894 \times 10^7` S/m).
   * - ``materials.molybdenum``
     - ``GoodConductor``
     - Reference resistivity :math:`5.340 \times 10^{-8}\;\Omega\cdot\text{m}`
       (:math:`\sigma \approx 1.873 \times 10^7` S/m).
   * - ``materials.zinc``
     - ``GoodConductor``
     - Reference resistivity :math:`5.964 \times 10^{-8}\;\Omega\cdot\text{m}`
       (:math:`\sigma \approx 1.677 \times 10^7` S/m).
   * - ``materials.palladium``
     - ``GoodConductor``
     - Reference resistivity :math:`1.054 \times 10^{-7}\;\Omega\cdot\text{m}`
       (:math:`\sigma \approx 9.488 \times 10^6` S/m).

Shapes
------

All constructors in ``fem.shapes`` are keyword-only and immutable. Coordinates
and lengths are in metres. 2D coordinates follow the solver's declared plane
(``(x, y)`` or ``(x, z)``).

.. list-table:: Shape constructors in ``fem.shapes``
   :header-rows: 1
   :widths: 24 10 30 36

   * - Constructor
     - Dim
     - Arguments and defaults
     - Meaning
   * - ``shapes.Interval``
     - 1D
     - ``bounds``
     - One-dimensional interval ``(min, max)``.
   * - ``shapes.Rectangle``
     - 2D
     - ``bounds``
     - Axis-aligned 2D rectangle ``((xmin, xmax), (ymin, ymax))`` or flat 4-tuple.
   * - ``shapes.RoundedRectangle``
     - 2D
     - ``bounds``, ``radius``
     - 2D rectangle with positive corner radius ``radius``.
   * - ``shapes.Circle``
     - 2D
     - ``center``, ``radius``
     - Circular disk centred at ``center``.
   * - ``shapes.Annulus``
     - 2D
     - ``center``, ``inner_radius``, ``outer_radius``
     - Connected 2D ring with ``inner_radius < outer_radius``.
   * - ``shapes.Ellipse``
     - 2D
     - ``center``, ``radii``
     - Axis-aligned 2D ellipse with semi-axes ``radii=(rx, ry)``.
   * - ``shapes.Polygon``
     - 2D
     - ``points``
     - Nonzero-area simple 2D polygon from ordered vertices.
   * - ``shapes.Box``
     - 3D
     - ``bounds``
     - Axis-aligned 3D box ``((xmin, xmax), (ymin, ymax), (zmin, zmax))`` or flat 6-tuple.
   * - ``shapes.Sphere``
     - 3D
     - ``center``, ``radius``
     - Solid 3D sphere centred at ``center``.
   * - ``shapes.Cylinder``
     - 3D
     - ``center``, ``radius``, ``z_range``
     - Circular 3D extrusion along ``z`` from ``center=(cx, cy)``.
   * - ``shapes.Ellipsoid``
     - 3D
     - ``center``, ``radii``
     - Axis-aligned 3D ellipsoid with semi-axes ``radii=(rx, ry, rz)``.
   * - ``shapes.Extrusion``
     - 3D
     - ``shape``, ``z_range``
     - Extrude any 2D ``Shape`` along ``z_range=(zmin, zmax)``.
   * - ``shapes.Sheet``
     - 3D
     - ``shape``, ``axis='z'``, ``position=0.0``
     - Place a 2D conductor profile at a coordinate in metres in an antenna
       model. Each exposed side has an independent field trace.
   * - ``shapes.Union``
     - 1–3D
     - ``shapes``
     - Boolean union of two or more same-dimensional shapes.
   * - ``shapes.Intersection``
     - 1–3D
     - ``shapes``
     - Boolean intersection of two or more same-dimensional shapes.
   * - ``shapes.Difference``
     - 1–3D
     - ``shape``, ``tool``
     - Boolean subtraction ``shape \ tool`` of two same-dimensional shapes.
   * - ``shapes.Transformed``
     - 1–3D
     - ``shape``, ``offset``, ``angle=0.0``, ``center=None``, ``axis=(0, 0, 1)``
     - Rigid translation and/or rotation (usually created via ``translated()`` or ``rotated()``).

.. list-table:: Shared properties and methods on every ``Shape``
   :header-rows: 1
   :widths: 24 30 46

   * - Member
     - Arguments and defaults
     - Meaning
   * - ``shape.dimension``
     - —
     - Read-only spatial dimension (``1``, ``2``, or ``3``).
   * - ``shape.bounds``
     - —
     - Read-only flattened bounding box ``(min0, max0, ...)`` in metres.
   * - ``shape.contains``
     - ``*coordinates``
     - Return a boolean mask testing whether coordinate arrays lie inside the shape.
   * - ``shape.translated``
     - ``offset``
     - Return a new ``Transformed`` shape shifted by ``offset`` (m).
   * - ``shape.rotated``
     - ``angle``, ``center=None``, ``axis=(0, 0, 1)``
     - Return a new ``Transformed`` shape rotated by ``angle`` degrees about
       ``center`` (and ``axis`` in 3D). The centre defaults to the origin.
       Use ``translated()`` to move a 1D interval.

Top-level helpers
-----------------

.. list-table:: Shared functions exported by ``fem``
   :header-rows: 1
   :widths: 24 34 42

   * - Function
     - Arguments and defaults
     - Meaning
   * - ``fem.load``
     - ``path``
     - Reopen a ``fem-results`` HDF5 archive as its typed result.
       Sweep fields load on demand.
   * - ``fem.refresh_capabilities``
     - No arguments
     - Clear cached CUDA, PARDISO and SPARTA readiness checks after a device reset.
   * - ``fem.show``
     - ``result``, ``block=True``
     - Open the shared interactive PySide6/PyVista viewer for any result or sweep. Returns the ``ResultViewer`` instance.
   * - ``fem.plot_dispersion``
     - ``frequencies``, ``neff``, ``show=True``, ``connect=True``
     - Plot real and imaginary effective-index dispersion curves against frequency (Hz). Returns a Matplotlib Figure.

Errors
------

All user-facing exceptions inherit from ``FEMError``.

.. list-table:: Public error hierarchy
   :header-rows: 1
   :widths: 28 24 48

   * - Exception
     - Inherits from
     - Raised when
   * - ``FEMError``
     - ``Exception``
     - Base class for catching any FEM error across solver families.
   * - ``ConfigurationError``
     - ``FEMError``, ``ValueError``
     - An argument, material definition, or solver option is invalid.
   * - ``GeometryError``
     - ``ConfigurationError``
     - A shape is degenerate, out of bounds, or incompatible with the domain.
   * - ``BackendCapabilityError``
     - ``FEMError``, ``NotImplementedError``
     - A material tensor, boundary type, or execution backend (such as explicit ``'gpu'``) is unsupported or unavailable.
   * - ``MeshError``
     - ``FEMError``
     - Mesh generation, periodic pairing, or remeshing fails.
   * - ``SolverError``
     - ``FEMError``
     - A linear solve or eigenvalue solve fails to converge or validate.
   * - ``NoResultError``
     - ``SolverError``
     - ``show()`` or a result-dependent operation is called before ``solve()``.
   * - ``PersistenceError``
     - ``FEMError``, ``ValueError``
     - An HDF5 archive is unreadable, incompatible, or cannot be written.

Execution diagnostics
---------------------

``result.solve_info`` is a read-only ``fem.SolveInfo`` mapping for one solved
case. ``requested_backend`` records the original request. ``backend``,
``device``, ``factorizer`` and ``precision`` describe execution. See
``selection_reason`` and ``fallback_reason`` for policy decisions.
The numerical method, residuals and convergence history depend on the
family. A fixed-mesh solve alone cannot establish mesh convergence.

Archive identity and loading
----------------------------

Schema ``2.0`` stores a unique identifier for each write. Earlier archive
versions are incompatible. Saving creates missing directories and replaces
the destination atomically. A sweep opens its index first. Select a case to
read its fields without keeping the file open between accesses. If the file
has been replaced, a subsequent access raises ``PersistenceError``. Reopen
the path with ``fem.load(path)`` to read the new result.

Use ``fem inspect path.h5`` to see the solver family, dimension, units,
result kind, case count and available frequency bounds without reading fields.

Mesh snapshots and physical constants
-------------------------------------

``MeshSnapshot`` (available from ``fem.common``) is the read-only mesh view
stored on completed results as ``result.mesh_data``.

.. list-table:: ``MeshSnapshot`` attributes
   :header-rows: 1
   :widths: 24 24 52

   * - Attribute
     - Type / units
     - Meaning
   * - ``coordinates``
     - float array (m)
     - Read-only physical node coordinates with shape ``(nodes, dim)``.
   * - ``elements``
     - int array
     - Zero-based simplex connectivity with shape ``(elements, vertices)``.
   * - ``axes``
     - ``tuple[str, ...]``
     - Physical coordinate axis labels (e.g. ``('x', 'y')``, ``('x', 'z')``, ``('x', 'y', 'z')``).
   * - ``info``
     - ``Mapping``
     - Mesher diagnostics (such as element counts, target sizes, and ``nf2ff_bounds``).
   * - ``metadata``
     - ``Mapping``
     - Material tags, physical region names, boundary facets, and scene context.

.. list-table:: Physical constants
   :header-rows: 1
   :widths: 24 28 48

   * - Constant
     - Value / units
     - Meaning
   * - ``EPSILON_0``
     - :math:`8.8541878128 \times 10^{-12}` F/m
     - Vacuum permittivity.
   * - ``MU_0``
     - :math:`4\pi \times 10^{-7}` H/m
     - Vacuum permeability.
   * - ``C_0``
     - :math:`299{,}792{,}458` m/s
     - Vacuum speed of light.
   * - ``ETA_0``
     - :math:`\sqrt{\mu_0 / \varepsilon_0} \approx 376.730\;\Omega`
     - Free-space wave impedance (exported by ``fem.common``).
   * - ``TIME_CONVENTION``
     - ``'exp(+i*omega*t)'``
     - Package-wide harmonic time-dependence convention.
