"""Render the curated public API inventory from installed package signatures."""

from importlib import import_module
import argparse
import inspect
import json
import re
from pathlib import Path

from fem import __version__
from fem.common.schema import SCHEMA

ROOT = Path(__file__).resolve().parents[1]

DIRECT_BACKEND_DESCRIPTION = (
    "'cpu' tries SPARTA on ARM64 or PARDISO on x86-64. 'gpu' tries Apple Metal or NVIDIA CUDA. "
    "'auto' uses problem size and capabilities. 'scipy', 'pardiso', 'cuda-hybrid', 'cuda-resident', "
    "'sparta-cpu' and 'sparta-metal' require the specified runtime. 'hybrid' requires CUDA."
)

DESCRIPTIONS = {
    "index": "Zero-based mode index.",
    "neff": "Effective indices with shape (frequencies, modes), or a vector for a single mode.",
    "show": "Open the plot window when true.",
    "connect": "Connect adjacent samples of the same tracked branch or, without tracking, of the same rank. None connects only tracked branches.",
    "frequency": "Operating frequency in hertz; finite and positive.",
    "x_range": "Physical x extent or increasing bounds, in metres.",
    "y_range": "Physical y extent or increasing bounds, in metres.",
    "z_range": "Physical z extent or increasing bounds, in metres.",
    "epsilon": "Relative permittivity; supported scalar/tensor forms depend on the solver family.",
    "mu": "Relative permeability; supported scalar/diagonal forms depend on the solver family.",
    "background_material": "Bulk Material assigned to unfilled space.",
    "boundary": "Exterior boundary preset (materials.PEC or materials.PMC).",
    "material": "Bulk Material, ideal boundary (PEC/PMC), or supported SIBC assignment.",
    "face_impedances": "Override selected conductor faces with a SurfaceImpedance or GoodConductor. Boxes and rectangular extrusions accept x-, x+, y-, y+, z-, z+. Cylinders and other extrusions accept z caps.",
    "geometry": "Handle returned by add_geometry or a geometry helper.",
    "max_element_size": "Maximum initial element edge length in metres.",
    "resolution": "Initial node count(s); use instead of max_element_size.",
    "wavelength_elements": "Minimum initial elements per local wavelength.",
    "element_order": "Field interpolation order (1 or 2).",
    "geometry_order": "Coordinate mapping degree, 1 (Q1), 2 (Q2, default) or 3 (Q3). Also accepts the Q labels.",
    "quadrature_order": "Polynomial integration degree for finite-element assembly.",
    "solve_options": "Additional keyword arguments forwarded to solve().",
    "num_modes": "Number of modes requested; positive integer.",
    "neff_guess": "Dimensionless complex effective-index search target; None selects automatically.",
    "neff_relative_tolerance": "Relative tolerance on real and imaginary effective-index components under a stronger PML.",
    "neff_absolute_tolerance": "Absolute effective-index tolerance for each component, including near zero.",
    "max_pml_checks": "Maximum fixed-mesh PML strength comparisons per mesh and frequency.",
    "eigensolver_tolerance": "Algebraic eigensolver convergence tolerance.",
    "linear_solver_tolerance": "Algebraic linear-system residual tolerance.",
    "residual_tolerance": "Maximum accepted eigenproblem residual (separate from mesh adaptation).",
    "divergence_tolerance": "Maximum accepted discrete Gauss-law residual.",
    "max_refinements": "Maximum mesh refinements after the initial solve; zero performs one fixed-mesh solve.",
    "adaptive_tolerance": "Relative discretization-residual stopping threshold.",
    "thickness": "PML thickness in metres inside each selected outer face, or 'auto' (one third free-space wavelength).",
    "order": "Polynomial order of the PML stretch profile.",
    "direction": "Propagation direction for solve(), or target face(s) for add_pml().",
    "sigma_max": "PML stretch magnitude; outgoing stretch uses negative imaginary sign.",
    "target_reflection": "Target normal-incidence round-trip field reflection ratio in (0, 1).",
    "component": "Field component to plot (e.g. 'Ey', 'E vector', 'H vector', 'potential').",
    "quantity": "Displayed field quantity: 'real', 'imag', 'magnitude'/'abs', or 'phase' (static fields: 'real' or 'magnitude').",
    "mode": "Zero-based mode index.",
    "case": "Zero-based sweep case index.",
    "block": "Wait for the interactive viewer window to close when true.",
    "path": "HDF5 archive path. Saving is atomic; loading does not run a solver.",
    "frequencies": "Strictly increasing positive frequencies in hertz.",
    "adaptation_frequencies": "Optional sweep frequencies at which to adapt before the highest frequency.",
    "resolve_skin_depth": "Size the exterior of bulk lossy RF domains to at most half an attenuation length.",
    "potential": "Prescribed electric potential in volts.",
    "outer_potential": "Exterior potential in volts; None leaves exterior faces natural (zero normal displacement).",
    "density": "Volume charge density in coulombs per cubic metre.",
    "region": "Geometry primitive or supported boundary name.",
    "shape": "Continuous fem.shapes object in metres.",
    "clip": "Intersect out-of-bounds shapes with the solver domain when true; otherwise raise GeometryError.",
    "name": "Optional label for identification, charges, and diagnostics.",
    "center": "Physical centre coordinates in metres.",
    "radius": "Positive radius in metres.",
    "points": "Ordered polygon vertex coordinates in metres.",
    "material_aware": "Scale initial mesh sizing by local material contrast/wavelength.",
    "dim": "Spatial dimension (1, 2, or 3).",
    "max_elements": "Maximum element budget for adaptive refinement.",
    "observable": "Callable returning a scalar or fixed-shape array from a result; None disables goal stopping.",
    "relative_tolerance": "Allowed relative change per observable component across physical meshes.",
    "absolute_tolerance": "Allowed additive change per observable component (scalar or broadcastable array).",
    "minimum_passes": "Minimum physical mesh solves including the initial solve.",
    "consecutive_checks": "Required consecutive passing physical mesh comparisons.",
    "weights": "Nonnegative relative refinement weight per returned mode (0 excludes a mode; None weights equally).",
    "refinement_region": "Optional physical shape restricting cell-center selection for driven refinement.",
    "marking_strategy": "Cell selection rule: 'growth', 'fraction_of_worst_error', 'fraction_of_elements', or 'bulk'.",
    "marking_fraction": "Fraction in (0, 1] for the error- or element-fraction marking rule.",
    "target_growth": "Target element-count ratio used by growth-based marking.",
    "refinement_factor": "Local edge reduction factor (> 1). 1D uses bisection.",
    "refinement_backend": "'auto' uses MMG with Gmsh fallback; 'gmsh' selects isotropic CAD remeshing.",
    "marking_weights": "Positive multipliers on individual squared residual terms during marking (defaults to 1).",
    "preset": "Initial RF mesh preset, from 'Extremely coarse' through 'Normal' to 'Extremely fine'.",
    "results": "Nonempty sequence of completed periodic mode sets in sweep order.",
    "number": "Zero-based mode index.",
    "backend": DIRECT_BACKEND_DESCRIPTION,
    "anisotropic": "Use a directional MMG metric from local residual gradients in nonperiodic 2D and 3D.",
    "minimum_quality": "Optional lower bound on candidate simplex mean-ratio quality.",
    "max_growth": "Optional maximum candidate-to-previous element-count ratio.",
    "stagnation_window": "Consecutive insufficient residual reductions before stopping; None disables.",
    "minimum_reduction": "Minimum fractional residual reduction per pass for the stagnation check.",
    "pml_tolerance": "Relative observable tolerance when doubling PML layers; defaults to adaptive_tolerance.",
    "max_pml_refinements": "Maximum PML shell doublings within the overall refinement budget.",
    "pml_observable": "Optional callable returning a finite scalar or array for the PML convergence check.",
    "geometry_tolerance": "Target chord sagitta on curved CAD boundaries in metres; None uses curvature sizing.",
    "max_dofs": "Maximum candidate field-space DOF budget before eliminating boundary DOFs.",
    "pml_layers": "Number of mesh layers across each PML thickness.",
    "boundary_refinement": "Boundary mesh-size multiplier in (0, 1]; None disables boundary refinement.",
    "boundary_refinement_width": "Transition width in metres for boundary refinement; None uses the mesher default.",
    "interface_refinement": "Material-interface mesh-size multiplier in (0, 1]; None disables interface refinement.",
    "interface_refinement_width": "Transition width in metres for interface refinement; None uses the mesher default.",
    "dense_limit": "Largest system dimension allowed for dense eigensolution.",
    "dense_linearization_limit": "Largest linearized eigenproblem dimension allowed for dense eigensolution.",
    "eigensolver": "Eigenproblem algorithm: 'auto', 'dense', or 'sparse'.",
    "factor": "Mesh refinement factor greater than one.",
    "polarization": "2D polarization: 'TE', 'TM', or 'both' (for result filtering, 'TE' or 'TM').",
    "transition_width": "Distance in metres over which local mesh sizing transitions to background size.",
    "propagation_ratio_tolerance": "Minimum real-power fraction used to classify a mode as propagating.",
    "tracking": "Use True for defaults or pass fem.ModeTracking(...). Follows field branches across solves or a sweep.",
    "selection": "Physical mode filters set by fem.ModeSelection(...). Use this in place of separate direction, power ratio and PML limits.",
    "reference": "Previous mode set, including a result from fem.load. Implies tracking. Driven antenna solves and sweeps take a mapping from port names to mode sets.",
    "mode_id": "Nonnegative branch ID, independent of the mode's position in this result.",
    "polarization_axis": "Optional real two-vector for the first channel of a fundamental pair, in the remaining Cartesian axes in order.",
    "rank": "One-based numerical port channel.",
    "max_pml_fraction": "Maximum permitted modal PML energy fraction; None disables PML-mode filtering.",
    "ncv": "Arnoldi subspace dimension; None selects automatically.",
    "max_iterations": "CPU: maximum ARPACK iterations. GPU: maximum Arnoldi operator applications (None allows 13 cycles).",
    "random_seed": "Seed for reproducible eigensolver starting vectors.",
}

TYPES = {
    "absolute_tolerance": "float | array-like",
    "adaptation_frequencies": "Sequence[float] | None",
    "adaptive_tolerance": "float | None",
    "amplitude": "float",
    "anisotropic": "bool",
    "axis": "Literal['x', 'y', 'z']",
    "backend": "str",
    "block": "bool",
    "cad_point_size": "float | None",
    "case": "int",
    "center": "tuple[float, ...]",
    "clip": "bool",
    "component": "str | None",
    "connect": "bool | None",
    "reference": "Mode set or port mapping or None",
    "mode_id": "int",
    "polarization_axis": "array-like | None",
    "microstrip": "bool",
    "consecutive_checks": "int",
    "cross_section": "Shape",
    "density": "float",
    "direction": "str | Sequence[float]",
    "directions": "array-like",
    "distance": "float | Literal['auto']",
    "electric_vector": "tuple[float, float, float]",
    "element_order": "int",
    "geometry_order": "int | str",
    "epsilon": "float | complex | array-like",
    "face_impedances": "Mapping[str, SurfaceImpedance | GoodConductor] | None",
    "frequencies": "Sequence[float]",
    "frequency": "float",
    "gap": "Box | Cylinder",
    "geometry": "Handle | Shape | str",
    "geometry_tolerance": "float | None",
    "impedance": "float",
    "marking_fraction": "float | None",
    "marking_strategy": "str | None",
    "marking_weights": "Mapping[str, float] | None",
    "material": "MaterialAssignment",
    "max_dofs": "int | None",
    "max_element_size": "float | None",
    "max_elements": "int | None",
    "max_growth": "float | None",
    "max_pml_refinements": "int",
    "max_refinements": "int",
    "minimum_passes": "int",
    "minimum_quality": "float | None",
    "minimum_reduction": "float",
    "mode": "int",
    "mu": "float | complex | array-like",
    "name": "str | None",
    "num_modes": "int | None",
    "number": "int",
    "observable": "Callable | None",
    "order": "int",
    "path": "str | PathLike",
    "phase_deg": "float",
    "pml_layers": "int",
    "pml_observable": "Callable | None",
    "pml_thickness": "float | None",
    "pml_tolerance": "float | None",
    "points": "Sequence[tuple[float, float]]",
    "polarization": "str",
    "port": "str",
    "position": "float",
    "potential": "float",
    "preset": "str | None",
    "quadrature_order": "int",
    "quantity": "str | None",
    "radius": "float",
    "refinement_backend": "str | None",
    "refinement_factor": "float | None",
    "refinement_region": "Shape | None",
    "relative_tolerance": "float | array-like",
    "resolve_skin_depth": "bool",
    "results": "Sequence[PeriodicModeSet]",
    "shape": "Shape",
    "show": "bool",
    "sigma_max": "float | Literal['auto'] | None",
    "solve_options": "**kwargs",
    "stagnation_window": "int | None",
    "target_growth": "float",
    "thickness": "float | Literal['auto']",
    "tolerance": "float | None",
    "wavelength_elements": "int | None",
    "weights": "Sequence[float] | None",
    "x_range": "float | tuple[float, float]",
    "y_range": "float | tuple[float, float]",
    "z_range": "float | tuple[float, float]",
}

EXPORT_SUMMARIES = {
    "EigenfrequencySolver2D": "Scalar TE/TM eigenfrequencies in the x-z plane.",
    "EigenfrequencySolver3D": "Full-vector Maxwell eigenfrequencies.",
    "EigenfrequencyMode": "One complex resonance and its sampled physical fields.",
    "EigenfrequencyModes": "Resonances at one Bloch wavevector.",
    "EigenfrequencySweep": "Wavevector-ordered cases sharing one final mesh.",
    "SampledGap": "Gap edges and their reduced wavevectors.",
    "AntennaResult": "Single-frequency 3D driven result with S-parameters, fields, currents, and far-field evaluation.",
    "AntennaSolver3D": "3D driven antenna and multiport solver with waveguide and discrete ports.",
    "AntennaSweep": "Frequency-ordered collection of ``AntennaResult`` cases sharing an adapted mesh.",
    "ElectrostaticResult": "Static solution exposing potential, E/D fields, energy, and conductor charges.",
    "ElectrostaticSolver": "1D, 2D, and 3D continuous-Lagrange electrostatic solver.",
    "ElectrostaticsError": "Package-specific base error for ``fem.electrostatics`` (subclass of ``FEMError``).",
    "Mode": "Single guided waveguide eigenmode (``neff``, ``beta``, ``alpha``, ``fields``, ``residual``).",
    "ModeSet": "Collection of waveguide modes at one frequency with plotting, saving, and filtering.",
    "ModeSolver1D": "1D x-stratified waveguide mode solver (TE/TM).",
    "ModeSolver2D": "2D full-vector cross-section waveguide mode solver with SIBC, PML, and tracking.",
    "NotDiscretizedError": "Raised when mesh-dependent properties are accessed before ``mesh()``.",
    "PeriodicMode": "Single Floquet-Bloch eigenmode with periodic envelope fields and PML diagnostics.",
    "PeriodicModeSet": "Collection of periodic modes at one frequency with plotting, saving, and filtering.",
    "PeriodicModeSolver2D": "2D (x, z) periodic unit-cell Bloch mode solver (TE, TM, or both).",
    "PeriodicModeSolver3D": "3D (x, y, z) full-vector tetrahedral periodic unit-cell Bloch mode solver.",
    "PeriodicModesError": "Package-specific base error for ``fem.periodic`` (subclass of ``FEMError``).",
    "PeriodicSampledFields": "Read-only sampled periodic field envelopes on the physical mesh.",
    "PeriodicSweepResult": "Frequency-ordered sweep of periodic mode sets with lazy HDF5 case loading.",
    "RadiationPattern": "Far-field electric amplitude (V), intensity (W/sr), directivity, gain, and realized gain.",
    "SampledFields": "Read-only sampled waveguide E/H fields on the physical mesh.",
    "ScatteringResult": "2D or 3D plane-wave scattering result with fields, RCS, surface currents, and VTK export.",
    "ScatteringSolver2D": "2D plane-wave scattering solver (TE/Hz or TM/Ez) with Cartesian PML and NF2FF.",
    "ScatteringSolver3D": "3D full-vector tetrahedral plane-wave scattering solver with PML, NF2FF, and VTK export.",
    "StaleDiscretizationError": "Raised when a mesh no longer matches the current geometry revision.",
    "WaveguideModesError": "Package-specific base error for ``fem.waveguide`` (subclass of ``FEMError``).",
    "WaveguideSweepResult": "Frequency-ordered sweep of waveguide mode sets with dispersion plotting and lazy HDF5 case loading.",
}

FAMILY_OVERVIEW = {
    "fem.eigenfrequency": (
        "Cavity and Bloch resonances with frequency-independent complex diagonal materials and Cartesian PML.",
        "Optional uniform refinement with max_refinements=0 by default.",
        "a PyVista plotter for physical electric or magnetic vectors or Cartesian components",
    ),
    "fem.electrostatics": (
        "Static electric potential, fields, charges, and energies in 1D, 2D, and 3D. "
        "Permittivity accepts a positive scalar, positive diagonal, or real symmetric positive-definite tensor.",
        "``max_refinements=2``, ``adaptive_tolerance=0.05``.",
        "a PyVista plotter in 3D or a Matplotlib Figure in 1D/2D",
    ),
    "fem.waveguide": (
        "Guided and leaky eigenmodes propagating as ``exp(+i*omega*t - i*beta*z)`` in 1D and 2D cross-sections. "
        "Supports scalar and diagonal passive materials, PEC/PMC walls, transverse PMLs, and 2D SIBC conductors.",
        "``max_refinements=2``, ``adaptive_tolerance=0.05``.",
        "a PyVista plotter for ``'E vector'``/``'H vector'`` views or a Matplotlib Figure for scalar views",
    ),
    "fem.periodic": (
        "Complex Floquet-Bloch modes propagating as ``exp(+i*omega*t - i*beta*z)`` in 2D and 3D periodic unit cells. "
        "Supports scalar and diagonal passive materials, PEC/PMC walls, and transverse PMLs.",
        "``max_refinements=2``, ``adaptive_tolerance=0.05``.",
        "a PyVista plotter for ``'E vector'``/``'H vector'`` views or a Matplotlib Figure for scalar views",
    ),
    "fem.scattering": (
        "Plane-wave scattering and bistatic RCS in vacuum for 2D TE/TM and 3D targets surrounded by a Cartesian PML. "
        "Supports passive isotropic bulk materials, PEC, constant surface impedance, and good-conductor SIBC.",
        "``max_refinements=8``, ``adaptive_tolerance=0.02`` (plus automatic PML layer-doubling checks).",
        "a PyVista plotter for 3D or full vector views, or a Matplotlib Figure for 2D planar fields and RCS",
    ),
    "fem.antenna": (
        "Driven 3D antennas and multiport RF structures fed by numerical waveguide ports and discrete gap feeds. "
        "Supports passive isotropic bulk materials, PEC, constant surface impedance, and good-conductor SIBC.",
        "``max_refinements=8``, ``adaptive_tolerance=None`` (uses a residual tolerance of 0.02 by default). "
        "Use ``configure_s_parameter_convergence`` to check complex S-parameter changes.",
        "a Matplotlib Figure for S-parameters or a PyVista plotter for 3D fields, currents, and patterns",
    ),
}

RESULT_ATTRIBUTES = {
    "fem.eigenfrequency": [
        ("``mode.frequency``", "complex Hz", "Resonance and temporal decay with positive imaginary part for loss."),
        ("``mode.quality_factor``", "float", "Total Q from the complex pole."),
        ("``mode.fields``", "sampled fields", "Physical E and H at cell centers."),
        ("``mode.mode_id``", "int or None", "Tracked branch through a k-point sweep. The index still gives spectral rank. A shared span has ``branch_ids`` in the mode metadata."),
        ("``mode.pml_frequency_change``", "complex Hz or None", "Pole change under the PML strength check."),
    ],
    "fem.electrostatics": [
        ("``potential``", "1D float array (V)", "Nodal electric potential; ``potential_coefficients`` holds the full FE vector."),
        ("``electric_field`` / ``displacement_field``", "float array (V/m, C/m²)", "Recovered nodal E and D field arrays."),
        ("``element_electric_field`` / ``element_displacement_field``", "float array (V/m, C/m²)", "Cell-centre E and D field arrays."),
        ("``conductor_charges``", "Mapping[str, float]", "Mapping from named electrodes to induced charge (C/m² in 1D, C/m in 2D, C in 3D)."),
        ("``energy``", "float", "Stored electrostatic energy (J/m² in 1D, J/m in 2D, J in 3D)."),
        ("``mesh_data`` / ``solve_info``", "MeshSnapshot / Mapping", "Read-only mesh view, algebraic residual (``residual_norm``), and adaptive history."),
    ],
    "fem.waveguide": [
        ("``modes[i]`` / ``modes.neff`` / ``modes.beta``", "Mode / complex arrays", "Zero-based mode access, dimensionless complex effective index, and propagation constant (rad/m)."),
        ("``mode.alpha`` / ``mode.residual``", "float", "Amplitude attenuation ``-Im(beta)`` (Np/m) and algebraic eigenproblem residual."),
        ("``mode.fields``", "SampledFields", "Sampled E (V/m) and H (A/m) components (``Ex``, ``Ey``, ``Ez``, ``Hx``, ``Hy``, ``Hz``)."),
        ("``mode.metadata``", "Mapping", "Tracking diagnostics and symmetry fields when available. The branch ID ``mode.mode_id`` can be absent for an unresolved subspace."),
        ("``sweep.frequencies`` / ``sweep.neff``", "float array / tuple of complex arrays", "Ascending frequencies (Hz) and one effective-index array per case. HDF5 sweeps load cases lazily."),
        ("``mesh_data`` / ``solve_info``", "MeshSnapshot / Mapping", "Read-only mesh view, PML convergence flags, and adaptive refinement history."),
    ],
    "fem.periodic": [
        ("``modes[i]`` / ``modes.neff`` / ``modes.beta``", "PeriodicMode / complex arrays", "Zero-based Bloch mode access, complex effective index, and propagation constant (rad/m)."),
        ("``mode.native_neff`` / ``mode.native_fields``", "complex / sampled envelope", "Index and envelope in the gauge of the finite-element coefficients and pencil residual."),
        ("``mode.alpha`` / ``mode.pml_fraction`` / ``mode.residual``", "float", "Attenuation ``-Im(beta)`` (Np/m), PML energy fraction, and QEP residual."),
        ("``mode.fields``", "PeriodicSampledFields", "Sampled periodic field envelopes (Bloch phase ``exp(-i*beta*z)`` is stored separately)."),
        ("``mode.mode_id``", "int or None", "Field identity in a tracked sweep. An unresolved span lists ``branch_ids`` in the mode metadata."),
        ("``mode.period`` / ``mode.bloch_multiplier``", "float / complex", "Unit-cell period (m) and Floquet multiplier ``exp(-i*beta*L)``."),
        ("``sweep.frequencies`` / ``sweep.neff``", "float array / tuple of complex arrays", "Ascending frequencies (Hz) and one effective-index array per case. HDF5 sweeps load cases lazily."),
        ("``mesh_data`` / ``solve_info``", "MeshSnapshot / Mapping", "Read-only mesh view, PML convergence flags, and adaptive refinement history."),
    ],
    "fem.scattering": [
        ("``incident`` / ``scattered`` / ``total``", "complex array", "2D nodal Hz/Ez or 3D cell-centre E vectors with shape ``(tetrahedra, 3)`` (V/m)."),
        ("``incident_transverse`` / ``scattered_transverse`` / ``total_transverse``", "complex array (2D)", "Triangle-centre transverse (x, y) field vectors (Et for TE, Ht for TM)."),
        ("``incident_h`` / ``scattered_h`` / ``total_h``", "complex array (3D)", "Cell-centre magnetic field vectors with shape ``(tetrahedra, 3)`` (A/m)."),
        ("``surface_current`` / ``surface_current_vertices``", "complex array (3D)", "Mean or per-corner conductor surface current vectors on PEC/SIBC facets (A/m)."),
        ("``frequency`` / ``polarization`` / ``direction``", "float / str / array", "Operating frequency (Hz), polarization, and unit propagation direction."),
        ("``mesh_data`` / ``solve_info``", "MeshSnapshot / Mapping", "Read-only mesh view (including ``nf2ff_bounds``) and physical/PML refinement history."),
    ],
    "fem.antenna": [
        ("``s_parameters`` / ``active_s_parameters``", "complex arrays", "Multiport S-matrix (rows receive, columns launch) and active reflection ``(Sa)_i / a_i``."),
        ("``modal_s_parameters`` / ``channels`` / ``outgoing``", "dict / tuple / dict", "Outgoing rows for all retained propagating modes, ``(port, mode)`` ordering, and coherent waves."),
        ("``port_modes[name]``", "ModeSet", "Native port eigenpairs and the transformation from channels to native modes. Use ``channel_fields(rank)`` for the physical channel at the reference plane."),
        ("``port_voltage`` / ``port_current``", "dict[str, complex]", "Peak complex terminal voltage (V) and current (A) at each discrete gap port."),
        ("``radiated_power`` / ``accepted_power`` / ``incident_power``", "float (W)", "Integrated NF2FF radiated power, net port accepted power, and total incident power."),
        ("``electric_field`` / ``magnetic_field`` / ``surface_current``", "complex arrays", "Cell-averaged E (V/m), H (A/m), and conductor surface currents (A/m)."),
        ("``RadiationPattern`` (from ``far_field``)", "dataclass", "``electric`` (V), ``intensity`` (W/sr), ``directivity``, ``gain``, and ``realized_gain``."),
        ("``sweep.frequencies`` / ``sweep.s_parameters``", "float / complex arrays", "Ascending sweep frequencies (Hz) and stacked S-parameter tensor."),
        ("``mesh_data`` / ``solve_info``", "MeshSnapshot / dict", "Read-only mesh view (including ``nf2ff_bounds``) and physical/PML refinement history."),
    ],
}


def section(name, character="-"):
    return name + "\n" + character * len(name) + "\n\n"


def _clean_annotation(text):
    text = str(text)
    if text.startswith("<class '") and text.endswith("'>"):
        text = text[8:-2]
    text = text.replace("typing.", "").replace("fem.tracking.api.", "").replace("fem.common.pml.", "").replace("fem.common.shapes.", "")
    text = re.sub(r"Union\[(.+),\s*NoneType\]", r"\1 | None", text)
    text = re.sub(r"Union\[(.+)\]", lambda m: " | ".join(part.strip() for part in m.group(1).split(",")), text)
    text = text.replace("NoneType", "None")
    return text.strip("'\"")


def _clean_default(value):
    if value is inspect.Parameter.empty:
        return "—"
    rendered = repr(value)
    if rendered.startswith("Material(name='vacuum'"):
        return "materials.vacuum"
    if rendered.startswith("IdealBoundary(name='PEC'"):
        return "materials.PEC"
    return rendered


def _format_signature(name, parameters):
    parts = []
    kw_only_started = False
    for p in parameters:
        if p.kind == inspect.Parameter.KEYWORD_ONLY and not kw_only_started:
            parts.append("*")
            kw_only_started = True
        prefix = "**" if p.kind == inspect.Parameter.VAR_KEYWORD else "*" if p.kind == inspect.Parameter.VAR_POSITIONAL else ""
        if p.default is inspect.Parameter.empty:
            parts.append(f"{prefix}{p.name}")
        else:
            parts.append(f"{prefix}{p.name}={_clean_default(p.default)}")
    return f"{name}({', '.join(parts)})"


def entry(name, obj, returned, descriptions=None):
    signature = inspect.signature(obj)
    parameters = [p for p in signature.parameters.values() if p.name not in ("self", "cls")]
    result = section(f"``{name}``", "~")
    result += ".. code-block:: python\n\n    " + _format_signature(name, parameters) + "\n\n"
    doc = inspect.getdoc(obj)
    if doc:
        first = doc.split("\n\n", 1)[0].replace("\n", " ")
        first = re.sub(r"(?<!`)\|([^|`\n]+)\|(?!`)", r"``|\1|``", first)
        if not any(s in first for s in (":meth:", "legacy", "compatibility")):
            result += first + "\n\n"
    if parameters:
        result += (
            ".. list-table:: Arguments\n"
            "   :header-rows: 1\n"
            "   :widths: 18 20 12 16 34\n\n"
            "   * - Argument\n"
            "     - Type\n"
            "     - Required\n"
            "     - Default\n"
            "     - Meaning\n"
        )
        for p in parameters:
            if p.annotation is not inspect.Parameter.empty:
                annotation = _clean_annotation(p.annotation)
            elif p.name in TYPES:
                annotation = TYPES[p.name]
            elif p.default is not inspect.Parameter.empty and p.default is not None:
                annotation = type(p.default).__name__
            else:
                annotation = "object"
            default = _clean_default(p.default)
            meaning = (descriptions or {}).get(p.name) or DESCRIPTIONS[p.name]
            required = p.default is inspect.Parameter.empty and p.kind != inspect.Parameter.VAR_KEYWORD
            result += (
                f"   * - ``{p.name}``\n"
                f"     - ``{annotation}``\n"
                f"     - {'Yes' if required else 'No'}\n"
                f"     - ``{default}``\n"
                f"     - {meaning}\n"
            )
        result += "\n"
    return result + "Returns: " + returned + ".\n\n"


def _table(title, headers, rows, widths=None):
    out = f".. list-table:: {title}\n   :header-rows: 1\n"
    if widths:
        out += f"   :widths: {widths}\n"
    out += "\n"
    out += "   * - " + "\n     - ".join(headers) + "\n"
    for row in rows:
        out += "   * - " + "\n     - ".join(row) + "\n"
    return out + "\n"


def render_references():
    inventory = json.loads((ROOT / "tests/public_api.json").read_text())
    fem_load = import_module("fem").load
    for package, spec in inventory.items():
        module = import_module(package)
        family = package.split(".")[1]
        summary_text, adaptive_text, plot_result_type = FAMILY_OVERVIEW[package]
        solve_methods = "``solve()``"
        if any("sweep" in methods for methods in spec["solvers"].values()):
            solve_methods += " or ``sweep()``"

        out = section(f"{package} API reference", "=")
        out += ".. contents:: On this page\n   :local:\n   :depth: 2\n\n"
        out += (
            f"Version {__version__}. For guided walkthroughs and complete examples, see the "
            f"`{family} solver guide <../solvers/{family}.rst>`_. Shared materials, shapes, "
            f"constants, and errors are documented in the `common API <common.rst>`_, and "
            f"adaptive refinement options in the `adaptivity API <adaptivity.rst>`_.\n\n"
        )

        out += section("Overview and conventions")
        out += (
            f"{summary_text}\n\n"
            "- **Units and keywords:** Lengths are in metres, frequencies in hertz, and constitutive values are relative. "
            "Solver configuration uses keyword arguments.\n"
            "- **Lifecycle:** Call ``mesh()`` to discretize (or let ``solve()`` build the mesh automatically), "
            f"{solve_methods} to compute results, and ``show()``, ``plot()``, or ``save(path)`` explicitly. "
            "Geometry edits invalidate ``mesh_data`` and ``result``; remeshing invalidates ``result``.\n"
            f"- **Adaptive defaults:** {adaptive_text}\n"
            f"- **Plotting and display:** ``plot()`` returns {plot_result_type} without opening a window. "
            "With the ``viewer`` extra, ``show(block=True)`` opens the interactive viewer and waits until closed (``block=False`` returns immediately).\n"
            f"- **Persistence:** ``save(path)`` writes an atomic ``fem-results`` HDF5 archive (schema ``{SCHEMA}``). "
            "Reopen any saved archive with ``fem.load(path)`` without re-solving.\n\n"
        )

        out += section("Supported exports")
        out += _table(
            f"Exports from {package}",
            ("Symbol", "Role"),
            [(f"``{name}``", EXPORT_SUMMARIES[name]) for name in spec["exports"]],
            widths="28 72",
        )

        if package in ("fem.scattering", "fem.antenna"):
            descriptions = {
                "direction": "Cartesian propagation direction, normalized internally.",
                "directions": "Cartesian observation directions, one per row.",
                "electric_vector": "Real incident electric polarization perpendicular to propagation.",
                "polarization": "TE (Hz) or TM (Ez) relative to the invariant z axis.",
                "pml_thickness": "Exterior PML thickness per side in metres; None uses one third free-space wavelength.",
                "pml_layers": "Number of mesh layers normal to each face of the physical box.",
                "distance": "Inset in metres from each PML interface, or 'auto' for wavelength-based vacuum clearance.",
                "backend": DIRECT_BACKEND_DESCRIPTION,
                "quantity": "Real part, imaginary part, or magnitude.",
                "path": "HDF5 path for save(), or .vtm path for export_vtk().",
                "component": "Incident, total, or scattered field ('Et'/'Hz' in 2D TE, 'Ez'/'Ht' in 2D TM, 'E'/'H' in 3D, 'Total E vector'/'Total H vector'), 'RCS', or 'Surface current' (3D).",
                "material": "Passive isotropic bulk Material, PEC, SurfaceImpedance, or GoodConductor.",
                "refinement_factor": "Divide marked element diameters by this factor (> 1) to set local target lengths.",
                "marking_weights": "Positive multipliers on local squared residual terms (all terms default to 1).",
            }
            returns = {
                "configure_goal_convergence": "None",
                "configure_adaptivity": "None",
                "mesh": "the physical mesh",
                "solve": "a ``ScatteringResult``",
                "add_geometry": "None",
                "add_mesh_refinement": "None",
                "add_pml": "the ``PMLSpec`` profile",
                "add_nf2ff": "None",
                "show": "the interactive viewer window",
                "plot": plot_result_type,
                "vtk_datasets": "a VTK multiblock dataset",
                "radar_cross_section": "an array of scattering widths (m, 2D) or areas (m², 3D)",
                "save": "the written HDF5 ``Path``",
                "export_vtk": "the written ``.vtm`` ``Path``",
            }
            if family == "antenna":
                descriptions.update(
                    domain_frequency="Positive frequency in hertz for automatic box and absorber sizing. Omit to use frequency. Only available with automatic ranges.",
                    pml_distance="Vacuum gap from every side of the model to the PML in metres. Defaults to a quarter wavelength at the sizing frequency. Only available with automatic ranges.",
                    pml_thickness="Exterior PML thickness per side in metres. None or 'auto' uses one third wavelength at the sizing frequency.",
                    adaptive_tolerance="Physical residual tolerance. With None, the default is 0.02. If S-parameter convergence is configured, its tolerance also supplies the default PML tolerance.",
                    name="Unique port name.",
                    axis="Waveguide or feed axis ('x', 'y', or 'z').",
                    position="Reference plane coordinate in metres along the guide axis.",
                    cross_section="2D ``fem.shapes`` object selecting the conforming port aperture.",
                    microstrip="Use a rectangular window on an unshielded board edge. Place one edge on ground and include the strip, substrate and additional air.",
                    num_modes="Retained termination mode count; None defaults to the selected mode rank.",
                    mode="One-based effective-index rank of the launched mode.",
                    gap="``Box`` or ``Cylinder`` spanning the two feed conductors along the port axis.",
                    impedance="Positive real reference impedance in ohms.",
                    amplitude="Incident power-wave magnitude in square roots of watts.",
                    phase_deg="Phase in degrees for the drive or displayed vector phasor.",
                    port="Name of a configured waveguide port.",
                    tolerance="Maximum absolute complex S-matrix entry change between physical meshes; None restores residual convergence.",
                    cad_point_size="Optional CAD vertex edge length in metres, capped by wavelength, material, and feed-gap sizing.",
                    minimum_passes="Minimum physical mesh solves including the initial solve.",
                    consecutive_checks="Required consecutive physical mesh changes below tolerance.",
                    path="Destination HDF5 archive path.",
                    quantity="Network magnitude (dB) or phase (deg); real or imaginary vector field.",
                    component="'S-parameters', 'Total E', 'Total H', 'Surface current', 'Directivity', 'Gain', or 'Realized gain'.",
                )
                returns.update(
                    solve="an ``AntennaResult``",
                    sweep="an ``AntennaSweep``",
                    configure_s_parameter_convergence="None",
                    add_waveguide_port="None",
                    add_discrete_port="None",
                    solve_port_modes="a 2D waveguide ``ModeSet``",
                    show_port_modes="the 2D waveguide mode viewer",
                    set_excitation="None",
                    far_field="a ``RadiationPattern``",
                )

            out += section("Solver construction and operations")
            for cls_name, methods in spec["solvers"].items():
                cls = getattr(module, cls_name)
                for method in methods:
                    if method == "__init__":
                        ctor_desc = descriptions.copy()
                        if family == "antenna":
                            for axis in "xyz":
                                ctor_desc[f"{axis}_range"] = f"Total {axis} extent or increasing bounds in metres, including the PML."
                        out += entry(cls_name, cls, f"a configured ``{cls_name}``", ctor_desc)
                    else:
                        method_desc = descriptions.copy()
                        if family == "antenna" and method == "add_geometry":
                            method_desc["shape"] = "Solid in metres or a two-sided ``fem.shapes.Sheet``. Use PEC, SurfaceImpedance or GoodConductor on a sheet."
                        if method == "add_pml":
                            method_desc["direction"] = "One exterior face, an axis pair, or 'all' exterior faces."
                            if family == "antenna":
                                method_desc["direction"] += " Automatic ranges require 'all'."
                                method_desc["thickness"] = "PML thickness per side in metres. 'auto' uses one third wavelength at the sizing frequency."
                        out += entry(f"{cls_name}.{method}", getattr(cls, method), returns[method], method_desc)

            out += section("Returned results")
            for cls_name, methods in spec["results"].items():
                cls = getattr(module, cls_name)
                for method in methods:
                    out += entry(f"{cls_name}.{method}", getattr(cls, method), returns[method], descriptions)
        else:
            out += section("Solver construction and operations")
            for solver, methods in spec["solvers"].items():
                cls = getattr(module, solver)
                for method in methods:
                    name = solver if method == "__init__" else f"{solver}.{method}"
                    obj = cls if method == "__init__" else getattr(cls, method)
                    returned = {
                        "__init__": f"a configured ``{solver}``",
                        "configure_adaptivity": "None",
                        "configure_goal_convergence": "None",
                        "configure_mode_refinement": "None",
                        "mesh": "the initial mesh stored in ``mesh_data``",
                        "refine": "the refined mesh stored in ``mesh_data``",
                        "remove": "None",
                        "set_boundary": "None",
                        "set_potential": "the prescribed-potential assignment",
                        "add_charge_density": "the volume charge assignment",
                        "solve": "the typed result stored in ``result``",
                        "show": "the interactive viewer window",
                        "sweep": "a frequency-ordered sweep result",
                    }.get(method, "the configured geometry handle")
                    descriptions = {}
                    if package == "fem.eigenfrequency":
                        descriptions.update(
                            periodic_axes="Axes with paired Bloch faces, in reduced wavevector order.",
                            kpoint="Reduced reciprocal coordinates. Defaults to the zone center.",
                            kpoints="Matrix of reduced reciprocal coordinates in path or grid order.",
                            phase_rad="Phase advance in radians keyed by periodic axis.",
                            target_frequency="Optional real shift target in Hz. Omit for lowest bands.",
                            check_pml="Compare the complex pole with a 35 percent stronger PML.",
                            pml_tolerance="Relative convergence tolerance for oscillation and damping.",
                            adaptive_tolerance="Relative mesh-to-mesh tolerance for real and imaginary frequency.",
                            thickness="PML thickness inside each selected face, in metres.",
                            sigma_max="Dimensionless stretch strength. None uses the target frequency.",
                            direction="Nonperiodic face, axis pair, or all nonperiodic faces.",
                            polarization="TE (Ey), TM (Hy), or both.",
                        )
                        if method == "sweep":
                            returned = "a wavevector-ordered EigenfrequencySweep"
                            descriptions["max_refinements"] = "Zero uses the current mesh. A positive budget allows one shared update with first, or up to the requested number with all."
                            descriptions["refinement_policy"] = "Use 'first' to check the first wavevector or 'all' to compare every sampled mode across shared meshes."
                        elif method == "add_pml":
                            returned = "the configured PML profile"
                    elif package == "fem.electrostatics":
                        descriptions["marking_fraction"] = "Fraction of squared error indicators marked for refinement."
                        descriptions["backend"] = DIRECT_BACKEND_DESCRIPTION
                        descriptions["material"] = "Bulk dielectric Material or materials.PEC with a prescribed potential."
                        if method == "set_potential":
                            descriptions["geometry"] = "A PEC handle, a shape, or a named outer face."
                            descriptions["name"] = "Optional label for charge queries. A PEC handle uses its existing name."
                        elif method == "add_charge_density":
                            descriptions["geometry"] = "A dielectric handle or a shape."
                    elif method == "set_boundary":
                        descriptions["material"] = "Exterior wall preset (materials.PEC or materials.PMC)."
                    elif method == "add_mesh_refinement":
                        returned = "the local mesh-refinement specification"
                    elif method == "add_pml" and package in ("fem.waveguide", "fem.periodic"):
                        returned = "the configured transverse ``PMLSpec`` profile"
                        descriptions.update(
                            thickness="Width in metres, or 'auto' (up to one third background wavelength, limited by clearance).",
                            sigma_max="'auto' tunes strength from target_reflection and checks modal convergence; None picks 'auto' for automatic thickness and 5.0 for numeric thickness.",
                            target_reflection="Normal-incidence round-trip field amplitude in (0, 1) used to initialize automatic strength.",
                            direction="Transverse face (e.g. 'x+'), axis pair, or 'all' transverse faces.",
                        )
                    elif solver == "ModeSolver1D" and method == "solve":
                        descriptions["direction"] = "Select the forward root by real longitudinal power outside the PML, or decay in +z when evanescent."
                    out += entry(name, obj, returned, descriptions)

            out += section("Returned results")
            for kind, methods in spec["results"].items():
                cls = getattr(module, kind)
                for method in methods:
                    out += entry(
                        f"{kind}.{method}",
                        getattr(cls, method),
                        {
                            "save": "the written HDF5 ``Path``",
                            "plot": plot_result_type,
                            "show": "the interactive viewer window",
                            "mode": "the selected mode",
                            "by_id": "the native mode for a resolved branch. Raises KeyError when missing or unresolved",
                            "branch_fields": "phase-aligned fields for a branch, using the transported basis in a shared span",
                            "branch": "a tuple of native modes in sweep order, with None for missing or unresolved branches",
                            "channel_fields": "the reference-plane ``SampledFields`` for a numerical waveguide port",
                            "by_polarization": "a filtered mode collection",
                            "from_results": "a ``PeriodicSweepResult``",
                            "plot_dispersion": "a Matplotlib Figure",
                            "conductor_charge": "induced conductor charge (C/m² in 1D, C/m in 2D, C in 3D)",
                        }.get(method, "the requested result data"),
                    )

        out += section("Result attributes and diagnostics")
        out += _table(
            "Key result properties",
            ("Attribute", "Type / units", "Meaning"),
            RESULT_ATTRIBUTES[package],
            widths="28 22 50",
        )

        if package in ("fem.waveguide", "fem.periodic", "fem.eigenfrequency", "fem.antenna"):
            out += section("Field tracking")
            out += (
                "Set ``tracking=True`` to use defaults or pass ``fem.ModeTracking(...)``. "
                "A ``reference`` enables tracking automatically. A saved case from ``fem.load`` "
                "can supply the reference. ``mode.mode_id`` identifies a branch. "
                "``mode.tracking`` exposes status, overlaps, cluster ID and size, branch IDs, phase and symmetry labels. "
                "Use ``branch_fields(mode_id)`` to retrieve the Procrustes frame in a shared subspace.\n\n"
            )
            out += _table(
                "fem.ModeTracking keyword arguments", ("Key","Default","Meaning"),
                [
                    ("``overlap_threshold``","``0.5``","Minimum squared individual or worst principal cosine in (0, 1]."),
                    ("``degeneracy_tolerance``","``'auto'``","Initial cluster diameter of 1e-4 for linear and 1e-5 for quadratic elements, scaled by the larger of one and the spectral magnitude. A positive number fixes the search window."),
                    ("``phase_alignment``","``True``","Align the scalar phase of matched fields for the viewer and branch_fields."),
                    ("``symmetry``","``'auto'``","ModeSolver2D checks Cinfv and C1v through C8v. Pass None to skip symmetry or require a verified group by name."),
                    ("``symmetry_tolerance``","``0.25``","Maximum sampled symmetry residual for ModeSolver2D."),
                ], widths="27 13 60",
            )
        if package in ("fem.waveguide","fem.periodic","fem.antenna"):
            out += _table(
                "fem.ModeSelection keyword arguments", ("Key","Default","Meaning"),
                [
                    ("``direction``","``'forward'``","Forward includes right-decaying modes. Backward includes left-decaying modes. All includes indeterminate roots. The 1D scalar solver and numerical ports support forward only."),
                    ("``propagating_only``","``False``","Exclude evanescent and indeterminate roots."),
                    ("``propagation_ratio_tolerance``","``1e-3``","Minimum absolute ratio of real to complex power magnitude."),
                    ("``max_pml_fraction``","``0.5``","Upper bound on the energy-like fraction in the PML. None disables this bound."),
                    ("``max_pml_growth``","``1.1``","Maximum outer-to-inner RMS field ratio at excited PML faces. None disables this bound."),
                    ("``brillouin_zone``","``'first'``","Periodic propagation only. Search one reciprocal interval and report the index and envelope in the first zone. Use 'extended' for a particular spatial harmonic."),
                ], widths="30 13 57",
            )

        out += section("Persistence, errors, and backends")
        out += entry("fem.load", fem_load, "a typed result. Sweep fields load on demand. Reopen the archive after replacing the file")
        out += (
            "- **Errors:** Invalid configuration or geometry raises ``ConfigurationError`` or ``GeometryError``; "
            "unsupported material/backend combinations raise ``BackendCapabilityError``; meshing and numerical failures "
            "raise ``MeshError`` or ``SolverError``; calling ``show()`` before solving raises ``NoResultError``; "
            "invalid archives raise ``PersistenceError``. All derive from ``FEMError`` (see `common API <common.rst>`_).\n"
            "- **Backends:** ``backend='auto'`` selects by problem size, algorithm and available devices. "
            "SPARTA supports ARM64 CPUs and Apple Metal GPUs. NVIDIA GPUs use CUDA and x86-64 CPUs can use PARDISO. "
            "``'cpu'``, ``'hybrid'``, and ``'gpu'`` select an execution path explicitly (see `acceleration <../acceleration.md>`_).\n"
        )

        yield ROOT / spec["documentation"] / f"{family}.rst", out.rstrip() + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Fail if generated references differ; write nothing."
    )
    args = parser.parse_args()
    stale = []
    for path, content in render_references():
        if args.check:
            if not path.exists() or path.read_text(encoding="utf-8") != content:
                stale.append(str(path.relative_to(ROOT)))
        else:
            path.write_text(content, encoding="utf-8")
    if stale:
        raise SystemExit("Run python scripts/generate_api_reference.py: " + ", ".join(stale))


if __name__ == "__main__":
    main()
