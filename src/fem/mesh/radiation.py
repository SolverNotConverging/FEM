"""Shared conforming radiation boxes for scattering and antenna problems."""
from dataclasses import asdict, replace
from collections.abc import Mapping
from fem.mesh.gmsh_session import gmsh_session
from fem.mesh.curved import attach_geometry, read_geometry, retry_curved_mesh
from fem.common.discretization import geometry_degree

import numpy as np
from skfem import MeshTet, MeshTri

from fem.common import shapes, materials
from fem.common.materials import bulk_values
from fem.common._occ import add_shape
from fem.common.contracts import ElectromagneticSolverMixin, MeshSnapshot, _context_value, bounds
from fem.common.errors import ConfigurationError, GeometryError
from fem.common.nf2ff import interface_facets
from fem.common.pml import PMLSpec
from fem.common.radiation_pml import extend_box
from fem.common.validation import positive_integer, positive_real
from fem.common.discretization import DEFAULT_QUADRATURE_ORDER
from fem.adaptivity._budget import check_candidate
from fem.adaptivity.marking import RFAdaptivityMixin
from fem.common._mesh_sizing import append_size_view, curve_size_fields, nodal_size_targets, preset_edge, size_view



class RadiationBoxSolver(RFAdaptivityMixin, ElectromagneticSolverMixin):
    def _configure_pml(self, thickness, layers):
        self._mesh_orders = {"element_order": self._default_element_order, "quadrature_order": DEFAULT_QUADRATURE_ORDER}
        self._adaptive_sizes = None
        self._physics_mesh_options = dict(geometry_order=2, geometry_tolerance=None, resolve_skin_depth=False)
        self._mesh_auto_materials = True
        self._mesh_preset = "normal"
        self._wavelength_elements = None
        self._marking_weights = {}
        self._refinement_region = None
        self._refinement_backend = "auto"
        self._nf_box = None
        self._nf_distance = None
        self._pml_layers = positive_integer(layers, "pml_layers")
        auto = thickness is None or (isinstance(thickness, str) and thickness == "auto")
        width = self.wavelength / 3 if auto else thickness
        self._default_pml = PMLSpec(width)
        self._explicit_pmls = {}

    def configure_adaptivity(self, *, minimum_quality=None, max_growth=None, stagnation_window=3,
                             minimum_reduction=.01, anisotropic=False, marking_strategy=None, marking_fraction=None,
                             refinement_factor=None, target_growth=1.7, refinement_backend=None, marking_weights=None,
                             refinement_region=None):
        """Configure residual-based cell selection and the driven remeshing backend."""
        weights = {} if marking_weights is None else marking_weights
        names = {"interface", "element_pde", "divergence", "natural_boundary", "port_boundary"}
        if not isinstance(weights, Mapping) or set(weights) - names:
            raise ConfigurationError(f"marking_weights must map residual terms to weights. Supported terms: {sorted(names)}.")
        weights = {key: positive_real(value, key) for key, value in weights.items()}
        if refinement_region is not None and (not isinstance(refinement_region, shapes.Shape)
                                               or refinement_region.dimension != len(self._ranges)):
            raise ConfigurationError("refinement_region must be a shape with the same dimension as the model.")
        if refinement_backend not in (None, "auto", "gmsh") or (refinement_backend == "gmsh" and anisotropic):
            raise ConfigurationError("Choose auto or gmsh. Directional metrics require auto (MMG).")
        super().configure_adaptivity(minimum_quality=minimum_quality, max_growth=max_growth,
                                     stagnation_window=stagnation_window, minimum_reduction=minimum_reduction,
                                     anisotropic=anisotropic, marking_strategy=marking_strategy,
                                     marking_fraction=marking_fraction, target_growth=target_growth,
                                     refinement_factor=2. if refinement_factor is None else refinement_factor)
        self._marking_weights = weights
        self._refinement_region = refinement_region
        self._refinement_backend = refinement_backend or "auto"

    def _driven_mesh_size(self, wavelength, order, maximum, preset, density=None):
        if maximum is not None:
            return positive_real(maximum, "max_element_size")
        if density is not None:
            return wavelength / density
        interior = self._physical_ranges(self._pml_profiles)
        return preset_edge(preset, wavelength, len(interior), order, np.max(interior[:, 1] - interior[:, 0]) / 4)

    @property
    def _pml_axes(self):
        return "xyz"[:len(self._ranges)]

    @property
    def _pml_profiles(self):
        return self._explicit_pmls or dict.fromkeys(self._default_pml.sides(self._pml_axes), self._default_pml)

    def _add_pml_spec(self, spec):
        sides = spec.sides(self._pml_axes)
        if self._explicit_pmls.keys() & set(sides):
            raise GeometryError("A PML already covers one of the requested boundaries.")
        profiles = self._explicit_pmls | dict.fromkeys(sides, spec)
        self._validate_interior(self._physical_ranges(profiles))
        self._explicit_pmls = profiles
        self._mesh = self.mesh_data = self.result = None
        return spec

    def _physical_ranges(self, profiles):
        limits = np.array(self._ranges, dtype=float)
        for side, profile in profiles.items():
            axis = self._pml_axes.index(side[0])
            if side[1] == "-":
                limits[axis, 0] += profile.thickness
            else:
                limits[axis, 1] -= profile.thickness
        if np.any(limits[:, 0] >= limits[:, 1]):
            raise GeometryError("The PML thickness leaves no physical interior. Enlarge the box or reduce thickness.")
        return limits

    def _validate_interior(self, limits):
        for shape, _ in self._regions:
            self._check_inside(shape.bounds, limits, "Geometry intersects the PML. Leave vacuum clearance.")
        for extent in self._enclosed_bounds():
            self._check_inside(extent, limits, "The PML requires vacuum clearance from sources and materials.")
        monitor = self._configured_monitor(limits)
        if monitor is not None:
            self._check_inside(monitor.bounds, limits, "The NF2FF surface must be strictly inside the vacuum PML interface.")
            for extent in self._enclosed_bounds():
                self._check_inside(extent, monitor.bounds, "The NF2FF surface must enclose all sources and non-vacuum material with vacuum clearance.")

    def _configured_monitor(self, limits):
        if self._nf_distance is None:
            return self._nf_box
        shape = shapes.Rectangle if len(limits) == 2 else shapes.Box
        return shape(bounds=limits + [self._nf_distance, -self._nf_distance])

    @staticmethod
    def _check_inside(extents, outer, message):
        inner = np.asarray(extents).reshape(-1, 2)
        outer = np.asarray(outer).reshape(-1, 2)
        if np.any(inner[:, 0] <= outer[:, 0]) or np.any(inner[:, 1] >= outer[:, 1]):
            raise GeometryError(message)

    def _enclosed_bounds(self):
        return [shape.bounds for shape, mat in self._regions if not self._vacuum(mat)]

    @staticmethod
    def _vacuum(mat):
        return (isinstance(mat, materials.Material)
                and tuple(materials.bulk_values(mat, form="scalar")) == (1, 1))

    def _check_geometry_clearance(self, extents, *, vacuum=False):
        limits = self._physical_ranges(self._explicit_pmls) if self._explicit_pmls else self._ranges
        self._check_inside(extents, limits, "Geometry must stay inside the box with vacuum clearance from the PML.")
        if not vacuum and (self._nf_box is not None or self._nf_distance is not None):
            monitor = self._configured_monitor(self._physical_ranges(self._pml_profiles))
            self._check_inside(extents, monitor.bounds, "The NF2FF surface must enclose all sources and non-vacuum material with vacuum clearance.")

    def add_nf2ff(self, distance="auto", *, x_range=None, y_range=None, z_range=None):
        """Place a closed vacuum NF2FF surface by its inset from the PML or by axis ranges."""
        dim = len(self._ranges)
        axes = (x_range, y_range, z_range)
        inset = None
        auto = isinstance(distance, str) and distance == "auto"
        if any(axis is not None for axis in axes):
            if not auto or any(axis is None for axis in axes[:dim]) or (dim == 2 and z_range is not None):
                raise ConfigurationError("Specify all physical axis ranges or one NF2FF distance.")
            limits = np.array([bounds(axis) for axis in axes[:dim]])
        elif auto:
            self._nf_distance = self._nf_box = self._mesh = self.mesh_data = self.result = None
            return
        else:
            inset = positive_real(distance, "NF2FF distance")
            limits = self._physical_ranges(self._pml_profiles) + [inset, -inset]
        if np.any(limits[:, 0] >= limits[:, 1]):
            raise GeometryError("NF2FF distance leaves no integration surface inside the PML.")
        self._check_inside(limits, self._physical_ranges(self._pml_profiles), "The NF2FF surface must be strictly inside the vacuum PML interface.")
        for extents in self._enclosed_bounds():
            self._check_inside(extents, limits, "The NF2FF surface must enclose all sources and non-vacuum material with vacuum clearance.")
        self._nf_box = (shapes.Rectangle if dim == 2 else shapes.Box)(bounds=limits) if inset is None else None
        self._nf_distance = inset
        self._mesh = self.mesh_data = self.result = None

    def _nf2ff_surface(self):
        limits = self._physical_ranges(self._pml_profiles)
        self._validate_interior(limits)
        monitor = self._configured_monitor(limits)
        if monitor is not None:
            return monitor
        dim = len(limits)
        objects = np.asarray(self._enclosed_bounds()).reshape(-1, dim, 2)
        center = limits.mean(axis=1)
        extent = (np.column_stack((objects[:, :, 0].min(axis=0), objects[:, :, 1].max(axis=0)))
                  if len(objects) else np.column_stack((center, center)))
        # Aim for three free-space wavelength/10 elements, keeping vacuum on both sides.
        inset = np.minimum(0.3 * self.wavelength, 0.5 * abs(extent - limits))
        return (shapes.Rectangle if dim == 2 else shapes.Box)(bounds=limits + inset * [1, -1])

    def _attach_pml(self, physical, snapshot, faces, element_order, quadrature_order):
        tags = snapshot.metadata["element_tags"]
        vacuum = np.array([True] + [self._vacuum(mat) for _, mat in self._regions])
        nf_faces, _ = interface_facets(physical, self._surface)
        if not len(nf_faces) or not vacuum[tags[physical.f2t[:, nf_faces]]].all():
            raise GeometryError("Both sides of the NF2FF surface must be in vacuum.")
        if not vacuum[tags[physical.f2t[0, faces[0]]]].all():
            raise GeometryError("The physical interface of the PML must be in vacuum.")
        profiles = self._pml_profiles
        mesh = extend_box(physical, self._physical_ranges(profiles), profiles, self._pml_layers)
        check_candidate(self, mesh, element_order, physical=physical)
        self._faces = {}
        for owner, facets in faces.items():
            if owner:
                cells = physical.f2t[0, facets]
                local = np.argmax(physical.t2f[:, cells] == facets, axis=0)
                self._faces[owner] = mesh.t2f[local, cells]
        boundary = mesh.boundary_facets()
        # Both conductor faces and numerical port cuts are internal boundaries.
        internal = np.concatenate(list(self._faces.values())) if self._faces else []
        self._pml_wall = np.setdiff1d(boundary, internal)
        self._physical_domain = physical, snapshot, faces
        self._mesh = mesh
        self._mesh_orders = dict(element_order=element_order, quadrature_order=quadrature_order)
        widths = {side: profile.thickness for side, profile in profiles.items()}
        self.mesh_data = replace(snapshot, info={**snapshot.info, **self._mesh_orders,
                                 "pml_thickness": next(iter(widths.values())) if len(set(widths.values())) == 1 else widths,
                                 "pml_profiles": {side: asdict(profile) for side, profile in profiles.items()},
                                 "pml_layers": self._pml_layers,
                                 "nf2ff_bounds": self._surface.bounds})

    def add_mesh_refinement(self, *, shape, max_element_size):
        """Set a local size in a rectangle, box, circle or sphere in physical coordinates."""
        allowed = (shapes.Rectangle, shapes.Circle) if len(self._ranges) == 2 else (shapes.Box, shapes.Sphere)
        if type(shape) not in allowed:
            raise GeometryError("Use a rectangle or circle in 2D and a box or sphere in 3D.")
        self._refinements.append((shape, positive_real(max_element_size, "max_element_size")))
        self._mesh = self.mesh_data = self.result = None

    _default_element_order = 2

    def _refine_absorber(self):
        self._pml_layers *= 2
        self._attach_pml(*self._physical_domain, **self._mesh_orders)
        self.result = None

    def _refine_driven(self, indicators):
        snapshot = self.mesh_data
        cells = snapshot.elements
        if self._refinement_region is None:
            marked = self._mark_cells(indicators, len(self._ranges))
        else:
            centers = snapshot.cell_centers
            eligible = np.flatnonzero(self._refinement_region.contains(*centers.T))
            if not eligible.size:
                raise ConfigurationError("No physical cell centers lie inside refinement_region.")
            marked = eligible[self._mark_cells(indicators[eligible], len(self._ranges))]
        self._adaptive_sizes = nodal_size_targets(snapshot.coordinates, cells, marked, self._size,
                                                 refinement_factor=self._refinement_factor)
        try:
            self.mesh(preset=self._mesh_preset, max_element_size=None if self._mesh_auto_materials else self._size,
                      wavelength_elements=self._wavelength_elements, **self._physics_mesh_options, **self._mesh_orders)
        finally:
            self._adaptive_sizes = None


def _boundary_transition(gmsh, entities, small, maximum):
    """Grade from an OCC boundary to the background size in model coordinates."""
    fields = gmsh.model.mesh.field
    distance = fields.add("Distance")
    dim = entities[0][0]
    fields.setNumbers(distance, ("PointsList", "CurvesList", "SurfacesList")[dim], [tag for _, tag in entities])
    threshold = fields.add("Threshold")
    for key, value in (("InField", distance), ("SizeMin", small), ("SizeMax", maximum),
                       ("DistMin", 0.), ("DistMax", 2 * (maximum - small))):
        fields.setNumber(threshold, key, value)
    return threshold


def _local_sizes(gmsh, refinements, origin, scale, size, view, material_entities, ids):
    fields = gmsh.model.mesh.field
    for (dim, entity), index in material_entities.items():
        if index <= 1:
            continue
        field = fields.add("Constant")
        fields.setNumber(field, "VIn", size * scale / index)
        fields.setNumber(field, "VOut", size * scale)
        fields.setNumbers(field, "VolumesList" if dim == 3 else "SurfacesList", [entity])
        ids.append(field)
    if view is not None:
        append_size_view(gmsh, view, ids)
    for shape, local in refinements:
        if isinstance(shape, shapes.Circle):
            tag = fields.add("Ball")
            for axis, center in zip("XYZ", (shape.center - origin) * scale, strict=False):
                fields.setNumber(tag, axis + "Center", center)
            fields.setNumber(tag, "Radius", shape.radius * scale)
        else:
            tag = fields.add("Box")
            limits = (np.reshape(shape.bounds, (-1, 2)) - origin[:, None]) * scale
            for axis, (lo, hi) in zip("XYZ", limits, strict=False):
                fields.setNumber(tag, axis + "Min", lo)
                fields.setNumber(tag, axis + "Max", hi)
        fields.setNumber(tag, "VIn", min(local, size) * scale)
        fields.setNumber(tag, "VOut", size * scale)
        fields.setNumber(tag, "Thickness", size * scale)
        ids.append(tag)
    if ids:
        combined = fields.add("Min")
        fields.setNumbers(combined, "FieldsList", ids)
        fields.setAsBackgroundMesh(combined)


def _cut_refinements(gmsh, cuts, surfaces, origin, scale):
    """Resolve the strip-to-ground gap independently of the size of the air window."""
    for i, cut in enumerate(cuts, 1):
        faces = [face for face, owner in surfaces.items() if owner == -i]
        if not faces:
            continue
        corners = gmsh.model.getBoundary(faces, combined=False, oriented=False, recursive=True)
        if not corners:
            continue
        points = np.array([gmsh.model.getValue(0, tag, []) for _, tag in corners]) / scale + origin
        axis = "xyz".index(cut.axis)
        uv = [j for j in range(3) if j != axis]
        lo, hi = np.asarray(cut.shape.bounds).reshape(2, 2).T
        # The signal conductor adds interior vertices to the aperture. Exclude
        # the dielectric/air interface endpoints on the sides of the window.
        distance = np.minimum(points[:, uv] - lo, hi - points[:, uv]).min(axis=1)
        inside = distance > 1e-9 / scale
        if not inside.any():
            continue
        gap = max(distance[inside].min(), (hi - lo).min() / 20)
        padding = np.full(3, 2 * gap)
        padding[axis] = gap / 2
        extent = np.column_stack((points[inside].min(0) - padding, points[inside].max(0) + padding))
        yield shapes.Box(bounds=extent), gap / 2


@retry_curved_mesh
def build_mesh(ranges, regions, size, *, interior_box=None, port_gaps=None, port_apertures=(), port_cuts=(), refinements=(),
               adaptive_sizes=None, material_aware=False, cad_point_size=None, geometry_order=2, geometry_tolerance=None,
               resolve_skin_depth=False, wavelength=None, _curve_density=24):
    """Mesh the physical domain, tagging each two-sided port cut by its negative 1-based index."""
    import gmsh

    dim = len(ranges)
    geometry_order = geometry_degree(geometry_order)
    if not isinstance(resolve_skin_depth, (bool, np.bool_)):
        raise ConfigurationError("resolve_skin_depth must be a boolean.")
    port_gaps = {} if port_gaps is None else port_gaps
    port_cuts = tuple(port_cuts)
    box = (shapes.Rectangle if dim == 2 else shapes.Box)(bounds=ranges)
    origin = np.array(ranges)[:, 0]
    scale = 1 / max(b - a for a, b in ranges)
    with gmsh_session(gmsh):
        view = None
        # The quadratic scalar solution can resolve a curved scatterer's field
        # before a 24-segment polygon resolves its backscatter.
        curvature_points = 2 * _curve_density if dim == 2 and material_aware else _curve_density
        options = {"General.Terminal": 0, "Mesh.MeshSizeMax": size * scale,
                   "Mesh.MeshSizeMin": 0, "Mesh.MeshSizeFromCurvature": curvature_points,
                   "Mesh.ElementOrder": 1, "Mesh.RecombineAll": 0}
        for key, value in options.items():
            gmsh.option.setNumber(key, value)
        domain = add_shape(gmsh, box, origin, scale)
        targets = [add_shape(gmsh, shape, origin, scale) for shape, _ in regions]
        sheet_ids = {i for i, entity in enumerate(targets, start=1) if dim == 3 and entity[0] == 2}
        for i in sheet_ids:
            material = regions[i - 1][1]
            if material != materials.PEC and not isinstance(
                material, (materials.GoodConductor, materials.SurfaceImpedance)
            ):
                raise ConfigurationError("A sheet requires PEC, a good conductor or surface impedance.")
        sheet_surfaces, cut_surfaces = {}, {}
        labels_in = list(range(len(targets) + 1))
        if interior_box is not None:
            # A conforming vacuum interface for antenna Huygens integration.
            targets.insert(0, add_shape(gmsh, interior_box, origin, scale))
            labels_in.insert(0, 0)
        for i, cut in enumerate(port_cuts, start=1):
            if dim != 3 or not isinstance(cut, shapes.Sheet) or not isinstance(cut.shape, shapes.Rectangle):
                raise GeometryError("A numerical port cut must be a rectangular sheet in a 3D domain.")
            targets.append(add_shape(gmsh, cut, origin, scale))
            labels_in.append(-i)
        gap_entities = {}
        gap_inputs = {}
        for name, gap in port_gaps.items():
            gap_inputs[len(targets) + 1] = name
            targets.append(add_shape(gmsh, gap, origin, scale))
            labels_in.append(0)
        owners = {}
        if targets:
            _, provenance = gmsh.model.occ.fragment([domain], targets)
            for source, (index, fragments) in enumerate(zip(labels_in, provenance, strict=True)):
                if source in gap_inputs:
                    for entity in fragments:
                        if entity[0] == dim:
                            gap_entities.setdefault(entity, []).append(gap_inputs[source])
                    continue
                for entity in fragments:
                    if entity[0] == dim:
                        owners[entity] = index
                    elif entity[0] == 2 and index in sheet_ids:
                        # OCC can return a shared patch for coplanar sheets.
                        # As with bulk regions, the last assignment wins.
                        sheet_surfaces[entity] = index
                    elif entity[0] == 2 and index < 0:
                        if cut_surfaces.setdefault(entity, index) != index:
                            raise GeometryError("Numerical port cuts cannot overlap on the same plane.")
        else:
            owners[domain] = 0
        gmsh.model.occ.synchronize()
        if adaptive_sizes is not None:
            view = size_view(gmsh, adaptive_sizes, origin, scale)
        material_entities = {}
        ids = curve_size_fields(gmsh, geometry_tolerance, scale, size, surfaces=dim == 3)
        conductors = []
        for entity, owner in owners.items():
            if not owner:
                continue
            material = regions[owner - 1][1]
            if material == materials.PEC or isinstance(material, (materials.GoodConductor, materials.SurfaceImpedance)):
                conductors.append(entity)
            elif resolve_skin_depth and isinstance(material, materials.Material):
                k_imag = abs(np.sqrt(complex(np.prod(bulk_values(material, form="scalar")))).imag)
                if k_imag > 0:
                    half_depth = wavelength / (4 * np.pi * k_imag)
                    if half_depth < size:
                        faces = gmsh.model.getBoundary([entity], oriented=False)
                        if faces:
                            ids.append(_boundary_transition(gmsh, faces, half_depth * scale, size * scale))
                            # Enforce the cap directly on the CAD face even between distance-field samples.
                            boundary_size = gmsh.model.mesh.field.add("Constant")
                            gmsh.model.mesh.field.setNumbers(boundary_size, "CurvesList" if dim == 2 else "SurfacesList",
                                                            [tag for _, tag in faces])
                            gmsh.model.mesh.field.setNumber(boundary_size, "VIn", half_depth * scale)
                            gmsh.model.mesh.field.setNumber(boundary_size, "VOut", size * scale)
                            ids.append(boundary_size)
        if material_aware:
            if sheet_surfaces:
                edges = gmsh.model.getBoundary(list(sheet_surfaces), combined=False, oriented=False)
                if edges:
                    ids.append(_boundary_transition(gmsh, edges, .5 * size * scale, size * scale))
            if conductors:
                faces = gmsh.model.getBoundary(conductors, combined=True, oriented=False)
                edges = (faces if dim == 2 else
                         sorted({edge for face in faces for edge in gmsh.model.getBoundary([face], oriented=False)}))
                if edges:
                    ids.append(_boundary_transition(gmsh, edges, .5 * size * scale, size * scale))
            boxes = (*port_apertures, *(cut.bounds for cut in port_cuts), *(gap.bounds for gap in port_gaps.values()))
            for bounds in dict.fromkeys(tuple(np.ravel(box)) for box in boxes):
                limits = (np.asarray(bounds).reshape(dim, 2) - origin[:, None]) * scale
                widths = np.ptp(limits, axis=1)
                local = min(.7 * size * scale, widths[widths > 0].min() / 3)
                field = gmsh.model.mesh.field.add("Box")
                for axis, (lo, hi) in zip("XYZ", limits, strict=False):
                    gmsh.model.mesh.field.setNumber(field, axis + "Min", lo - local / 2)
                    gmsh.model.mesh.field.setNumber(field, axis + "Max", hi + local / 2)
                for key, value in (("VIn", local), ("VOut", size * scale), ("Thickness", size * scale)):
                    gmsh.model.mesh.field.setNumber(field, key, value)
                ids.append(field)
            for entity, owner in owners.items():
                if owner:
                    material = regions[owner - 1][1]
                    if isinstance(material, materials.Material):
                        material_entities[entity] = np.sqrt(abs(np.prod(bulk_values(material, form="scalar"))))
        if port_cuts:
            refinements = (*refinements, *_cut_refinements(gmsh, port_cuts, cut_surfaces, origin, scale))
        _local_sizes(gmsh, refinements, origin, scale, size, view, material_entities, ids)
        if cad_point_size is not None:
            # Explicit CAD vertex lengths replace Gmsh's automatic point sizing.
            # Apply the finest adjacent material last at shared vertices.
            gmsh.model.mesh.setSize(gmsh.model.getEntities(0), min(size, cad_point_size) * scale)
            for entity, index in sorted(material_entities.items(), key=lambda item: item[1]):
                if index > 1:
                    vertices = gmsh.model.getBoundary([entity], recursive=True, oriented=False)
                    gmsh.model.mesh.setSize(vertices, min(cad_point_size, size/index) * scale)
        # Resolve the finite terminal separation locally even when the air box
        # is meshed at a much larger fraction of a wavelength.
        for gap in port_gaps.values():
            limits = (np.asarray(gap.bounds).reshape(3, 2) - origin[:, None]) * scale
            padding = 1e-7
            points = gmsh.model.getEntitiesInBoundingBox(
                *(limits[:, 0] - padding), *(limits[:, 1] + padding), dim=0)
            gap_size = min(size * scale, np.min(np.diff(limits)) / 2)
            if cad_point_size is not None:
                for point, current in zip(points, gmsh.model.mesh.getSizes(points), strict=True):
                    gmsh.model.mesh.setSize([point], min(current, gap_size) if current > 0 else gap_size)
            else:
                gmsh.model.mesh.setSize(points, gap_size)
        gmsh.model.mesh.generate(dim)
        if adaptive_sizes is not None:
            from fem.adaptivity.remeshing import adapt_cad_interiors
            adapt_cad_interiors(gmsh, dim, adaptive_sizes, origin, scale)
        sheet_faces = {}
        # Only exposed physical sheets supersede coplanar numerical cuts.
        for surfaces in (cut_surfaces, sheet_surfaces):
            if not surfaces:
                continue
            from ._sheets import sheet_triangles
            sheet_faces.update(sheet_triangles(gmsh, surfaces, owners, set(conductors)))
        tags, xyz, _ = gmsh.model.mesh.getNodes()
        order = np.argsort(tags)
        cells, labels, metal_faces = [], [], {}
        gap_cells = {name: [] for name in port_gaps}
        gaps_in_metal = set()
        cell_offset = 0
        for (_, entity), owner in owners.items():
            gaps = gap_entities.get((dim, entity), ())
            if owner and not isinstance(regions[owner - 1][1], materials.Material):
                # Check invalid feeds when assembling their voltage traces. A
                # separate waveguide mode preview can still use this mesh.
                gaps_in_metal.update(gaps)
                for _, face in gmsh.model.getBoundary([(dim, entity)], oriented=False):
                    _, nodes = gmsh.model.mesh.getElementsByType(1 if dim == 2 else 2, face)
                    for face_nodes in nodes.reshape(-1, dim):
                        metal_faces[tuple(sorted(face_nodes))] = owner
                continue
            _, nodes = gmsh.model.mesh.getElementsByType(2 if dim == 2 else 4, entity)
            cell = nodes.reshape(-1, dim + 1)
            cells.append(cell)
            labels.append(np.full(len(cell), owner, dtype=int))
            for name in gaps:
                gap_cells[name].extend(range(cell_offset, cell_offset + len(cell)))
            cell_offset += len(cell)
        used, inverse = np.unique(np.vstack(cells), return_inverse=True)
        xyz = xyz.reshape(-1, 3)[order[np.searchsorted(tags[order], used)], :dim]
        points = xyz / scale + origin
        elements = inverse.reshape(-1, dim + 1)
        controls = read_geometry(gmsh, dim, geometry_order, origin, scale)
    # Canonical local vertex order fixes the tangential face frame shared by
    # the two quadratic Nédélec functions on each face.
    element_tags = np.concatenate(labels)
    if sheet_faces:
        from ._sheets import sheet_mesh
        native, surfaces, element_tags = sheet_mesh(
            points, elements, element_tags, used, sheet_faces, metal_faces, gap_cells
        )
        points = native.p.T
    else:
        native = (MeshTri if dim == 2 else MeshTet)(points.T, elements.T, sort_t=True)
        boundary = native.boundary_facets()
        face_nodes = np.sort(used[native.facets[:, boundary]].T, axis=1)
        owners = np.array([metal_faces.get(tuple(nodes), 0) for nodes in face_nodes])
        surfaces = {int(owner): boundary[owners == owner] for owner in np.unique(owners)}
    native = attach_geometry(native, controls)
    boundaries = {}
    names = {0: "background"}
    context = []
    for owner, (shape, material) in enumerate(regions, start=1):
        names[owner] = material.name
        context.append({"name": material.name, "shape": _context_value(shape),
                        "material": _context_value(material)})
        if owner in surfaces:
            kind = "pec" if material == materials.PEC else "sibc"
            boundaries.setdefault(kind, []).append(native.facets[:, surfaces[owner]].T)
    metadata = {"element_tags": element_tags, "physical_names": names,
                "boundary_facets": {kind: np.vstack(parts) for kind, parts in boundaries.items()},
                "context": {"background": _context_value(materials.vacuum), "regions": context}}
    if port_gaps:
        metadata["port_gap_cells"] = {name: np.asarray(indices, dtype=int) for name, indices in gap_cells.items()}
    if gaps_in_metal:
        metadata["gaps_in_metal"] = tuple(sorted(gaps_in_metal))
    if getattr(native, "geometry", None) is not None:
        metadata["geometry"] = native.geometry
    snapshot = MeshSnapshot(points, native.t.T, tuple("xyz"[:dim]),
                            {"size": size, "geometry_order": geometry_order}, metadata)
    return native, snapshot, surfaces
