"""Material-first static geometry and explicit conductor potentials."""
from dataclasses import dataclass, replace
import numpy as np
from fem.common import materials, shapes
from fem.common.errors import BackendCapabilityError, ConfigurationError, GeometryError
from fem.common.scene import SceneMixin, GeometryHandle
from fem.common._shape_adapter import native_shape
from . import geometry as native


def static_epsilon(material, dim):
    eps, mu = materials.bulk_values(material, form='static', dimension=dim)
    if not np.array_equal(mu, np.eye(dim)):
        raise BackendCapabilityError('Electrostatics does not use magnetic permeability; use mu=1.')
    return eps


@dataclass(frozen=True)
class _Conductor:
    name: str
    shape: object


class ElectrostaticSceneMixin(SceneMixin):
    def _native_shape(self, shape):
        if isinstance(shape, shapes.Shape) and shape.dimension != self.dim:
            raise GeometryError("Shape must match the electrostatic dimension.")
        if self.dim == 3:
            return shape
        return native_shape(shape, native)

    def _prepare_geometry(self, record):
        shape = record.shape
        if not isinstance(shape, shapes.Shape) or shape.dimension != self.dim:
            raise GeometryError('Shape must match the electrostatic dimension.')
        if record.clip:
            spans = (self.x_range,) if self.dim == 1 else (self.x_range, self.y_range)
            if self.dim == 1:
                shape = shapes.Interval(bounds=(max(shape.bounds[0], spans[0][0]), min(shape.bounds[1], spans[0][1])))
            elif self.dim == 3:
                shape = shapes.Intersection(shapes=(shape, shapes.Box(bounds=(*spans, self.z_range))))
            else:
                shape = shapes.Intersection(shapes=(shape, shapes.Rectangle(bounds=spans)))
        shape = self._native_shape(shape)
        self.geometry.validate_shape(shape)
        if isinstance(record.material, materials.Material):
            return shape, native.Permittivity.from_input(static_epsilon(record.material, self.dim), self.dim)
        if record.material == materials.PEC:
            return shape, None
        raise BackendCapabilityError('Electrostatics supports bulk dielectric materials and PEC with an explicit potential; PMC/SIBC are not static models.')

    def _insert_geometry(self, record):
        shape, epsilon = self._prepare_geometry(record)
        if epsilon is None:
            if record.name == "outer" or any(item.name == record.name for item in
                                              (*self.geometry.potentials, *self.geometry.charges)):
                raise GeometryError("Conductor name is reserved or already used.")
            self.geometry._changed()
            return _Conductor(record.name, shape)
        return self.geometry.add_material(shape, epsilon, name=record.name)

    def _object_id(self, handle):
        return next(key for key, (_, native_object) in self._objects.items() if native_object is handle)

    def _delete_geometry(self, handle):
        owner = self._object_id(handle)
        model = self.geometry
        model.potentials[:] = [p for p in model.potentials if p.object_id != owner]
        model.charges[:] = [q for q in model.charges if q.object_id != owner]
        if not isinstance(handle, _Conductor):
            model.materials.remove(handle)
        model._changed()

    def _replace_geometry(self, handle, record):
        shape, epsilon = self._prepare_geometry(record)
        owner = self._object_id(handle)
        model = self.geometry
        if epsilon is None and record.name == "outer":
            raise GeometryError("The electrode name 'outer' is reserved for the domain boundary.")
        if epsilon is None and any(q.object_id == owner for q in model.charges):
            raise ConfigurationError("Cannot convert a charged dielectric to a PEC.")
        # Validate before mutation. Preserve region ids, source priority and material order.
        if isinstance(handle, _Conductor):
            if epsilon is not None:
                model.potentials[:] = [p for p in model.potentials if p.object_id != owner]
                return model.add_material(shape, epsilon, name=record.name)
            model.potentials[:] = [
                replace(p, shape=shape) if p.object_id == owner else p for p in model.potentials
            ]
            replacement = _Conductor(record.name, shape)
        elif epsilon is None:
            model.materials.remove(handle)
            replacement = _Conductor(record.name, shape)
        else:
            replacement = replace(handle, shape=shape, permittivity=epsilon)
            model.materials[model.materials.index(handle)] = replacement
            model.charges[:] = [
                replace(q, shape=shape) if q.object_id == owner else q for q in model.charges
            ]
        model._changed()
        return replacement

    def _require_conductor_potentials(self):
        assigned = {p.object_id for p in self.geometry.potentials}
        missing = [item.name for key, (_, item) in self._objects.items()
                   if isinstance(item, _Conductor) and key not in assigned]
        if missing:
            raise ConfigurationError(f"Assign an explicit potential before meshing conductors: {missing}.")

    def _check_source_name(self, name, kind):
        # Conductor handles do not create a material region. Their labels still
        # belong to them before a voltage has been assigned.
        label = f"{kind}_{self.geometry._next_id}" if name is None else name
        if any(isinstance(item, _Conductor) and item.name == label
               for _, item in self._objects.values()):
            raise GeometryError(f"Source name {label!r} is reserved for a PEC conductor.")

    def set_potential(self, *, geometry, potential, name=None):
        """Bind volts to a conductor handle, fixed shape or named domain boundary."""
        if isinstance(geometry, GeometryHandle):
            _, handle = self._owned(geometry)
            if not isinstance(handle, _Conductor):
                raise ConfigurationError("Potential on an object handle requires material=materials.PEC.")
            if name is not None and name != handle.name:
                raise GeometryError("The potential of a PEC handle uses the conductor name.")
            from fem.common.validation import finite_real
            value = finite_real(potential, "potential")
            for index, old in enumerate(self.geometry.potentials):
                if old.object_id == geometry.id:
                    updated = replace(old, value=value)
                    self.geometry.potentials[index] = updated
                    self.geometry._changed()
                    return updated
            return self.geometry.add_potential(handle.shape, value, name=handle.name,
                                               object_id=geometry.id)
        shape = geometry if isinstance(geometry, str) else self._native_shape(geometry)
        self._check_source_name(name, "potential")
        return self.geometry.add_potential(shape, potential, name=name)

    def add_charge_density(self, *, geometry, density, name=None):
        """Bind charge to a moving dielectric handle or a fixed spatial shape in C/m³."""
        owner = None
        if isinstance(geometry, GeometryHandle):
            _, handle = self._owned(geometry)
            if isinstance(handle, _Conductor):
                raise ConfigurationError("Volume charge cannot be assigned inside a PEC conductor.")
            shape, owner = handle.shape, geometry.id
        else:
            shape = self._native_shape(geometry)
        self._check_source_name(name, "charge")
        return self.geometry.add_charge(shape, density, name=name, object_id=owner)

    def add_layer(self, *, x_range, material, name=None, clip=False):
        if self.dim == 3:
            return self.add_box(x_range=x_range, y_range=self.y_range, z_range=self.z_range,
                                material=material, name=name, clip=clip)
        shape = shapes.Interval(bounds=x_range) if self.dim == 1 else shapes.Rectangle(bounds=(x_range, self.y_range))
        return self.add_geometry(shape=shape, material=material, name=name, clip=clip)

    def add_box(self, *, x_range, y_range, z_range, material, name=None, clip=False):
        """Assign a material to an axis-aligned solid box."""
        return self.add_geometry(shape=shapes.Box(bounds=(x_range, y_range, z_range)),
                                 material=material, name=name, clip=clip)

    def add_sphere(self, *, center, radius, material, name=None, clip=False):
        """Assign a material to a solid sphere."""
        return self.add_geometry(shape=shapes.Sphere(center=center, radius=radius),
                                 material=material, name=name, clip=clip)

    def add_rectangle(self, *, x_range, y_range, material, name=None, clip=False):
        return self.add_geometry(shape=shapes.Rectangle(bounds=(x_range, y_range)), material=material, name=name, clip=clip)
    def add_circle(self, *, center, radius, material, name=None, clip=False):
        return self.add_geometry(shape=shapes.Circle(center=center, radius=radius), material=material, name=name, clip=clip)
    def add_polygon(self, *, points, material, name=None, clip=False):
        return self.add_geometry(shape=shapes.Polygon(points=points), material=material, name=name, clip=clip)
