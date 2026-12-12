"""Dimensionless Maxwell pencils on OCC-tagged physical meshes."""

import numpy as np
from scipy.sparse import bmat, block_diag, csr_matrix
from skfem import Basis, BilinearForm, ElementTriP1, ElementTriP2, ElementTetP1, ElementTetP2, asm
from skfem.helpers import dot

from fem.common._cell_material import CellMaterial
from fem.common.constants import EPSILON_0, MU_0
from fem.common.tet_hcurl import tetrahedral_element
from fem.mesh.periodic_traces import dirichlet_facets
from fem.periodic.results import PeriodicSampledFields
from ._constraints import PotentialGauge, prolongation, trace_constraints


@BilinearForm(dtype=complex)
def scalar_stiffness(u, v, w):
    return w.cx * u.grad[0] * v.grad[0] + w.cz * u.grad[1] * v.grad[1]


@BilinearForm(dtype=complex)
def scalar_mass(u, v, w):
    return w.weight * u * v


@BilinearForm(dtype=complex)
def curl_curl(u, v, w):
    return dot(w.inv_mu * u.curl, v.curl)


@BilinearForm(dtype=complex)
def electric_mass(u, v, w):
    return dot(w.epsilon * u, v)


@BilinearForm(dtype=complex)
def gauss(u, v, w):
    return dot(w.epsilon * u, v.grad)


class MaxwellSystem:
    def __init__(self, solver, polarization, pairs, profiles):
        self.data = data = solver.mesh_data
        self.axes = solver._physical_axes
        self.length = solver._length
        self.polarization = polarization
        self.vector = len(self.axes) == 3
        self.profiles = profiles
        self.sample_geometry = solver._sample_geometry
        self.spans = {axis: getattr(solver, axis + "_range") for axis in self.axes}
        self.material = CellMaterial(solver.geometry, data.element_tags)
        order = data.info.element_order
        element = (
            tetrahedral_element(order)
            if self.vector
            else (ElementTriP1() if order == 1 else ElementTriP2())
        )
        # Scaling keeps optical and microwave eigenvalues at comparable magnitudes.
        mesh = data.mesh.scaled(1 / self.length)
        self.quadrature_order = 2 * order + 3
        self.basis = basis = Basis(mesh, element, intorder=self.quadrature_order)
        dim = mesh.dim()
        center = np.full((dim, 1), 1 / (dim + 1))
        self.samples = Basis(mesh, element, quadrature=(center, np.ones(1)))
        self.epsilon, self.mu, self.in_pml = self.coefficients(self.samples)
        eps, mu, _ = self.coefficients(basis)
        facets = dirichlet_facets(data, "TE" if self.vector else polarization)
        self.constraints = trace_constraints(basis, pairs, vector=self.vector)
        self.fixed = basis.get_dofs(facets=facets).all()
        if self.vector:
            self.k = asm(curl_curl, basis, inv_mu=1 / mu)
            self.m = asm(electric_mass, basis, epsilon=eps)
            scalar = Basis(
                mesh, ElementTetP1() if order == 1 else ElementTetP2(), quadrature=basis.quadrature
            )
            self.scalar = scalar
            self.gauss = asm(gauss, basis, scalar, epsilon=eps)
            self.scalar_constraints = trace_constraints(scalar, pairs)
            self.scalar_fixed = scalar.get_dofs(facets=facets).all()
            self.gauge = PotentialGauge(mesh, pairs, np.unique(mesh.facets[:, facets]))
        else:
            weight, derivative = (eps, mu) if polarization == "TE" else (mu, eps)
            self.k = asm(scalar_stiffness, basis, cx=1 / derivative[2], cz=1 / derivative[0])
            self.m = asm(scalar_mass, basis, weight=weight[1])

    def coefficients(self, basis):
        coords = basis.global_coordinates() * self.length
        eps, mu = self.material.bulk(*coords)
        stretch = np.ones_like(eps)
        layer = np.zeros(coords[0].shape, dtype=bool)
        for side, profile in self.profiles.items():
            axis = side[0]
            lo, hi = self.spans[axis]
            pos = coords[self.axes.index(axis)]
            depth = profile.thickness - (pos - lo if side.endswith("-") else hi - pos)
            layer |= depth > 0
            stretch["xyz".index(axis)] *= profile.stretch(depth)
        factor = np.prod(stretch, axis=0) / stretch**2
        return eps * factor, mu * factor, layer

    def pencil(self, phases):
        p = prolongation(self.basis.N, self.constraints, phases, self.fixed)
        k, m = p.getH() @ self.k @ p, p.getH() @ self.m @ p
        if not self.vector:
            return k, m, p, k, m
        pins = self.scalar.nodal_dofs[0, self.gauge.pins(phases)]
        fixed = np.concatenate((self.scalar_fixed, pins))
        q = prolongation(self.scalar.N, self.scalar_constraints, phases, fixed)
        # Opposite Bloch phases belong on the test space. Lossy epsilon itself
        # is never conjugated, including in the transpose coupling.
        lower = q.getH() @ self.gauss @ p
        upper = p.getH() @ self.gauss.T @ q
        a = bmat([[k, upper], [lower, None]], format="csr")
        b = block_diag((m, csr_matrix((q.shape[1], q.shape[1]))), format="csr")
        return a, b, p, k, m

    def lossless_rayleigh(self, coeff, mass):
        """Evaluate the nonnegative stiffness form before assembled cancellation.

        At small Bloch phases a nearly constant field has gradient O(phase).
        Its squared gradient remains accurate when subtracting shifted Ritz
        values or multiplying the assembled stiffness loses all digits.
        """
        field = self.basis.interpolate(coeff)
        eps, mu, _ = self.coefficients(self.basis)
        if self.vector:
            integrand = np.sum(abs(field.curl) ** 2 / mu.real, axis=0)
        else:
            weight = mu if self.polarization == "TE" else eps
            integrand = abs(field.grad[0]) ** 2 / weight[2].real
            integrand += abs(field.grad[1]) ** 2 / weight[0].real
        return float(np.sum(integrand * self.basis.dx) / mass)

    def fields(self, coeff, frequency):
        sample = self.samples.interpolate(coeff)
        electric = np.zeros((3, len(self.data.element_tags)), dtype=complex)
        magnetic = np.zeros_like(electric)
        omega_l = 2 * np.pi * frequency * self.length
        if self.vector:
            electric[:] = sample[..., 0]
            if frequency:
                magnetic[:] = 1j * sample.curl[..., 0] / (omega_l * MU_0 * self.mu[..., 0])
        else:
            primary, dual = (
                (electric, magnetic) if self.polarization == "TE" else (magnetic, electric)
            )
            primary[1] = sample[:, 0]
            if frequency:
                factor = (
                    1j / (MU_0 * self.mu[..., 0])
                    if self.polarization == "TE"
                    else -1j / (EPSILON_0 * self.epsilon[..., 0])
                )
                dual[[0, 2]] = (
                    factor[[0, 2]]
                    * np.stack((-sample.grad[1, :, 0], sample.grad[0, :, 0]))
                    / omega_l
                )
        primary = magnetic if self.polarization == "TM" else electric
        intensity = np.sum(abs(primary) ** 2, axis=0) * self.basis.dx.sum(axis=1)
        fraction = (
            float(intensity[self.in_pml[:, 0]].sum() / intensity.sum()) if intensity.sum() else 0.0
        )
        values = dict(
            zip(("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"), (*electric, *magnetic), strict=True)
        )
        fields = PeriodicSampledFields(values=values, **self.sample_geometry)
        return fields, fraction
