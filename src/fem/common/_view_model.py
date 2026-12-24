"""Result adapters, unit-aware viewport identity and inspection text. No GUI dependencies."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

_CARTESIAN_COMPONENTS = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")
_QUANTITIES = ("real", "imag", "magnitude", "phase")
_TRANSVERSE_COMPONENTS = ("Et", "Ht")
_SWEEP_PLOTS = ("Dispersion", "Band diagram", "Frequency sweep")


def _permittivity(description):
    if not isinstance(description, Mapping):
        return None
    for key in ("eps_r", "epsilon", "tensor", "permittivity", "material"):
        if key in description:
            value = description[key]
            if isinstance(value, Mapping):
                return _permittivity(value)
            if value is not None and np.asarray(value).dtype.kind in "fciu":
                return np.asarray(value, dtype=complex)
    return None


def _material_label(name, description):
    epsilon = _permittivity(description)
    if epsilon is None or not epsilon.size:
        return name

    def fmt(value):
        return f"{value.real:.4g}" if value.imag == 0 else f"{value:.4g}"

    if epsilon.ndim == 2 and np.array_equal(epsilon, np.diag(np.diag(epsilon))):
        epsilon = np.diag(epsilon)
    if np.all(epsilon == epsilon.flat[0]):
        label = fmt(epsilon.flat[0])
    elif epsilon.ndim == 2:
        label = "[" + ", ".join("[" + ", ".join(map(fmt, row)) + "]" for row in epsilon) + "]"
    else:
        label = "diag(" + ", ".join(map(fmt, epsilon.ravel())) + ")"
    return f"{name} (εr={label})"


def cell_materials(mesh_data: Any) -> tuple[np.ndarray, list[str]] | None:
    """Associate tags with the complete permittivity, including loss and anisotropy."""
    if mesh_data is None:
        return None
    metadata = mesh_data.metadata
    tags = metadata.get("element_tags")
    if tags is None or len(tags) != len(mesh_data.elements):
        return None
    names = dict(metadata.get("physical_names") or {})
    context = metadata.get("context") or {}
    background = context.get("background_material", context.get("background"))
    materials = {"background": background, "exterior": background}
    for key in ("regions", "materials", "objects"):
        for region in context.get(key) or ():
            if isinstance(region, Mapping) and "name" in region:
                materials[region["name"]] = region
    unique, indices = np.unique(np.asarray(tags), return_inverse=True)
    labels = []
    for tag in unique:
        name = names.get(tag, f"region {tag}")
        labels.append(_material_label(name, materials.get(name)))
    return indices.ravel(), labels


@dataclass(frozen=True)
class View:
    """A view shares a camera only with views in the same coordinate system."""
    space: str
    quantities: tuple[str, ...]
    spatial: bool = False
    plane: bool = False
    chart: bool = False
    pattern: bool = False

    @property
    def angular(self):
        return self.pattern or self.space == "rcs"

    def key(self, quantity):
        # The x domain is frequency in both views, but the ordinate units change.
        if self.space == "frequency":
            return "axes", self.space, quantity
        return ("axes" if self.chart else "vtk"), self.space


def _family(result):
    # Local imports keep fem.show available while public result classes load.
    from fem import (
        AntennaResult, AntennaSweep, ElectrostaticResult, Mode, ModeSet,
        PeriodicMode, PeriodicModeSet, PeriodicSweepResult, ScatteringResult, WaveguideSweepResult,
    )
    from fem.eigenfrequency.results import EigenfrequencyModes, EigenfrequencySweep

    for family, singles, sweeps in (
        ("antenna", (AntennaResult,), (AntennaSweep,)),
        ("electrostatics", (ElectrostaticResult,), ()),
        ("eigenfrequency", (EigenfrequencyModes,), (EigenfrequencySweep,)),
        ("periodic", (PeriodicMode, PeriodicModeSet), (PeriodicSweepResult,)),
        ("scattering", (ScatteringResult,), ()),
        ("waveguide", (Mode, ModeSet), (WaveguideSweepResult,)),
    ):
        if isinstance(result, sweeps):
            return family, result
        if isinstance(result, singles):
            return family, (result,)
    raise TypeError(f"Unsupported result type {type(result).__name__}")


class _Source:
    """Describe available field samples and charts without opening a window."""

    def __init__(self, result: Any):
        self.result = result
        self.family, self.cases = _family(result)
        self._case_index = 0
        self._branch = None
        self._displayed = None
        first = self._case = self.cases[0]
        self.has_modes = hasattr(first, "mode") and hasattr(first, "__len__")
        self.static = self.family == "electrostatics"
        self.scattering = self.family == "scattering"
        self.antenna = self.family == "antenna"
        self.periodic = self.family == "periodic"
        self.xz_modal = self.family in ("periodic", "eigenfrequency")
        self.modal = self.family == "waveguide" or self.xz_modal
        self.sweep = self.cases is result
        self.show_bands = self.sweep and self.family == "eigenfrequency"
        self.show_dispersion = self.sweep and not self.show_bands and hasattr(result, "plot_dispersion")
        self.dimension = self.selected_mode(first, 0).fields.dimension if self.modal else first.dimension
        self.is_3d = self.dimension == 3

    def case(self, index):
        if index != self._case_index:
            self._case = self.cases[index]
            self._case_index = index
        return self._case

    def case_labels(self) -> list[str]:
        if not self.sweep:
            return ["Result"]
        if self.show_bands:
            return [f"k = {tuple(map(float, point))}" for point in self.result.kpoints]
        return [f"Case {i} · {float(frequency) / 1e9:.6g} GHz"
                for i, frequency in enumerate(self.result.frequencies)]

    def components(self, case: Any) -> list[str]:
        if self.antenna:
            components = ["S-parameters"]
            if case.electric_field is not None:
                components.append("Total E")
            if case.magnetic_field is not None:
                components.append("Total H")
            if case.surface_current is not None and len(case.surface_current):
                components.append("Surface current")
            if case.huygens is not None:
                from fem.antenna.visualization import PATTERNS
                components.extend(PATTERNS)
            if self.sweep:
                components.append("Frequency sweep")
            return components
        if self.scattering:
            from fem.scattering.visualization import field_views
            return field_views(case)
        if self.static:
            from fem.electrostatics.result_api import viewer_components
            return viewer_components(case)
        components = ["E", "H", *_CARTESIAN_COMPONENTS]
        if self.show_dispersion:
            components.append("Dispersion")
        if self.show_bands:
            components.append("Band diagram")
        return components

    def view(self, component: str) -> View:
        if component == "Band diagram":
            return View("bands", ("Frequency",), chart=True)
        if component == "Dispersion":
            return View("dispersion", ("neff",), chart=True)
        if self.static:
            voltage = self.dimension == 1 and component == "potential"
            return View("potential" if voltage else "field", ("real",), spatial=True,
                        chart=not self.is_3d)
        if self.antenna:
            from fem.antenna.visualization import PATTERNS
            if component in PATTERNS:
                return View(component, ("dBi",), pattern=True)
            if component == "Frequency sweep":
                return View("frequency", ("dB", "phase"), chart=True)
            if component == "S-parameters":
                return View("network", ("dB", "phase"), chart=True)
            return View("field", ("real", "imag"), spatial=True)
        if component == "RCS":
            return View("rcs", ("m²" if self.is_3d else "m",), chart=not self.is_3d)
        scalar = self.modal and component in _CARTESIAN_COMPONENTS
        return View("field" if self.is_3d else "plane", _QUANTITIES if scalar else _QUANTITIES[:3],
                    spatial=True, plane=scalar and self.dimension == 2)

    def mesh_data(self, case: Any) -> Any:
        mesh = getattr(case, "mesh_data", getattr(case, "_mesh_snapshot", None))
        return mesh[0] if isinstance(mesh, tuple) else mesh

    def selected_mode(self, case, index):
        if not self.has_modes:
            return case
        mode = case.mode(index)
        if self._displayed is not None and self._displayed[0] is mode and self._displayed[2] == self._branch:
            return self._displayed[1]
        phase = mode.metadata.get("tracking_phase", 1.)
        if "channel_transform" in case.metadata and case.metadata["channel_methods"][index] != "native":
            shown = replace(mode, fields=case.channel_fields(index+1), residual=None,
                            divergence_residual=None, polarization=None)
        elif phase != 1.:
            shown = replace(mode, fields=case.branch_fields(mode.mode_id))
        elif (mode.tracking.status == "subspace" and self._branch in mode.tracking.branch_ids
              and "field_coefficients" in mode.metadata):
            shown = replace(mode, fields=case.branch_fields(self._branch))
        else:
            return mode
        self._displayed = mode, shown, self._branch
        return shown

    def follow_mode(self, previous, case, index):
        """Keep the chosen branch through rank swaps and unresolved spans."""
        if not (self.sweep and self.has_modes and self.modal):
            return index
        old = previous.mode(index).metadata
        if "tracking_status" not in old:
            return index
        if old.get("mode_id") is not None or self._branch not in old["branch_ids"]:
            self._branch = old.get("mode_id")
        if self._branch is not None:
            for rank, mode in enumerate(case):
                if mode.mode_id == self._branch:
                    return rank
            for rank, mode in enumerate(case):
                if mode.mode_id is None and self._branch in mode.metadata["branch_ids"]:
                    return rank
        return index

    def info(self, case: Any, mode: int) -> str:
        selected = self.selected_mode(case, mode)
        summary = []
        transported = self.modal and selected.fields.metadata.get("transported")
        if self.family == "eigenfrequency" and not transported:
            summary.append(f"f = {selected.frequency / 1e9:.6g} GHz   ·   Q = {selected.quality_factor:.5g}")
        elif self.static:
            unit = ("J/m²", "J/m", "J")[self.dimension - 1]
            summary.append(f"energy = {case.energy:.6g} {unit}")
        elif hasattr(case, "frequency"):
            summary.append(f"{case.frequency / 1e9:.6g} GHz")
        if self.antenna:
            summary.extend((f"incident {case.incident_power:.4g} W",
                            f"accepted {case.accepted_power:.4g} W", f"radiated {case.radiated_power:.4g} W"))
            if "surface_loss_w" in case.metadata:
                summary.append(f"surface loss {case.metadata['surface_loss_w']:.4g} W")
        methods = getattr(case, "metadata", {}).get("channel_methods")
        if methods is not None and methods[mode] != "native":
            summary.append(f"Channel {mode+1} · {methods[mode].replace('_', ' ')}")
        elif hasattr(selected, "neff") and not transported:
            neff = complex(selected.neff)
            summary.append(f"neff = {neff.real:.6g} {neff.imag:+.3g}j")
        if "port_mesh" in getattr(case, "metadata", {}) and selected.metadata.get("classification"):
            summary.append(selected.metadata["classification"].capitalize())
        pol = getattr(selected, "polarization", None)
        if pol:
            summary.append(str(pol))
        info = getattr(case, "solve_info", {})
        selected_info = getattr(selected, "metadata", {})
        if transported:
            summary.append(f"Transported branch {selected.fields.metadata['branch_id']}")
        elif selected_info.get("mode_id") is not None:
            summary.append(f"Branch {selected_info['mode_id']}")
        elif selected_info.get("tracking_status") == "subspace":
            branches = ", ".join(map(str, selected_info["branch_ids"]))
            summary.append(f"Unresolved branches {branches}")
        elif selected_info.get("tracking_status") == "rank_deficient":
            summary.append("Incomplete subspace")
        if selected_info.get("symmetry_irrep"):
            summary.append(selected_info["symmetry_irrep"])
        if info.get("truncated_degenerate_cluster"):
            summary.append("Truncated cluster")
        methods = info.get("methods", {})
        method = (selected_info.get("eigensolver") or info.get("method")
                  or (methods.get(pol) if isinstance(methods, Mapping) else None)
                  or info.get("eigensolver") or info.get("backend"))
        if method:
            summary.append(str(method))
        convergence = info.get("mesh_converged", info.get("adaptive_converged"))
        history = info.get("adaptive_history", ())
        if (info.get("max_refinements") == 0 or info.get("mesh_refinements") == 0
                or len(history) == 1 and info.get("stopping_reason") == "refinement_limit"):
            summary.append("Fixed mesh")
        elif convergence is not None:
            summary.append("Mesh converged" if convergence else "Mesh unconverged")
        else:
            summary.append("Mesh unchecked")
        if info.get("pml_converged") is not None:
            summary.append("PML converged" if info["pml_converged"] else "PML unconverged")
        if info.get("warnings"):
            summary.append("Warnings in solve details")
        return "   ·   ".join(summary)

    def details(self, case, index):
        """Keep histories and warnings available without expanding field arrays."""
        mode = self.selected_mode(case, index)
        info = getattr(case, "solve_info", {})
        rows = [self.info(case, index)]
        if self.antenna:
            for region, faces in case.metadata.get("face_impedance_losses_w", {}).items():
                for side, loss in faces.items():
                    rows.append(f"Region {region} · {side} face loss = {loss:.6g} W")
        for key in ("tracking_status", "tracking_overlap", "subspace_overlap", "branch_ids",
                    "symmetry_resolved", "symmetry_projection", "azimuthal_order", "mesh_neff_change",
                    "candidate_tolerance", "native_neff"):
            value = getattr(mode, "metadata", {}).get(key)
            if value is not None:
                rows.append(f"{key} = {value}")
        if self.modal and mode.fields.metadata.get("transported"):
            rows.append(f"Native eigenvector {index}")
        for name in ("residual", "gauss_residual", "pml_fraction", "divergence_residual"):
            value = getattr(mode, name, None)
            if value is not None:
                rows.append(f"{name} = {value:.6g}")
        for name in ("requested_backend", "backend", "selection_reason", "fallback_reason",
                     "device", "precision", "factorizer", "solve_seconds", "element_order",
                     "quadrature_order", "ndofs", "linear_backward_errors", "algebraic_residual",
                     "charge_imbalance", "adaptive_residual", "adaptive_tolerance", "mesh_converged",
                     "pml_checked", "pml_converged", "warnings", "stopping_reason"):
            if name in info and info[name] is not None:
                rows.append(f"{name} = {info[name]}")
        diagnostics = info.get("mode_diagnostics", ())
        if index < len(diagnostics):
            rows.extend(f"{name} = {value}" for name, value in diagnostics[index].items())
        for entry in info.get("adaptive_history", ()):
            rows.append("   ".join(f"{key} = {entry[key]}" for key in
                                  ("refinement", "elements", "field_dofs", "residual", "status")
                                  if key in entry))
        mesh = self.mesh_data(case)
        if mesh is not None:
            labels = cell_materials(mesh)
            if labels is not None:
                rows.extend(["", "Materials", *labels[1]])
        return "\n".join(rows)
