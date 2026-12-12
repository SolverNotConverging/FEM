"""User controls and read-only views of modal branch identities."""

from dataclasses import dataclass
from numbers import Integral
from typing import Literal
import re

import numpy as np

from fem.common.errors import ConfigurationError
from fem.common.validation import finite_real, positive_real
from .core import default_gap


def _boolean(value, name):
    if not isinstance(value, (bool, np.bool_)):
        raise ConfigurationError(f"{name} must be boolean.")
    return bool(value)


@dataclass(frozen=True, slots=True, kw_only=True)
class ModeTracking:
    """Continuation controls. A reference is supplied separately to each solve."""

    overlap_threshold: float = 0.5
    degeneracy_tolerance: float | Literal["auto"] = "auto"
    symmetry: str | None = "auto"
    symmetry_tolerance: float = 0.25
    phase_alignment: bool = True

    def __post_init__(self):
        if positive_real(self.overlap_threshold, "overlap_threshold") > 1:
            raise ConfigurationError("overlap_threshold must be in (0, 1].")
        if not (isinstance(self.degeneracy_tolerance, str) and self.degeneracy_tolerance == "auto"):
            positive_real(self.degeneracy_tolerance, "degeneracy_tolerance")
        if self.symmetry is not None and not (
            isinstance(self.symmetry, str) and re.fullmatch(r"auto|Cinfv|C[1-8]v", self.symmetry)
        ):
            raise ConfigurationError(
                "symmetry must be 'auto', None, 'Cinfv' or 'C1v' through 'C8v'."
            )
        positive_real(self.symmetry_tolerance, "symmetry_tolerance")
        _boolean(self.phase_alignment, "phase_alignment")

    def gap(self, order):
        return (
            default_gap(order)
            if self.degeneracy_tolerance == "auto"
            else float(self.degeneracy_tolerance)
        )


def resolve_tracking(tracking, reference=None, *, waveguide=False):
    if not isinstance(tracking, ModeTracking):
        if not _boolean(tracking, "tracking") and reference is None:
            return None
        tracking = ModeTracking()
    if not waveguide and tracking.symmetry not in ("auto", None):
        raise ConfigurationError("Explicit symmetry groups require ModeSolver2D.")
    return tracking


@dataclass(frozen=True, slots=True, kw_only=True)
class ModeSelection:
    """Physical screening of propagation modes, independent of branch tracking."""

    direction: Literal["forward", "backward", "all"] = "forward"
    propagating_only: bool = False
    max_pml_fraction: float | None = 0.5
    max_pml_growth: float | None = 1.1
    propagation_ratio_tolerance: float = 1e-3
    brillouin_zone: Literal["first", "extended"] = "first"

    def __post_init__(self):
        if not isinstance(self.direction, str) or self.direction not in (
            "forward",
            "backward",
            "all",
        ):
            raise ConfigurationError("direction must be 'forward', 'backward', or 'all'.")
        _boolean(self.propagating_only, "propagating_only")
        if not isinstance(self.brillouin_zone, str) or self.brillouin_zone not in (
            "first",
            "extended",
        ):
            raise ConfigurationError("brillouin_zone must be 'first' or 'extended'.")
        if (
            self.max_pml_fraction is not None
            and not 0 <= finite_real(self.max_pml_fraction, "max_pml_fraction") <= 1
        ):
            raise ConfigurationError("max_pml_fraction must lie in [0, 1] or be None.")
        if self.max_pml_growth is not None:
            positive_real(self.max_pml_growth, "max_pml_growth")
        if positive_real(self.propagation_ratio_tolerance, "propagation_ratio_tolerance") > 1:
            raise ConfigurationError("propagation_ratio_tolerance must be in (0, 1].")


DEFAULT_SELECTION = ModeSelection()


def resolve_selection(
    selection, direction="forward", propagation_ratio_tolerance=1e-3, max_pml_fraction=0.5
):
    if selection is None:
        return ModeSelection(
            direction=direction,
            propagation_ratio_tolerance=propagation_ratio_tolerance,
            max_pml_fraction=max_pml_fraction,
        )
    if not isinstance(selection, ModeSelection):
        raise ConfigurationError("selection must be a ModeSelection.")
    if direction != "forward" or propagation_ratio_tolerance != 1e-3 or max_pml_fraction != 0.5:
        raise ConfigurationError(
            "Specify direction, propagation_ratio_tolerance and max_pml_fraction in selection."
        )
    return selection


@dataclass(frozen=True, slots=True)
class ModeIdentity:
    """Branch and symmetry diagnostics for a single native eigenvector."""

    status: str
    overlap: float | None
    subspace_overlap: float | None
    cluster_id: int | None
    cluster_size: int
    branch_ids: tuple[int, ...]
    symmetry_irrep: str | None
    symmetry_partner: int | None
    azimuthal_order: int | None
    phase: complex
    symmetry_resolved: bool

    @classmethod
    def from_metadata(cls, meta):
        return cls(
            meta.get("tracking_status", "untracked"),
            meta.get("tracking_overlap"),
            meta.get("subspace_overlap"),
            meta.get("tracking_cluster", meta.get("degenerate_cluster")),
            meta.get("tracking_cluster_size", meta.get("cluster_size", 1)),
            tuple(meta.get("branch_ids", ())),
            meta.get("symmetry_irrep"),
            meta.get("symmetry_partner"),
            meta.get("azimuthal_order"),
            meta.get("tracking_phase", 1.0 + 0j),
            bool(meta.get("symmetry_resolved", False)),
        )


def _key(mode_id):
    if isinstance(mode_id, bool) or not isinstance(mode_id, Integral) or mode_id < 0:
        raise ConfigurationError("mode_id must be a nonnegative integer.")
    return int(mode_id)


class ModeLookup:
    __slots__ = ()

    def by_id(self, mode_id):
        """Return a uniquely resolved branch. Missing or ambiguous IDs raise KeyError."""
        key = _key(mode_id)
        for mode in self:
            if mode.mode_id == key:
                return mode
        raise KeyError(key)

    def branch_fields(self, mode_id):
        """Phase-aligned fields or a Procrustes frame vector within a shared span."""
        key = _key(mode_id)
        for mode in self:
            if mode.mode_id == key:
                if mode.tracking.phase == 1.0:
                    return mode.fields
                return combine_fields([mode], [mode.tracking.phase], key)
            branches = mode.tracking.branch_ids
            if mode.tracking.status == "subspace" and key in branches:
                group = [m for m in self if m.tracking.branch_ids == branches]
                if len(group) != len(branches):
                    raise ConfigurationError("A transported field requires the complete subspace.")
                row = group[branches.index(key)].metadata
                return combine_fields(group, row["field_coefficients"], key)
        raise KeyError(key)


def combine_fields(modes, coefficients, key):
    """Combine sampled fields without modifying eigenvalues or FE coefficients."""
    fields = modes[0].fields
    metadata = {**fields.metadata, "branch_id": key, "transported": len(modes) > 1}
    if len(modes) > 1 and fields.metadata.get("field_representation") == "periodic-envelope":
        # The tracking inner product includes each mode's propagation phase.
        # Put the sum in a single gauge even when a tie spans the zone cut.
        z = fields.z - fields.mesh_points[:, -1].min()
        beta = modes[0].beta
        coefficients = [
            c * np.exp(-1j * (m.beta.real - beta.real) * z)
            for c, m in zip(coefficients, modes, strict=True)
        ]
        metadata["reference_beta"] = beta
    values = {
        k: sum(c * m.fields.values[k] for c, m in zip(coefficients, modes, strict=True))
        for k in fields.values
    }
    extra = {}
    if hasattr(fields, "sample_element_indices"):
        extra = dict(
            sample_element_indices=fields.sample_element_indices,
            field_representation=fields.metadata["field_representation"],
        )
    return type(fields)(
        fields.coordinates,
        values,
        dimension=fields.dimension,
        mesh_points=fields.mesh_points,
        mesh_cells=fields.mesh_cells,
        material=fields.material,
        metadata=metadata,
        **extra,
    )


class BranchLookup:
    __slots__ = ()

    def branch(self, mode_id):
        """Modes in sweep order with None at missing and unresolved samples."""
        key = _key(mode_id)

        def get(case):
            try:
                return case.by_id(key)
            except KeyError:
                return None

        return tuple(get(case) for case in self)
