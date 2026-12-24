"""Complex resonances and sampled Bloch dispersion."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType

import numpy as np

from fem.tracking.api import BranchLookup, ModeLookup
from fem.common.contracts import IndexedMode, indexed_modes

from fem.common.errors import ConfigurationError
from fem.common.diagnostics import SolveInfo
from fem.periodic.results import PeriodicSampledFields
from fem.common.arrays import readonly


def sample_geometry(mesh):
    """Immutable, shared cell-center sampling geometry for a mode set or sweep."""
    return dict(
        coordinates=readonly(mesh.cell_centers, float, "centers"),
        mesh_points=readonly(mesh.nodes, float, "mesh points"),
        mesh_cells=readonly(mesh.elements, np.int64, "mesh cells"),
        sample_element_indices=readonly(np.arange(len(mesh.elements)), np.int64, "sample owners"),
        dimension=len(mesh.axes),
        field_representation="physical",
    )


@dataclass(frozen=True)
class EigenfrequencyMode(IndexedMode):
    frequency: complex
    polarization: str
    residual: float
    fields: PeriodicSampledFields
    pml_fraction: float
    pml_frequency_change: complex | None = None
    index: int = 0
    metadata: Mapping = field(default_factory=lambda: MappingProxyType({}), compare=False)

    @property
    def quality_factor(self):
        """Total Q with exp(+i omega t). Positive imaginary frequency denotes decay."""
        if self.pml_frequency_change is not None and abs(self.frequency.imag) <= max(
            abs(self.pml_frequency_change.imag), 1e-12 * abs(self.frequency.real)
        ):
            return np.nan
        if self.frequency == 0:
            return np.nan
        return self.frequency.real / (2 * self.frequency.imag) if self.frequency.imag else np.inf


@dataclass(frozen=True)
class EigenfrequencyModes(ModeLookup, Sequence):
    modes: tuple
    mesh_data: object
    kpoint: tuple
    solve_info: SolveInfo

    def __post_init__(self):
        object.__setattr__(self, "modes", indexed_modes(self.modes))
        if not isinstance(self.solve_info, SolveInfo):
            object.__setattr__(self, "solve_info", SolveInfo(self.solve_info))
        tracking = self.solve_info.get("mode_tracking")
        if tracking is not None:
            object.__setattr__(self, "modes", tuple(
                replace(mode, metadata=row) for mode, row in zip(self.modes, tracking, strict=True)))

        for mode in self.modes:
            object.__setattr__(mode, "_mesh_snapshot", self.mesh_data)

    @property
    def metadata(self):
        return self.mesh_data.metadata

    def __getitem__(self, index):
        return self.modes[index]

    def __len__(self):
        return len(self.modes)

    def mode(self, index=0):
        if (isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer))
                or not 0 <= index < len(self)):
            raise IndexError(f"mode must be an integer in 0..{len(self)-1}.")
        return self.modes[index]

    @property
    def dimension(self):
        return len(self.mesh_data.axes)

    @property
    def frequencies(self):
        return np.array([mode.frequency for mode in self])

    def save(self, path):
        from .result_api import save_result

        return save_result(self, path)

    def plot(self, *, mode=0, component="E", quantity="real"):
        from fem.common.viewer import plot_mode_vector

        if component not in ("E", "H", "Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
            raise ConfigurationError("Select E, H or a Cartesian component.")
        return plot_mode_vector(self, mode, component, quantity)

    def show(self, *, block=True):
        from fem.common.viewer import show

        return show(self, block=block)


@dataclass(frozen=True)
class SampledGap:
    lower_frequency: float
    upper_frequency: float
    lower_kpoint: tuple
    upper_kpoint: tuple
    lower_band: int
    mesh_uncertainty: float | None = None
    mesh_resolved: bool | None = None

    @property
    def relative_width(self):
        return (
            2
            * (self.upper_frequency - self.lower_frequency)
            / (self.upper_frequency + self.lower_frequency)
        )


@dataclass(frozen=True)
class EigenfrequencySweep(BranchLookup, Sequence):
    cases: Sequence
    lossless_bands: bool

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, index):
        return self.cases[index]

    @property
    def frequencies(self):
        if hasattr(self.cases, "frequencies"):
            return self.cases.frequencies
        return np.stack([case.frequencies for case in self.cases])

    @property
    def kpoints(self):
        if hasattr(self.cases, "kpoints"):
            return self.cases.kpoints
        return tuple(case.kpoint for case in self.cases)

    @property
    def solve_info(self):
        if hasattr(self.cases, "solve_info"):
            return self.cases.solve_info
        return tuple(case.solve_info for case in self.cases)

    def save(self, path):
        from .result_api import save_result

        return save_result(self, path)

    def show(self, *, block=True):
        from fem.common.viewer import show

        return show(self, block=block)

    def plot(self, *, case=0, mode=0, component="E", quantity="real"):
        return self[case].plot(mode=mode, component=component, quantity=quantity)

    def sampled_gaps(self):
        """Positive intervals and mesh checks between adjacent sampled bands."""
        if not self.lossless_bands:
            raise ConfigurationError(
                "Sampled gaps require a lowest-band sweep of a lossless closed or periodic cell."
            )
        bands = self.frequencies.real
        points = self.kpoints
        reports = self.solve_info
        changes = [info.get("mesh_frequency_changes") for info in reports]
        drift = None
        if all(change is not None for change in changes):
            drift = np.max(abs(np.asarray(changes).real), axis=0)
        verified = all(info.get("mesh_converged") for info in reports)
        gaps = []
        for i in range(bands.shape[1] - 1):
            left = int(np.argmax(bands[:, i]))
            right = int(np.argmin(bands[:, i + 1]))
            lo, hi = bands[left, i], bands[right, i + 1]
            if hi > lo:
                uncertainty = None if drift is None else float(drift[i] + drift[i + 1])
                resolved = None if uncertainty is None else bool(verified and hi - lo > uncertainty)
                gaps.append(
                    SampledGap(lo, hi, points[left], points[right], i + 1, uncertainty, resolved)
                )
        return tuple(gaps)

    def plot_dispersion(self):
        """Plot real frequencies in sweep order and shade gaps between sampled lossless bands."""
        from matplotlib.figure import Figure
        from matplotlib.ticker import EngFormatter
        from fem.tracking.core import branch_columns

        figure = Figure(layout="constrained")
        axes = figure.subplots()
        samples = np.arange(len(self))
        # Targeted or lossy solves rank poles by distance to a shift. Their
        # column indices do not establish a band identity between k-points.
        frequencies = self.frequencies.real
        tracked = branch_columns(frequencies, self.solve_info)
        if tracked is None:
            axes.plot(samples, frequencies, marker=".", linestyle="-" if self.lossless_bands else "none")
        else:
            values, ids, unresolved = tracked
            for column, key in enumerate(ids):
                axes.plot(samples, values[:, column], ".-", label=f"Branch {key}")
            if unresolved:
                axes.scatter(*zip(*unresolved, strict=True), marker="x", color="0.35", label="Unresolved")
        names = ", ".join("k" + axis for axis in self.solve_info[0]["periodic_axes"])
        xlabel = f"Reduced wavevector ({names}) in sweep order" if names else "Sample index"
        axes.set(xlabel=xlabel, ylabel="Real eigenfrequency (Hz)")
        ticks = np.unique(np.linspace(0, len(self) - 1, min(len(self), 5), dtype=int))
        points = self.kpoints
        labels = ["(" + ", ".join(f"{k:.3g}" for k in points[i]) + ")" for i in ticks]
        axes.set_xticks(ticks, labels if names else ticks)
        axes.set_title("Photonic bands" if self.lossless_bands else "Sampled resonances")
        if self.lossless_bands:
            formatter = EngFormatter(unit="Hz", places=2)
            for gap in self.sampled_gaps():
                label = (
                    f"Bands {gap.lower_band}–{gap.lower_band + 1}   "
                    f"{formatter(gap.lower_frequency)} – {formatter(gap.upper_frequency)}"
                    f"   ({gap.relative_width:.1%})"
                )
                if gap.mesh_uncertainty is None:
                    label += " · mesh unchecked"
                else:
                    label += f" · mesh drift {formatter(gap.mesh_uncertainty)}"
                    if not gap.mesh_resolved:
                        label += " · unresolved"
                axes.axhspan(
                    gap.lower_frequency,
                    gap.upper_frequency,
                    color="seagreen" if gap.mesh_resolved else "slategrey",
                    alpha=0.18,
                    label=label,
                    zorder=0,
                )
            if axes.patches:
                axes.legend(title="Sampled gaps", fontsize="small")
            elif self.frequencies.shape[1] > 1:
                axes.set_title("Photonic bands · no sampled gap")
        return figure
