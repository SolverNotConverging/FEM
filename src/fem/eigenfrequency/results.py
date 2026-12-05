"""Complex resonances and sampled Bloch dispersion."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from fem.common.errors import ConfigurationError
from fem.periodic.results import PeriodicSampledFields, _readonly


def sample_geometry(mesh):
    """Immutable, shared cell-center sampling geometry for a mode set or sweep."""
    return dict(
        coordinates=_readonly(mesh.nodes[mesh.elements].mean(axis=1), float, "centers"),
        mesh_points=_readonly(mesh.nodes, float, "mesh points"),
        mesh_cells=_readonly(mesh.elements, np.int64, "mesh cells"),
        sample_element_indices=_readonly(np.arange(len(mesh.elements)), np.int64, "sample owners"),
        dimension=len(mesh.axes),
        field_representation="physical",
    )


@dataclass(frozen=True)
class EigenfrequencyMode:
    frequency: complex
    polarization: str
    residual: float
    fields: PeriodicSampledFields
    pml_fraction: float
    pml_frequency_change: complex | None = None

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
class EigenfrequencyModes(Sequence):
    modes: tuple
    mesh_data: object
    kpoint: tuple
    solve_info: dict

    @property
    def metadata(self):
        return self.mesh_data.metadata

    def __getitem__(self, index):
        return self.modes[index]

    def __len__(self):
        return len(self.modes)

    def mode(self, index=0):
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

        if component not in ("E", "H"):
            raise ConfigurationError("Select the E or H vector.")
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

    @property
    def relative_width(self):
        return (
            2
            * (self.upper_frequency - self.lower_frequency)
            / (self.upper_frequency + self.lower_frequency)
        )


@dataclass(frozen=True)
class EigenfrequencySweep(Sequence):
    cases: tuple
    lossless_bands: bool

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, index):
        return self.cases[index]

    @property
    def frequencies(self):
        return np.stack([case.frequencies for case in self.cases])

    def save(self, path):
        from .result_api import save_result

        return save_result(self, path)

    def show(self, *, block=True):
        from fem.common.viewer import show

        return show(self, block=block)

    def plot(self, *, case=0, mode=0, component="E", quantity="real"):
        return self[case].plot(mode=mode, component=component, quantity=quantity)

    def sampled_gaps(self):
        """Positive intervals between adjacent frequency-ordered bands on this sample."""
        if not self.lossless_bands:
            raise ConfigurationError(
                "Sampled gaps require a lowest-band sweep of a lossless closed or periodic cell."
            )
        bands = self.frequencies.real
        gaps = []
        for i in range(bands.shape[1] - 1):
            left = int(np.argmax(bands[:, i]))
            right = int(np.argmin(bands[:, i + 1]))
            lo, hi = bands[left, i], bands[right, i + 1]
            if hi > lo:
                gaps.append(SampledGap(lo, hi, self[left].kpoint, self[right].kpoint, i + 1))
        return tuple(gaps)

    def plot_dispersion(self):
        """Plot real frequencies in sweep order and shade gaps between sampled lossless bands."""
        from matplotlib.figure import Figure
        from matplotlib.ticker import EngFormatter

        figure = Figure(layout="constrained")
        axes = figure.subplots()
        samples = np.arange(len(self))
        # Targeted or lossy solves rank poles by distance to a shift. Their
        # column indices do not establish a band identity between k-points.
        axes.plot(
            samples,
            self.frequencies.real,
            marker=".",
            linestyle="-" if self.lossless_bands else "none",
        )
        names = ", ".join("k" + axis for axis in self[0].solve_info["periodic_axes"])
        xlabel = f"Reduced wavevector ({names}) in sweep order" if names else "Sample index"
        axes.set(xlabel=xlabel, ylabel="Real eigenfrequency (Hz)")
        ticks = np.unique(np.linspace(0, len(self) - 1, min(len(self), 5), dtype=int))
        labels = ["(" + ", ".join(f"{k:.3g}" for k in self[i].kpoint) + ")" for i in ticks]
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
                axes.axhspan(
                    gap.lower_frequency,
                    gap.upper_frequency,
                    color="seagreen",
                    alpha=0.18,
                    label=label,
                    zorder=0,
                )
            if axes.patches:
                axes.legend(title="Sampled gaps", fontsize="small")
            elif len(self[0]) > 1:
                axes.set_title("Photonic bands · no sampled gap")
        return figure
