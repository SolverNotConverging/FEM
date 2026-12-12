"""Dispersion plots shared by waveguide and periodic mode solvers."""
import numpy as np
from .errors import ConfigurationError


def plot_dispersion(frequencies, neff, *, show=True, connect=True):
    """Plot Re(neff) and Im(neff), with a trace per mode on each panel.

    Frequencies are in hertz. ``neff`` has shape (frequencies, modes), with
    each column giving a mode's values through the supplied sweep. Set
    ``connect=False`` for unconnected samples when mode ordering can change.
    Return the Matplotlib figure; ``show=False`` supports saving without a window.
    """
    return _draw(frequencies, neff, show, connect)


def _draw(frequencies, neff, show, connect, labels=None, unresolved=(), periods=None):
    from .constants import C_0
    from matplotlib import pyplot as plt

    frequencies = np.asarray(frequencies, dtype=float)
    values = np.ma.asarray(neff, dtype=complex)
    if values.ndim == 1:
        values = values[:, None]
    if (frequencies.ndim != 1 or not len(frequencies) or not np.isfinite(frequencies).all()
            or np.any(frequencies <= 0) or values.ndim != 2
            or values.shape[0] != len(frequencies) or not (values.shape[1] or unresolved)
            or not np.isfinite(values.compressed()).all()):
        raise ConfigurationError('Use positive frequencies in Hz and finite neff with shape (frequencies, modes).')
    if not isinstance(show, bool):
        raise ConfigurationError('show must be a boolean.')
    if not isinstance(connect, bool):
        raise ConfigurationError('connect must be a boolean.')
    order = np.argsort(frequencies, kind='stable')
    phase_scale = None if periods is None else 2*np.pi*frequencies[order]*periods[order]/C_0
    if show:
        figure, axes = plt.subplots(2, 1, sharex=True, figsize=(8, 7))
    else:
        from matplotlib.figure import Figure
        figure = Figure(figsize=(8, 7))
        axes = figure.subplots(2, 1, sharex=True)
    for index in range(values.shape[1]):
        label = f'Mode {index}' if labels is None else f'Branch {labels[index]}'
        if connect:
            x, y = frequencies[order]/1e9, values[order, index].real
            if phase_scale is not None:
                # Break a first-zone wrap without losing either endpoint.
                phase = y.filled(np.nan) * phase_scale
                wraps = np.flatnonzero(abs(np.diff(phase)) > np.pi) + 1
                if wraps.size:
                    x = np.insert(x, wraps, np.nan)
                    y = np.insert(y.filled(np.nan), wraps, np.nan)
            line, = axes[0].plot(x, y, 'o-', label=label)
            axes[1].plot(frequencies[order]/1e9, values[order, index].imag,
                         'o-', color=line.get_color(), label=label)
        else:
            points = axes[0].scatter(frequencies[order]/1e9, values[order, index].real,
                                     s=24, label=label)
            axes[1].scatter(frequencies[order]/1e9, values[order, index].imag,
                            s=24, color=points.get_facecolor()[0], label=label)
    if unresolved:
        indices, samples = zip(*unresolved, strict=True)
        for axis, component in zip(axes, (np.real, np.imag), strict=True):
            axis.scatter(frequencies[list(indices)]/1e9, component(samples),
                         marker="x", color="0.35", label="Unresolved")
    axes[0].set(ylabel='Re(neff)', title='Mode dispersion')
    axes[1].set(xlabel='Frequency (GHz)', ylabel='Im(neff)')
    for axis in axes:
        axis.grid(alpha=.25)
        axis.legend()
    figure.tight_layout()
    if show:
        plt.show()
    return figure


def plot_modal_sweep(frequencies, indices, *, connect, show, reports=None):
    """Keep missing mode orders masked where a solve returned fewer modes."""
    from fem.tracking.core import branch_columns

    rows = tuple(indices)
    periods = None
    if reports and any(r.get("brillouin_zone") == "first" for r in reports):
        periods = np.array([r["period"] if r.get("brillouin_zone") == "first" else np.nan
                            for r in reports])
    tracked = branch_columns(rows, reports)
    if tracked is not None:
        values, labels, unresolved = tracked
        return _draw(frequencies, values, show, True if connect is None else connect, labels, unresolved, periods)
    values = np.ma.masked_all((len(rows), max(map(len, rows))), dtype=complex)
    for index, row in enumerate(rows):
        values[index, :len(row)] = row
    return _draw(frequencies, values, show, False if connect is None else connect, periods=periods)
