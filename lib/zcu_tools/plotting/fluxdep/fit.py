"""Matplotlib fit overlays for processed flux-dependent spectra."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import NDArray

from zcu_tools.analysis.fluxdep.models import (
    SpectrumResult,
    TransitionDict,
    energy2transition,
    spectrum_device_value_at_flux,
    transitions_with_freqs,
)
from zcu_tools.analysis.fluxdep.processing import cast2real_and_norm
from zcu_tools.analysis.fluxdep.search import DatabaseSearchResult
from zcu_tools.plotting.fluxdep.palette import KEPT_COLOR, transition_color


@dataclass(frozen=True)
class FitDisplay:
    """Fit overlay presentation, independent of the search inputs.

    xlim/ylim are normalized flux/GHz axis endpoints; None uses auto limits.
    show_const_freq toggles frequency references. plot_transitions overrides
    displayed line choices only; None uses the fit choices.
    """

    xlim: tuple[float, float] | None = None
    ylim: tuple[float, float] | None = None
    show_const_freq: bool = True
    plot_transitions: TransitionDict | None = None


@dataclass(frozen=True, slots=True)
class _Background:
    """Spectrum and nonempty axes/signals after dropping all-NaN rows/columns."""

    spec_type: str
    fluxs: NDArray[np.float64]
    freqs: NDArray[np.float64]
    signals: NDArray[np.complex128]


# ADR-0072: shared diagnostic rendering takes analysis results, not GUI state.
# tolerated: Scripts and the GUI share this confirmed API; each argument is an independent figure input.
def render_fit_figure(  # noqa: PLR0913
    figure: Figure,
    spectrums: Mapping[str, SpectrumResult],
    t_fluxs: NDArray[np.float64],
    energies: NDArray[np.float64],
    transitions: TransitionDict,
    s_fluxs: NDArray[np.float64],
    s_freqs: NDArray[np.float64],
    r_f: float | None = None,
    sample_f: float | None = None,
    *,
    device_axis: str | None = None,
    title: str = "",
    display: FitDisplay | None = None,
    attribution: DatabaseSearchResult | None = None,
) -> None:
    """Render the full fit visualisation onto ``figure`` (cleared first).

    spectrums maps names to aligned spectra on reduced flux and GHz axes.
    t_fluxs/energies are the reduced-flux grid and absolute GHz energies from
    fit_model_energies. transitions is the compiled fit's transition set.
    s_fluxs/s_freqs are paired fit observations in reduced flux and GHz.
    r_f/sample_f provide GHz references and fill the corresponding transition
    fields when given. device_axis names a spectrum whose offset and nonzero
    signed period set the top native axis; None omits it. An unknown name raises
    KeyError. title is optional; display=None uses auto limits and all fit lines.
    attribution colors explained observations by transition and draws unexplained
    observations as gray hollow circles. When provided, s_fluxs and s_freqs
    must follow the same point-by-point order as the result. None draws all
    observations one color.
    Invalid numeric/transition data errors propagate. Input arrays are not changed.
    """
    axis_spectrum = spectrums[device_axis] if device_axis is not None else None
    if display is None:
        display = FitDisplay()
    figure.clear()
    ax = figure.add_subplot(1, 1, 1)

    # The transition model needs r_f / sample_f keys present for the categories
    # that use them; inject the provided ones so a 'mirror' / 'red side' display
    # subset never raises a missing-key error.
    sim_transitions = transitions_with_freqs(
        display.plot_transitions
        if display.plot_transitions is not None
        else transitions,
        r_f,
        sample_f,
    )

    plot_spectrum_backgrounds(ax, spectrums)
    plot_model_lines(
        ax,
        t_fluxs,
        energies,
        sim_transitions,
        transitions_with_freqs(transitions, r_f, sample_f),
    )
    _plot_fit_points(ax, s_fluxs, s_freqs, attribution)
    if display.show_const_freq:
        _plot_constant_freqs(ax, r_f, sample_f)

    ax.set_xlabel("Flux")
    ax.set_ylabel("Frequency (GHz)")
    if title:
        ax.set_title(title)
    handles, labels = ax.get_legend_handles_labels()
    keep = [
        (handle, label)
        for handle, label in zip(handles, labels, strict=False)
        if not label.startswith("_")
    ]
    if keep:
        ax.legend(
            [handle for handle, _ in keep],
            [label for _, label in keep],
            fontsize=7,
            loc="upper right",
        )

    # Limits: explicit override, else auto (notebook auto_derive_limits parity).
    auto_x, auto_y = derive_auto_limits(spectrums, s_fluxs, s_freqs, r_f, sample_f)
    ax.set_xlim(*(display.xlim if display.xlim is not None else auto_x))
    ax.set_ylim(*(display.ylim if display.ylim is not None else auto_y))

    if axis_spectrum is not None:
        _add_device_axis(ax, axis_spectrum)
    figure.tight_layout()


def derive_auto_limits(
    spectrums: Mapping[str, SpectrumResult],
    s_fluxs: NDArray[np.float64],
    s_freqs: NDArray[np.float64],
    r_f: float | None = None,
    sample_f: float | None = None,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Auto (x, y) limits matching the notebook visualiser's ``auto_derive_limits``.

    Accumulates the min/max over the same traces the plotly ``FreqFluxDependVisualizer``
    does: each spectrum's background (flux × freq) range, the selected points, and
    the constant-frequency reference lines (r_f / half·sample_f / mirror r_f).
    Returns ``((x_min, x_max), (y_min, y_max))``; falls back to a unit box if there
    is nothing to bound.
    """
    xs_lo, xs_hi = np.inf, -np.inf
    ys_lo, ys_hi = np.inf, -np.inf

    def _acc_x(lo: float, hi: float) -> None:
        nonlocal xs_lo, xs_hi
        xs_lo, xs_hi = min(xs_lo, lo), max(xs_hi, hi)

    def _acc_y(lo: float, hi: float) -> None:
        nonlocal ys_lo, ys_hi
        ys_lo, ys_hi = min(ys_lo, lo), max(ys_hi, hi)

    for entry in spectrums.values():
        usable = _usable_background(entry)
        if usable is None:
            continue
        # Signals are unused here; the shared filtering keeps limits consistent
        # with the rendered background.
        _acc_x(float(usable.fluxs.min()), float(usable.fluxs.max()))
        _acc_y(float(usable.freqs.min()), float(usable.freqs.max()))

    if s_fluxs.size:
        _acc_x(float(np.min(s_fluxs)), float(np.max(s_fluxs)))
    if s_freqs.size:
        _acc_y(float(np.min(s_freqs)), float(np.max(s_freqs)))

    for freq, _label in _constant_freqs(r_f, sample_f):
        _acc_y(freq, freq)

    if not np.isfinite(xs_lo):
        xs_lo, xs_hi = 0.0, 1.0
    if not np.isfinite(ys_lo):
        ys_lo, ys_hi = 0.0, 1.0
    return (xs_lo, xs_hi), (ys_lo, ys_hi)


def _constant_freqs(
    r_f: float | None, sample_f: float | None
) -> list[tuple[float, str]]:
    """The (freq, label) constant-frequency reference lines that are set (non-None)."""
    lines: list[tuple[float, str]] = []
    if r_f is not None:
        lines.append((r_f, "r_f"))
    if sample_f is not None:
        lines.append((0.5 * sample_f, "half sample_f"))
    if sample_f is not None and r_f is not None:
        lines.append((sample_f - r_f, "mirror r_f"))
    return lines


def _axis_resolution(axis: NDArray[np.float64]) -> float:
    """Points per unit along one axis, (points - 1) / range; 0 without a range."""
    span = float(np.max(axis) - np.min(axis))
    return (axis.size - 1) / span if span > 0 else 0.0


def _usable_background(
    entry: SpectrumResult,
) -> _Background | None:
    """Return background without all-NaN rows/columns, or None if empty."""
    spect = entry["spectrum"]
    signals = spect["signals"]
    flux_mask = np.any(~np.isnan(signals), axis=1)
    freq_mask = np.any(~np.isnan(signals), axis=0)
    if not flux_mask.any() or not freq_mask.any():
        return None
    return _Background(
        entry.get("type", "TwoTone"),
        np.asarray(spect["fluxs"], dtype=np.float64)[flux_mask],
        np.asarray(spect["freqs"], dtype=np.float64)[freq_mask],
        signals[flux_mask, :][:, freq_mask],
    )


def plot_spectrum_backgrounds(
    ax: Axes, spectrums: Mapping[str, SpectrumResult]
) -> None:
    """Draw each spectrum's normalised amplitude as a gray_r heatmap.

    Each result supplies aligned flux and GHz axes and device-major signals.
    OneTone uses smoothed magnitude; TwoTone (also the default when type is
    absent) uses phase centering and normalization. Invalid data errors propagate.

    Spectra paint from low to high resolution, so a fine scan stays visible
    where it overlaps a coarse one. Resolution is the geometric mean of both
    axes' (points - 1) / range after dropping all-NaN rows; an axis with a
    single point or no range counts as 0. Equal resolutions keep insertion
    order. All backgrounds stay below the simulation lines and points.
    """
    backgrounds = []
    for entry in spectrums.values():
        usable = _usable_background(entry)
        if usable is not None:
            backgrounds.append(usable)
    backgrounds.sort(
        key=lambda background: np.sqrt(
            _axis_resolution(background.fluxs) * _axis_resolution(background.freqs)
        )
    )
    for background in backgrounds:
        real = cast2real_and_norm(
            background.signals, use_phase=background.spec_type != "OneTone"
        )
        ax.pcolormesh(
            background.fluxs,
            background.freqs,
            real.T,
            cmap="gray_r",
            shading="auto",
            zorder=0,
        )


def plot_model_lines(
    ax: Axes,
    t_fluxs: NDArray[np.float64],
    energies: NDArray[np.float64],
    transitions: TransitionDict,
    reference_transitions: TransitionDict | None = None,
) -> None:
    """Draw model frequencies with colors indexed by the full compiled fit.

    t_fluxs is the reduced-flux grid, and energies holds absolute GHz energies
    per row. transitions chooses the displayed lines. reference_transitions
    optionally defines the full palette; otherwise use the displayed order.
    Missing transition frequencies raise ValueError.

    A displayed subset retains attribution colors. Repeated labels occupy
    distinct occurrence slots; explicitly added display lines receive new slots.
    """
    freqs, labels = energy2transition(energies, transitions)
    reference_labels = labels
    if reference_transitions is not None:
        _, reference_labels = energy2transition(energies, reference_transitions)
    palette: dict[tuple[str, int], int] = {}
    occurrences: dict[str, int] = {}
    for index, label in enumerate(reference_labels):
        occurrence = occurrences.get(label, 0)
        palette[(label, occurrence)] = index
        occurrences[label] = occurrence + 1
    occurrences.clear()
    for index, label in enumerate(labels):
        occurrence = occurrences.get(label, 0)
        slot = (label, occurrence)
        if slot not in palette:
            palette[slot] = len(palette)
        ax.plot(
            t_fluxs,
            freqs[:, index],
            label=label,
            color=transition_color(palette[slot]),
            linewidth=1.0,
            zorder=1,
        )
        occurrences[label] = occurrence + 1


def _plot_constant_freqs(ax: Axes, r_f: float | None, sample_f: float | None) -> None:
    """Draw the r_f / half·sample_f / mirror-r_f horizontal reference lines."""
    for freq, name in _constant_freqs(r_f, sample_f):
        ax.axhline(freq, linestyle="--", linewidth=1.0, color="gray", zorder=1)
        ax.text(
            ax.get_xlim()[0],
            freq,
            f" {name}",
            va="bottom",
            ha="left",
            fontsize=8,
            color="gray",
        )


def _add_device_axis(ax: Axes, spectrum: SpectrumResult) -> None:
    period = spectrum["period"]
    # Evaluate around half flux, the GUI axis's original calibration anchor.
    half = spectrum_device_value_at_flux(spectrum, flux=0.5)
    secax = ax.secondary_xaxis(
        "top",
        functions=(
            lambda flux: (np.asarray(flux) - 0.5) * period + half,
            lambda value: (np.asarray(value) - half) / period + 0.5,
        ),
    )
    secax.set_xlabel("Device value")
    secax.ticklabel_format(style="sci", scilimits=(-2, 3), useMathText=True)


def _plot_fit_points(
    ax: Axes,
    s_fluxs: NDArray[np.float64],
    s_freqs: NDArray[np.float64],
    attribution: DatabaseSearchResult | None,
) -> None:
    if attribution is None:
        ax.scatter(
            s_fluxs,
            s_freqs,
            color=KEPT_COLOR,
            s=12,
            alpha=0.5,
            zorder=2,
            label="_points",
        )
    else:
        explained = attribution.transition_indices >= 0
        colors = [
            transition_color(int(index))
            for index in attribution.transition_indices[explained]
        ]
        ax.scatter(
            s_fluxs[explained],
            s_freqs[explained],
            c=colors,
            s=16,
            alpha=0.8,
            zorder=2,
            label="_points",
        )
        ax.scatter(
            s_fluxs[~explained],
            s_freqs[~explained],
            facecolors="none",
            edgecolors="gray",
            s=30,
            linewidths=1.2,
            zorder=3,
            label="_unexplained",
        )
