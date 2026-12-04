"""One-tone figure and summary for a two-pole mixture."""

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from matplotlib.axes import Axes
from matplotlib.patches import Circle
from numpy.typing import NDArray
from zcu_tools.analysis.fitting.resonance.two_pole import TwoPoleFit
from zcu_tools.plotting.plots import Plots


@dataclass(frozen=True)
class TwoPoleAnalysis:
    """Summary of a usable Two poles fit; neither outcome proposes writeback."""

    model: Literal["Hanger", "Transmission"]
    fit_mode: Literal["Two poles"] = field(default="Two poles", init=False)


@dataclass(frozen=True)
class ResolvedTwoPoleAnalysis(TwoPoleAnalysis):
    centers_mhz: tuple[float, float]
    weights: tuple[float, float]
    common_fwhm_mhz: float
    pole_decomposition: Literal["resolved"] = field(default="resolved", init=False)


@dataclass(frozen=True)
class UnresolvedTwoPoleAnalysis(TwoPoleAnalysis):
    fwhm_fit_estimate_mhz: float
    pole_decomposition: Literal["unresolved"] = field(default="unresolved", init=False)


def show_mixture_fit(
    freqs: NDArray[np.float64],
    signals: NDArray[np.complex128],
    fit: TwoPoleFit,
    *,
    plots: Plots,
) -> TwoPoleAnalysis:
    """Draw the total fit and publish only the poles supported by the same fit."""
    model = "Hanger" if fit.model == "hm" else "Transmission"
    centers, weights = fit.centers_mhz, fit.weights
    if centers is not None and weights is not None:
        summary = ResolvedTwoPoleAnalysis(model, centers, weights, fit.fwhm_mhz)
        subtitle = (
            f"Lower pole weight: {weights[0]:.1%} · Higher pole weight: {weights[1]:.1%}"
            f" · Common FWHM: {fit.fwhm_mhz:.4f} MHz"
        )
    else:
        summary = UnresolvedTwoPoleAnalysis(model, fit.fwhm_mhz)
        subtitle = (
            f"Pole decomposition unresolved · FWHM fit estimate: {fit.fwhm_mhz:.4f} MHz"
        )
    fig, _ = plots.subplots(num="fit", figsize=(12, 9), layout="constrained")
    fig.clear()
    grid = fig.add_gridspec(2, 2)
    iq_ax = fig.add_subplot(grid[0, 0])
    phase_ax = fig.add_subplot(grid[0, 1])
    mag_ax = fig.add_subplot(grid[1, :])
    fig.suptitle(
        f"One-tone spectrum · {summary.fit_mode} · {summary.model}\n{subtitle}"
    )

    order = np.argsort(freqs)
    freqs, signals = freqs[order], signals[order]
    dense_freqs = np.linspace(freqs[0], freqs[-1], 600)
    model_iq = fit.predict(dense_freqs)
    data = fit.correct_iq(freqs, signals)
    mixture = fit.correct_iq(dense_freqs, model_iq)

    title = "Corrected IQ"
    if (mismatch := fit.mismatch_rad) is not None:
        title += f" · mismatch fit {np.rad2deg(mismatch):+.1f}°"
    iq_ax.set(
        title=title, xlabel="Normalized resonant I", ylabel="Normalized resonant Q"
    )
    iq_ax.set_aspect("equal")
    iq_ax.axhline(0, color="black", linestyle="--", linewidth=1)
    _draw_comparison(iq_ax, data.real, data.imag, mixture.real, mixture.imag)

    data_phase = np.unwrap(np.angle(data - fit.phase_reference))
    fit_phase = _align_phase(
        np.unwrap(np.angle(mixture - fit.phase_reference)),
        dense_freqs,
        data_phase,
        freqs,
    )
    phase_ax.set(
        title="Corrected phase", xlabel="Frequency (MHz)", ylabel="Phase (rad)"
    )
    _draw_comparison(phase_ax, freqs, data_phase, dense_freqs, fit_phase)

    mag_ax.set(
        title="Raw IQ magnitude", xlabel="Frequency (MHz)", ylabel="Magnitude (a.u.)"
    )
    _draw_comparison(mag_ax, freqs, np.abs(signals), dense_freqs, np.abs(model_iq))
    if isinstance(summary, ResolvedTwoPoleAnalysis):
        _draw_poles((iq_ax, phase_ax, mag_ax), fit, summary, dense_freqs, fit_phase)
    else:
        iq_ax.text(
            0.5,
            0.34,
            "Separate pole circles\nnot supported by this scan",
            color="0.4",
            ha="center",
            va="center",
            transform=iq_ax.transAxes,
        )
    iq_ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncols=3)
    phase_ax.legend(loc="best")
    mag_ax.legend(loc="best", ncols=2)
    for axis in (phase_ax, mag_ax):
        axis.ticklabel_format(axis="x", style="plain", useOffset=False)
    return summary


def _align_phase(
    phase: NDArray[np.float64],
    freqs: NDArray[np.float64],
    reference_phase: NDArray[np.float64],
    reference_freqs: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Use the same 2π branch as the reference over the fitted samples."""
    offset = np.median(reference_phase - np.interp(reference_freqs, freqs, phase))
    return phase + 2 * np.pi * round(float(offset / (2 * np.pi)))


def _draw_poles(
    axes: tuple[Axes, Axes, Axes],
    fit: TwoPoleFit,
    summary: ResolvedTwoPoleAnalysis,
    freqs: NDArray[np.float64],
    fit_phase: NDArray[np.float64],
) -> None:
    iq_ax, phase_ax, mag_ax = axes
    reference = fit.phase_reference
    iq_ax.add_patch(
        Circle(
            (reference.real, reference.imag),
            0.5,
            fill=False,
            edgecolor="0.55",
            linestyle="--",
            label="Shared unweighted circle",
        )
    )
    if fit.mismatch_rad is not None:
        iq_ax.plot([0, reference.real], [0, reference.imag], ":", color="0.55")
    centers = np.asarray(summary.centers_mhz)
    markers = fit.correct_iq(centers, fit.predict(centers))
    styles: tuple[tuple[Literal[0, 1], str, str], ...] = (
        (0, "tab:blue", "Lower"),
        (1, "tab:red", "Higher"),
    )
    for pole, color, name in styles:
        weight = summary.weights[pole]
        center = summary.centers_mhz[pole]
        circle_center = weight * reference
        iq_ax.add_patch(
            Circle(
                (circle_center.real, circle_center.imag),
                0.5 * weight,
                fill=False,
                edgecolor=color,
                label=f"{name} × {weight:.0%}",
            )
        )
        iq_ax.plot(markers[pole].real, markers[pole].imag, "o", color=color, zorder=4)
        raw = fit.predict_pole(freqs, pole)
        corrected = fit.correct_iq(freqs, raw)
        phase = _align_phase(
            np.unwrap(np.angle(corrected - reference)), freqs, fit_phase, freqs
        )
        for axis, values in ((phase_ax, phase), (mag_ax, np.abs(raw))):
            axis.plot(freqs, values, "--", color=color, label=f"{name} pole only")
            axis.axvline(center, color=color, linewidth=1, alpha=0.85)
        mag_ax.annotate(
            f"{center:.4f}",
            xy=(center, 0.965),
            xycoords=mag_ax.get_xaxis_transform(),
            ha="center",
            va="center",
            color=color,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
        )
    mag_ax.margins(y=0.12)


def _draw_comparison(
    axis: Axes,
    data_x: NDArray[np.float64],
    data_y: NDArray[np.float64],
    fit_x: NDArray[np.float64],
    fit_y: NDArray[np.float64],
) -> None:
    axis.plot(data_x, data_y, ".", color="0.55", alpha=0.65, label="Measured IQ")
    axis.plot(fit_x, fit_y, color="black", label="Mixture fit")
