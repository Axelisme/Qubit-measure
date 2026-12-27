"""Shared layout of annotations on resonance magnitude panels."""

from typing import TypedDict

import numpy as np
from matplotlib.axes import Axes
from numpy.typing import NDArray

from zcu_tools.analysis.shot_uncertainty import iq_magnitude_sem, iq_phase_sem


class MagnitudePlotLayout(TypedDict, total=False):
    """Optional controls for model samples and magnitude annotations.

    magnitude_notes_outside moves the model-specific note (hanger parameters
    or transmission legend) to the right of the data axes. Omit it to keep
    the note inside the axes. dense_model draws the frequency-domain models on a
    linear grid with at least 200 points and twice the measured sample count.
    mean_covariance enables shot SEM from raw IQ mean covariance (N, 2, 2).
    """

    magnitude_notes_outside: bool
    dense_model: bool
    mean_covariance: NDArray[np.float64] | None


def draw_trace_data(
    axes: tuple[Axes, Axes],
    freqs: NDArray[np.float64],
    signals: NDArray[np.complex128],
    centered: NDArray[np.complex128],
    gain: NDArray[np.complex128],
    mean_covariance: NDArray[np.float64] | None,
) -> None:
    """Draw measured phase and magnitude, optionally with fixed-fit error bars.

    Pass paired MHz, raw IQ, circle-centered corrected IQ, the correction
    multiplier and optional raw I,Q mean covariance. Shape errors propagate.
    """
    phase_ax, magnitude_ax = axes
    phase = np.unwrap(np.angle(centered))
    magnitude = np.abs(signals)
    phase_ax.plot(freqs, phase, ".", label="corrected data")
    magnitude_ax.plot(freqs, magnitude, ".", label="raw data")
    if mean_covariance is not None:
        phase_sem = iq_phase_sem(centered, gain, mean_covariance)
        magnitude_sem = iq_magnitude_sem(signals, mean_covariance)
        for ax, values, sem in (
            (phase_ax, phase, phase_sem),
            (magnitude_ax, magnitude, magnitude_sem),
        ):
            ax.errorbar(
                freqs,
                values,
                yerr=sem,
                fmt="none",
                ecolor="C0",
                alpha=0.6,
                elinewidth=1,
            )


def model_plot_grid(
    freqs: NDArray[np.float64], layout: MagnitudePlotLayout
) -> NDArray[np.float64]:
    """Return the model frequency axis; reject unrecognized layout keywords."""
    unknown = layout.keys() - MagnitudePlotLayout.__annotations__.keys()
    if unknown:
        raise TypeError(f"unexpected fit plot keyword(s): {', '.join(sorted(unknown))}")
    if layout.get("dense_model", False):
        return np.linspace(freqs[0], freqs[-1], max(200, 2 * len(freqs)))
    return freqs


def draw_magnitude_parameters(
    axes: Axes, parameters: str, *, outside: bool = False
) -> None:
    """Draw the parameter box at the upper right, inside or just outside axes."""
    axes.text(
        1.01 if outside else 0.98,
        0.98,
        parameters,
        transform=axes.transAxes,
        verticalalignment="top",
        horizontalalignment="left" if outside else "right",
        fontsize=10,
        bbox=dict(facecolor="white", edgecolor="lightgray", alpha=0.5),
    )
