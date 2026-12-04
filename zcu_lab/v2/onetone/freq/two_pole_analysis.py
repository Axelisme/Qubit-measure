"""One-tone figure and summary for a two-pole mixture."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from matplotlib.axes import Axes
from numpy.typing import NDArray
from zcu_tools.analysis.fitting.resonance.two_pole import TwoPoleFit
from zcu_tools.plotting.plots import Plots


@dataclass(frozen=True)
class TwoPoleAnalysis:
    """Two poles summary with the selected response name and width estimate in MHz.

    `fit_mode` and `pole_decomposition` show that the total fit ran but
    identifiability was not evaluated. The width is a point estimate, not a
    verified linewidth. This summary contains no individual pole results.
    """

    model: Literal["Hanger", "Transmission"]
    fwhm_fit_estimate_mhz: float
    fit_mode: Literal["Two poles"] = "Two poles"
    pole_decomposition: Literal["not evaluated"] = "not evaluated"


def show_mixture_fit(
    freqs: NDArray[np.float64],
    signals: NDArray[np.complex128],
    fit: TwoPoleFit,
    *,
    plots: Plots,
) -> TwoPoleAnalysis:
    """Draw the fitted window and complex mixture without publishing individual poles."""
    summary = TwoPoleAnalysis(
        "Hanger" if fit.model == "hm" else "Transmission", fit.fwhm_mhz
    )
    fig, _ = plots.subplots(num="fit", figsize=(12, 9), layout="constrained")
    fig.clear()
    grid = fig.add_gridspec(2, 2)
    iq_ax = fig.add_subplot(grid[0, 0])
    phase_ax = fig.add_subplot(grid[0, 1])
    mag_ax = fig.add_subplot(grid[1, :])
    fig.suptitle(
        f"One-tone spectrum · {summary.fit_mode} · {summary.model}\n"
        f"Pole decomposition {summary.pole_decomposition} · "
        f"FWHM fit estimate: {summary.fwhm_fit_estimate_mhz:.4f} MHz"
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
    iq_ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncols=2)

    data_phase = np.unwrap(np.angle(data - fit.phase_reference))
    fit_phase = np.unwrap(np.angle(mixture - fit.phase_reference))
    # Match the same 2π branch using the median offset over the fitted samples.
    offset = np.median(data_phase - np.interp(freqs, dense_freqs, fit_phase))
    fit_phase += 2 * np.pi * round(float(offset / (2 * np.pi)))
    phase_ax.set(
        title="Corrected phase", xlabel="Frequency (MHz)", ylabel="Phase (rad)"
    )
    _draw_comparison(phase_ax, freqs, data_phase, dense_freqs, fit_phase)
    phase_ax.legend(loc="upper right")

    mag_ax.set(
        title="Raw IQ magnitude", xlabel="Frequency (MHz)", ylabel="Magnitude (a.u.)"
    )
    _draw_comparison(mag_ax, freqs, np.abs(signals), dense_freqs, np.abs(model_iq))
    mag_ax.legend(loc="best")
    for axis in (phase_ax, mag_ax):
        axis.ticklabel_format(axis="x", style="plain", useOffset=False)
    return summary


def _draw_comparison(
    axis: Axes,
    data_x: NDArray[np.float64],
    data_y: NDArray[np.float64],
    fit_x: NDArray[np.float64],
    fit_y: NDArray[np.float64],
) -> None:
    axis.plot(data_x, data_y, ".", color="0.55", alpha=0.65, label="Measured IQ")
    axis.plot(fit_x, fit_y, color="black", label="Mixture fit")
