"""T1 figures from a samples table, a probe table and model curves.

Every function returns a new (Figure, Axes) and leaves saving to the caller.
"""

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from .analysis import CHANNELS, t1_arrays
from .utils import format_exponent


def plot_t1(
    samples: pd.DataFrame,
    curves: pd.DataFrame | None = None,
    *,
    band: Sequence[pd.DataFrame] = (),
    text: str | None = None,
) -> tuple[Figure, Axes]:
    """Plot measured T1 in ns against flux, with optional model curves.

    curves comes from t1_curves; circles mark where its secondary_fraction is
    above 0.1, so a single measured T1 is ambiguous. band is a lower and an
    upper t1_curves result on the same fluxes, drawn as a shaded area. text is
    printed beside the axes, see parameter_text.
    """
    fluxs, T1s, errors = t1_arrays(samples)
    fig, ax = plt.subplots(constrained_layout=True, figsize=(8, 4))
    ax.errorbar(fluxs, T1s, yerr=errors, fmt=".", label="T1", zorder=5)
    if band:
        low, high = (1e3 * edge["t1_us"].to_numpy(np.float64) for edge in band)
        ax.fill_between(
            band[0]["flux"].to_numpy(np.float64),
            np.minimum(low, high),
            np.maximum(low, high),
            color="0.25",
            alpha=0.10,
            linewidth=0.0,
            zorder=1,
        )
    if curves is not None:
        _draw_curves(ax, curves)
        margin = 0.01 * np.ptp(fluxs)
        ax.set_xlim(fluxs.min() - margin, fluxs.max() + margin)
        # A mechanism far above the samples must not squeeze them.
        ax.set_ylim(0.5 * T1s.min(), 3.0 * T1s.max())
        ax.legend(fontsize="small")
    ax.set_xlabel(r"$\phi_{ext}/\phi_0$")
    ax.set_ylabel(r"$T_1$ (ns)", fontsize=14)
    ax.set_yscale("log")
    ax.grid()
    if text:
        ax.text(
            1.02,
            0.98,
            text,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=10,
            bbox={
                "boxstyle": "round,pad=0.35",
                "facecolor": "white",
                "edgecolor": "0.5",
                "alpha": 0.85,
            },
            clip_on=False,
        )
    return fig, ax


def _draw_curves(ax: Axes, curves: pd.DataFrame) -> None:
    flux, total = curves["flux"], 1e3 * curves["t1_us"]
    ax.plot(flux, total, color="black", linewidth=2.3, zorder=4, label="effective T1")
    for name in CHANNELS:
        if name in curves:
            ax.plot(flux, 1e3 * curves[name], ":", alpha=0.85, label=name)
    if "Purcell" in curves:
        limit = 1e3 * curves["Purcell"]
        ax.plot(flux, limit, "-.", color="tab:red", linewidth=2.0, label="Purcell")
    mixed = curves["secondary_fraction"] > 0.1
    if mixed.any():
        ax.plot(
            flux[mixed],
            total[mixed],
            "o",
            markersize=5,
            markerfacecolor="none",
            markeredgecolor="darkorange",
            label="non-single-exponential model",
        )


def plot_probe(table: pd.DataFrame, noise: str) -> tuple[Figure, Axes]:
    """Plot the pointwise Q of a probe_t1 table against omega, with its center.

    noise is the mechanism the table was made for; x_qp is labelled 1/x_qp.
    """
    fig, ax = plt.subplots(constrained_layout=True)
    center = float(np.exp(np.log(table["Q"]).mean()))
    ax.errorbar(table["omega"], table["Q"], yerr=table["Q_err"], fmt=".", label="data")
    ax.axhline(center, label=f"Q = {format_exponent(center)}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\omega$ (rad/ns)")
    ax.set_ylabel("1/x_qp" if noise == "x_qp" else noise)
    ax.legend(fontsize="small")
    ax.grid()
    return fig, ax


def plot_probe_dipole(table: pd.DataFrame, noise: str) -> tuple[Figure, Axes]:
    """Plot T1 in ns of a probe_t1 table against its matrix-element rate.

    Points of one loss value lie on a straight line; the dashed lines are the
    -2 sigma and +2 sigma values, labelled in units of noise.
    """
    table = table.sort_values("dipole")
    dipoles = table["dipole"].to_numpy(np.float64)
    T1s = 1e3 * table["t1_us"].to_numpy(np.float64)
    fig, ax = plt.subplots(constrained_layout=True)
    ax.errorbar(dipoles, T1s, yerr=1e3 * table["t1_err_us"], fmt=".")
    ax.set_xscale("log")
    ax.set_yscale("log")
    logs = np.log(T1s * dipoles)
    edges = np.exp(logs.mean() + 2 * logs.std() * np.array([1, -1]))
    ax.fill_between(
        dipoles, edges[0] / dipoles, edges[1] / dipoles, alpha=0.05, color="k"
    )
    middle = dipoles[np.argmin(np.abs(np.log(dipoles) - np.log(dipoles).mean()))]
    for Q, offset in zip(edges, (1.01, 0.90), strict=True):
        ax.plot(dipoles, Q / dipoles, "k--", alpha=0.5)
        value = format_exponent(1 / Q if noise == "x_qp" else Q)
        ax.text(
            middle, offset * Q / middle, f"{noise} = {value}", ha="right", va="bottom"
        )
    ax.set_xlabel(r"$|d_{01}|^2$")
    ax.set_ylabel(r"$T_1$ (ns)")
    ax.grid()
    return fig, ax


def parameter_text(values: Mapping[str, float]) -> str:
    """Render fitted values one per line, Temp in mK; for the text of a figure."""
    return "\n".join(
        f"{name} = {value * 1e3:.2f} mK" if name == "Temp" else f"{name} = {value:.3e}"
        for name, value in values.items()
    )
