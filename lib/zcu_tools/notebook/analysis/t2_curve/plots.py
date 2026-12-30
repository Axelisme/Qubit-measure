"""Echo T2 figures from a samples table, a probe table and model curves.

Every function returns a new (Figure, Axes) and leaves saving to the caller.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from zcu_tools.notebook.analysis.fit_tools import Resonator

from .analysis import Params, t2_rates

FLUX_LABEL = r"Flux $\Phi_\mathrm{ext}/\Phi_0$"
# Column of t2_curves: line style, color, legend.
CURVE_STYLES = {
    "relaxation": ("--", "tab:green", "2*T1 model"),
    "A_phi": (":", "tab:blue", "1/f flux noise"),
    "n_th": ("-.", "tab:red", "photon shot noise"),
    "t2e_us": ("-", "black", "all combined"),
}


def plot_t2(
    samples: pd.DataFrame,
    curves: pd.DataFrame | None = None,
    *,
    text: str | None = None,
) -> tuple[Figure, Axes]:
    """Plot measured echo T2 and 2 T1 in us against flux.

    curves comes from t2_curves and switches to a log axis. text is printed
    beside the axes, for example t1_curve.parameter_text of the fitted values.
    """
    fig, ax = plt.subplots(figsize=(8.8, 4.8), constrained_layout=True)
    doubled = 2 * samples["t1_us"]
    ax.errorbar(
        samples["flux"],
        samples["t2e_us"],
        yerr=samples.get("t2e_err_us"),
        fmt="o",
        color="tab:blue",
        capsize=3,
        label="T2 echo",
    )
    ax.plot(
        samples["flux"],
        doubled,
        "o",
        color="tab:green",
        markersize=5,
        alpha=0.65,
        label="2*T1",
    )
    if curves is not None:
        shown = [name for name in CURVE_STYLES if name in curves]
        for name in shown:
            line, color, label = CURVE_STYLES[name]
            ax.plot(curves["flux"], curves[name], line, color=color, label=label)
        # A limit that diverges at half flux must not squeeze the samples.
        limits = curves.loc[:, shown].to_numpy(np.float64)
        limits = np.where(np.isfinite(limits), limits, np.nan)
        top = np.nanmax(np.nanquantile(limits, 0.99, axis=0))
        ax.set_yscale("log")
        ax.set_ylim(
            max(0.5, 0.8 * samples["t2e_us"].min()),
            1.2 * max(samples["t2e_us"].max(), doubled.max(), top),
        )
    if text:
        ax.text(
            1.02,
            0.98,
            text,
            transform=ax.transAxes,
            va="top",
            bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85},
        )
    ax.set_xlabel(FLUX_LABEL)
    ax.set_ylabel("Time (us)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize="small")
    return fig, ax


def plot_t2_probe(table: pd.DataFrame, noise: str, value: float) -> tuple[Figure, Axes]:
    """Plot the dephasing of a probe_t2 table against what one unit of noise causes.

    Samples that one value explains lie on the drawn line, whose slope is value.
    """
    fig, ax = plt.subplots(figsize=(7.5, 4.8), constrained_layout=True)
    ax.errorbar(
        table["per_unit"],
        table["gamma_phi"],
        yerr=table["gamma_phi_err"],
        fmt="o",
        capsize=3,
        label="samples",
    )
    axis = np.linspace(0, 1.05 * table["per_unit"].max(), 2)
    ax.plot(axis, value * axis, label=f"{noise} = {value:.3g}")
    ax.set_xlabel(f"dephasing rate per unit {noise} (1/us)")
    ax.set_ylabel(r"$\Gamma_\phi$ (1/us)")
    ax.grid(alpha=0.25)
    ax.legend()
    return fig, ax


def plot_t2_probe_flux(
    table: pd.DataFrame, noise: str, value: float
) -> tuple[Figure, Axes]:
    """Plot the noise each sample of a probe_t2 table needs against flux.

    The horizontal line is value.
    """
    fig, ax = plt.subplots(figsize=(7.5, 4.8), constrained_layout=True)
    ax.plot(table["flux"], table[noise], "o", label="each sample alone")
    ax.axhline(value, color="tab:red", label=f"{noise} = {value:.3g}")
    ax.set_xlabel(FLUX_LABEL)
    ax.set_ylabel(noise)
    ax.grid(alpha=0.25)
    ax.legend()
    return fig, ax


def plot_t2_photon_limit(
    sample: pd.Series, params: Params, resonator: Resonator
) -> tuple[Figure, Axes]:
    """Plot the T2 limit of one samples row against residual photon number.

    Use the row at half flux, where flux noise vanishes to first order. The
    vertical line is the n_th that alone explains the measured echo T2.
    """
    flux, t1_us, t2e_us = sample.loc[["flux", "t1_us", "t2e_us"]].to_numpy(np.float64)
    rates = t2_rates(params, np.array([flux]), {"n_th": 1.0}, resonator)
    per_photon = float(rates["n_th"].iloc[0])
    relaxation = 1 / (2 * t1_us)
    needed = (1 / t2e_us - relaxation) / per_photon
    n_th = np.logspace(-5, -1, 400)
    fig, ax = plt.subplots(figsize=(7.5, 4.8), constrained_layout=True)
    ax.semilogx(
        n_th, 1 / (relaxation + n_th * per_photon), label="2*T1 with thermal photons"
    )
    ax.axhline(2 * t1_us, color="tab:green", linestyle="--", label="2*T1")
    ax.axhline(t2e_us, color="tab:orange", linestyle=":", label="measured T2 echo")
    ax.axvline(needed, color="tab:red", linestyle=":", label=f"n_th = {needed:.2e}")
    ax.set_xlabel("residual photon number n_th")
    ax.set_ylabel("T2 limit (us)")
    ax.set_title(f"flux {flux:.4g}")
    ax.grid(which="both", alpha=0.25)
    ax.legend()
    return fig, ax
