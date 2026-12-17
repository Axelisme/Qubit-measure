"""Matplotlib diagnostic view for a fluxonium database search."""

from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from zcu_tools.analysis.fluxdep.search import DatabaseSearchResult


def make_search_diagnostic_figure(result: DatabaseSearchResult) -> Figure:
    """Draw observed and predicted points and coarse scores, without presenting.

    The result supplies unfolded observations, their explained status, and the
    coarse scores; the refined winner is marked on each parameter panel.
    Constrained layout re-fits the labels to the current canvas on each draw.
    """
    fig = Figure(figsize=(10, 7), layout="constrained")
    FigureCanvasAgg(fig)
    gs = fig.add_gridspec(3, 2, width_ratios=[1.5, 1])
    ej, ec, el = result.params
    fig.suptitle(
        f"Score: {result.score:.3g} Φ₀   EJ={ej:.3f}, EC={ec:.3f}, EL={el:.3f} GHz"
    )

    ax_freq = fig.add_subplot(gs[:, 0])
    explained = result.transition_indices >= 0
    ax_freq.scatter(
        result.fluxs[explained],
        result.freqs[explained],
        label="Explained",
        color="tab:blue",
        s=14,
    )
    ax_freq.scatter(
        result.fluxs[~explained],
        result.freqs[~explained],
        label="Unexplained",
        facecolors="none",
        edgecolors="gray",
        s=24,
    )
    ax_freq.scatter(
        result.fluxs[explained],
        result.predicted_freqs[explained],
        label="Nearest prediction",
        color="tab:red",
        marker="x",
        s=13,
    )
    ax_freq.set_ylabel("Frequency (GHz)")
    ax_freq.set_xlabel("Flux")
    ax_freq.legend()
    ax_freq.grid(True)

    # Include the refined winner when it scores above all coarse entries.
    y_top = 1.1 * max(result.score, float(np.nanmax(result.entry_scores)))
    for i, (name, bound) in enumerate(
        [("EJ", result.bounds.EJ), ("EC", result.bounds.EC), ("EL", result.bounds.EL)]
    ):
        ax_param = fig.add_subplot(gs[i, 1])
        if bound[0] != bound[1]:
            ax_param.set_xlim(*bound)
        ax_param.set_xlabel(f"{name} (GHz)")
        ax_param.set_ylabel("Score (Φ₀)")
        ax_param.set_ylim(0.0, y_top)
        ax_param.grid()
        ax_param.scatter(
            result.entry_params[:, i], result.entry_scores, s=5, rasterized=True
        )
        ax_param.scatter(
            [result.params[i]], [result.score], color="tab:red", s=50, marker="*"
        )
    return fig
