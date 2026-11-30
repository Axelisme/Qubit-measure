"""Shared layout of annotations on resonance magnitude panels."""

from typing import TypedDict

import numpy as np
from matplotlib.axes import Axes
from numpy.typing import NDArray


class MagnitudePlotLayout(TypedDict, total=False):
    """Optional controls for model samples and magnitude annotations.

    magnitude_notes_outside moves the model-specific note (hanger parameters
    or transmission legend) to the right of the data axes. Omit it to keep
    the note inside the axes. dense_model draws the frequency-domain models on a
    linear grid with at least 200 points and twice the measured sample count.
    """

    magnitude_notes_outside: bool
    dense_model: bool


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
