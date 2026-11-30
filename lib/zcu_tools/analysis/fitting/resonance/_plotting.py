"""Shared layout of annotations on resonance magnitude panels."""

from typing import TypedDict

from matplotlib.axes import Axes


class MagnitudePlotLayout(TypedDict, total=False):
    """Optional controls for laying out magnitude annotations.

    magnitude_notes_outside moves the model-specific note (hanger parameters
    or transmission legend) to the right of the data axes. Omit it to keep
    the note inside the axes.
    """

    magnitude_notes_outside: bool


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
