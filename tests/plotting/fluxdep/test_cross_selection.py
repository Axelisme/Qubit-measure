"""Cross-spectrum backgrounds occupy only the bounds of their own scan."""

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from zcu_tools.analysis.fluxdep.cross_selection import (
    CrossSelectionBackground,
    CrossSelectionInputs,
)
from zcu_tools.plotting.fluxdep.cross_selection import CrossSelectionPlot


def test_background_stops_at_scan_edges_even_when_the_view_is_wider():
    # Both descending axes are valid and the right edge has dark cells.
    scan = CrossSelectionBackground(
        "narrow",
        np.array([0.5, 0.4, 0.3]),
        np.array([4.4, 4.2, 4.0]),
        np.ones((3, 3)),
    )
    figure = Figure(figsize=(5, 4))
    canvas = FigureCanvasAgg(figure)
    plot = CrossSelectionPlot(
        figure, CrossSelectionInputs((), (), (0.0, 1.0), (3.0, 6.0))
    )
    plot.show_backgrounds((scan,), {"narrow": (0.0, 1.0)})
    canvas.draw()
    pixels = np.asarray(canvas.buffer_rgba())
    (axes,) = figure.axes

    def gray(x: float, y: float) -> int:
        col, row = axes.transData.transform((x, y))
        return int(pixels[-1 - round(row), round(col), 0])

    assert gray(0.43, 4.23) < 32
    assert gray(0.93, 4.23) > 240
    assert gray(0.43, 5.63) > 240
