"""Cross-spectrum backgrounds and overlays respect each scan's bounds and visibility."""

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from zcu_tools.analysis.fluxdep.cross_selection import (
    CrossSelectionBackground,
    CrossSelectionInputs,
    CrossSelectionResult,
    CrossSelectionSpectrum,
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


def test_hovering_a_hidden_scan_reveals_only_its_points_and_frame():
    flux = np.array([0.1, 0.4])
    freq = np.array([4.0, 5.0])
    scan = CrossSelectionSpectrum(
        "scan", flux, freq, 0.0, 1.0, {"dev_values": flux[:1], "freqs": freq[:1]}
    )
    figure = Figure()
    plot = CrossSelectionPlot(
        figure, CrossSelectionInputs((scan,), (), (0.0, 1.0), (3.0, 6.0))
    )
    (axes,) = figure.axes
    background = CrossSelectionBackground("scan", flux, freq, np.ones((2, 2)))
    plot.show_backgrounds((background,), {"scan": (0.0, 1.0)})
    plot.show_erased_area({"scan": np.zeros((2, 2), dtype=bool)}, visible=True)
    plot.show_points(
        CrossSelectionResult(flux[:1], freq[:1], (np.array([True]),)),
        kept=True,
        erased=False,
    )

    plot.show_spectra(())
    assert not any(artist.get_visible() for artist in (*axes.images, *axes.collections))
    plot.highlight("scan")
    assert not any(image.get_visible() for image in axes.images)
    assert sum(artist.get_visible() for artist in axes.collections) == 1
    (frame,) = [
        artist
        for artist in plot.dynamic_artists
        if isinstance(artist, Rectangle) and artist.get_visible()
    ]
    np.testing.assert_allclose(frame.get_bbox().extents, [0.1, 4.0, 0.4, 5.0])
    plot.highlight(None)
    assert not any(artist.get_visible() for artist in (*axes.collections, frame))
