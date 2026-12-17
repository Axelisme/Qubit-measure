"""Native builder and shared renderer preserve caller canvas and state."""

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from zcu_tools.analysis.fluxdep.cross_selection import (
    CrossSelectionInputs,
    CrossSelectionSpectrum,
    analyze_cross_selection,
    make_cross_selection_state,
    project_cross_selection,
    stroke_cross_selection_state,
)
from zcu_tools.analysis.fluxdep.stroke import BrushPoint, NormalizedBrushStroke
from zcu_tools.plotting.fluxdep.cross_selection import (
    CrossSelectionPlot,
    make_cross_selection_figure,
)


@pytest.fixture
def inputs() -> CrossSelectionInputs:
    devs = np.array([0.0, 0.5, 1.0])
    freqs = np.array([4.0, 4.5, 5.0])
    spectrum = CrossSelectionSpectrum(
        "a", devs, freqs, 0.0, 1.0, {"dev_values": devs, "freqs": freqs}
    )
    return CrossSelectionInputs((spectrum,), (), (0.0, 1.0), (4.0, 5.0))


@pytest.mark.parametrize(
    ("distance", "percent"), [(0.25, "25"), (0.07, "7"), (0.0412567, "4.12567")]
)
def test_read_only_filter_title_shows_exact_min_distance_percent(
    inputs, distance, percent
):
    state = make_cross_selection_state(inputs, min_distance=distance)
    figure = make_cross_selection_figure(inputs, state)

    (axes,) = figure.axes
    assert f"; Min distance {percent} %;" in axes.get_title()


def test_native_builder_and_renderer_leave_state_and_caller_canvas_untouched(inputs):
    seed = make_cross_selection_state(inputs)
    state = stroke_cross_selection_state(
        inputs, seed, NormalizedBrushStroke((BrushPoint(0.5, 4.5),), 0.02, "erase")
    )
    region = state.regions["a"].copy()
    assert state.last_change is not None
    previous = project_cross_selection(inputs, state).removed_points
    first = make_cross_selection_figure(inputs, state, show_changes=True)
    second = make_cross_selection_figure(
        inputs, seed, previous=state, show_changes=True
    )
    assert first is not second
    assert first.canvas is not second.canvas

    supplied = Figure()
    canvas = FigureCanvasAgg(supplied)
    renderer = CrossSelectionPlot(supplied, inputs)
    renderer.show_state(project_cross_selection(inputs, state), show_changes=True)
    assert supplied.canvas is canvas
    np.testing.assert_array_equal(state.regions["a"], region)
    np.testing.assert_array_equal(
        project_cross_selection(inputs, state).removed_points, previous
    )
    assert analyze_cross_selection(inputs, seed).point_mask.all()
