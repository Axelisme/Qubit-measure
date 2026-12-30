"""Sample points and the device axis of the flux-dependent spectrum figure."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray
from plotly.graph_objects import Figure, Scatter
from zcu_tools.analysis.fluxdep.models import TransitionDict
from zcu_tools.notebook.analysis.fluxdep.utils import FreqFluxDependVisualizer


def _sample_points_trace(fig: Figure) -> Scatter:
    # plot_sample_points adds exactly one marker scatter.
    traces = []
    for trace in fig.data:
        assert isinstance(trace, Scatter)
        if trace.mode == "markers":
            traces.append(trace)
    assert len(traces) == 1
    trace = traces[0]
    assert isinstance(trace, Scatter)
    return trace


def _coordinates(values: object) -> NDArray[np.float64]:
    assert isinstance(values, (list, tuple, np.ndarray))
    assert not np.iscomplexobj(values)
    return np.asarray(values, dtype=np.float64)


def test_sample_points_use_flux_and_ghz_and_leave_out_incomplete_rows() -> None:
    samples = pd.DataFrame(
        {
            "flux": [0.3, 0.7, np.nan, 0.9],
            "freq_mhz": [4000.0, 4100.0, 4200.0, np.nan],
            "t1_us": [11.0, 12.0, 13.0, 14.0],
            "comment": ["a", "b", "c", "d"],
        }
    )
    vis = FreqFluxDependVisualizer()
    vis.plot_sample_points(samples)

    trace = _sample_points_trace(vis.fig)
    np.testing.assert_allclose(_coordinates(trace.x), [0.3, 0.7])
    np.testing.assert_allclose(_coordinates(trace.y), [4.0, 4.1])
    assert vis.xlimits == [0.3, 0.7]
    hovertext = trace.hovertext
    assert isinstance(hovertext, (list, tuple, np.ndarray))
    assert list(hovertext) == ["t1_us=11.0, comment=a", "t1_us=12.0, comment=b"]


def test_sample_points_without_a_usable_row_draw_nothing() -> None:
    samples = pd.DataFrame({"flux": [np.nan], "freq_mhz": [4000.0]})
    vis = FreqFluxDependVisualizer()
    with pytest.raises(ValueError, match="flux and freq_mhz"):
        vis.plot_sample_points(samples)
    assert vis.fig.data == ()


def test_spectrum_overlay_combines_lines_samples_and_device_ticks() -> None:
    """Simulated lines, samples, reference lines and the upper axis share one figure."""
    flxs = np.linspace(0.5, 1.0, 100)
    energies = np.zeros((len(flxs), 10))
    dev_values = (flxs - 0.1) * 2e-3
    transitions: TransitionDict = {
        "transitions": [(0, 1), (1, 4), (4, 7), (7, 9), (1, 9)],
        "sample_f": 9.58464 / 2,
        "r_f": 7.0,
    }
    samples = pd.DataFrame({"flux": [0.5, 0.8], "freq_mhz": [4000.0, 4100.0]})

    fig = (
        FreqFluxDependVisualizer()
        .plot_simulation_lines(flxs, energies, transitions)
        .plot_sample_points(samples)
        .plot_constant_freq(transitions["r_f"], "r_f")
        .plot_constant_freq(transitions["sample_f"], "sample_f")
        .add_dev_values_ticks(flxs, dev_values)
        .get_figure()
    )

    markers = _sample_points_trace(fig)
    np.testing.assert_allclose(_coordinates(markers.x), [0.5, 0.8])

    # dev-value secondary x axis ticks overlaid on the flux axis
    xaxis2 = fig.layout.xaxis2
    assert xaxis2 is not None
    assert xaxis2.side == "top"
    assert xaxis2.overlaying == "x"
    assert isinstance(xaxis2.ticktext, (list, tuple))
    tickvals = _coordinates(xaxis2.tickvals)
    assert len(tickvals) == len(xaxis2.ticktext)
    n = flxs.shape[0]
    tick_indices = np.unique(np.round(np.linspace(0, n - 1, 12)).astype(int))
    np.testing.assert_allclose(tickvals, flxs[tick_indices])
    assert list(xaxis2.ticktext) == [f"{v:.1e}" for v in dev_values[tick_indices]]

    # one layout shape per constant-frequency reference line
    assert len(fig.layout.shapes) == 2
