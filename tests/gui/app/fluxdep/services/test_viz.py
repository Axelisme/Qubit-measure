"""Tests for the GUI's published selection result."""

from __future__ import annotations

import numpy as np
from matplotlib.figure import Figure
from zcu_tools.analysis.fluxdep.models import PointsData
from zcu_tools.analysis.fluxdep.search import ParamBounds
from zcu_tools.analysis.spectrum import SpectrumData
from zcu_tools.gui.app.fluxdep.state import SpectrumEntry


def _entry() -> SpectrumEntry:
    fluxs = np.linspace(0.0, 0.5, 6).astype(np.float64)
    freqs = np.linspace(4.0, 6.0, 5).astype(np.float64)
    rng = np.random.RandomState(0)
    signals = (
        rng.randn(len(fluxs), len(freqs)) + 1j * rng.randn(len(fluxs), len(freqs))
    ).astype(np.complex128)
    raw = SpectrumData(
        dev_values=fluxs.copy(), fluxs=fluxs.copy(), freqs=freqs.copy(), signals=signals
    )
    empty = np.empty(0, dtype=np.float64)
    points = PointsData(dev_values=empty.copy(), fluxs=empty.copy(), freqs=empty.copy())
    return SpectrumEntry(
        name="s1",
        spec_type="TwoTone",
        raw=raw,
        points=points,
        flux_half=0.0,
        flux_int=0.5,
        flux_period=1.0,
        aligned=True,
    )


def test_published_filter_overlays_complete_high_order_kernel_frequencies():
    from zcu_tools.gui.app.fluxdep.controller import Controller
    from zcu_tools.gui.app.fluxdep.state import FluxDepState

    state = FluxDepState()
    state.put_spectrum(_entry())
    state.set_fit_params(
        "",
        ParamBounds(EJ=(2, 15), EC=(0.2, 2), EL=(0.1, 2)),
        {"transitions": [(0, 16)], "mirror20": [(0, 1)]},
        None,
        20.0,
    )
    state.set_fit_result((3.0, 0.8, 0.5))
    ctrl = Controller(state)
    try:
        figure = Figure()
        ctrl.render_selection(figure)
        lines = figure.axes[0].lines
        assert [line.get_label() for line in lines] == ["0 -> 16", "20 0 -> 1 mirror"]
        assert all(np.isfinite(line.get_ydata()).all() for line in lines)
    finally:
        ctrl.interactive.dispose()
