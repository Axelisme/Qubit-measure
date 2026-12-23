"""Tests for the passive, toolkit-agnostic TwoLinePicker core (headless, no Qt).

The core only needs a matplotlib Figure with a (headless Agg) canvas — it never
imports Qt and only repaints through matplotlib's own backend-agnostic
timer/draw_idle — so it is driven here by feeding x/y coordinates straight to its
mouse handlers and calling its toolbar-action methods, then asserting on the
mutated state (positions, loss-view axes).
"""

from __future__ import annotations

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from zcu_tools.notebook.analysis.fluxdep.interactive.two_line_picker import (
    TwoLinePicker,
    fold_initial_lines,
)


def _spectrum(n_dev: int = 60, n_freq: int = 30):
    devs = np.linspace(-5.0, 5.0, n_dev).astype(np.float64)
    freqs = np.linspace(4.0, 5.0, n_freq).astype(np.float64)
    # a symmetric feature about dev=0 so mirror-loss has a clear minimum there
    sig = np.zeros((n_dev, n_freq), dtype=np.complex128)
    sig += np.exp(-(devs[:, None] ** 2) / (2 * 1.0**2))
    return sig, devs, freqs


def _make_picker(
    *, figure: Figure | None = None, force_magnitude: bool = False
) -> TwoLinePicker:
    sig, devs, freqs = _spectrum()
    fig = Figure() if figure is None else figure
    FigureCanvasAgg(fig)  # headless renderer so tight_layout works
    return TwoLinePicker(fig, sig, devs, freqs, force_magnitude=force_magnitude)


# --- pure helpers (re-exported from the core) ------------------------------


def test_fold_initial_lines_defaults():
    _sig, devs, _freqs = _spectrum()
    half, integer = fold_initial_lines(devs, None, None)
    assert devs[0] <= half <= devs[-1]
    assert devs[0] <= integer <= devs[-1]
    assert isinstance(half, float) and isinstance(integer, float)


# --- core construction + queries -------------------------------------------


def test_construct_reports_positions():
    picker = _make_picker()
    half, integer = picker.positions()
    assert isinstance(half, float) and isinstance(integer, float)
    assert "flux period" in picker.info_text()
    assert picker.period() == 2 * abs(integer - half)


# --- drag interaction ------------------------------------------------------


def test_press_then_move_drags_the_nearest_line():
    picker = _make_picker()
    half0, _int0 = picker.positions()
    picker.on_press(half0)
    target = half0 + 1.0
    picker.on_move(target)
    half1, _int1 = picker.positions()
    assert abs(half1 - target) < 1e-6
    assert half1 != half0


def test_press_far_from_both_picks_nothing():
    picker = _make_picker()
    half0, int0 = picker.positions()
    picker.on_press(1e6)  # nowhere near either line
    picker.on_move(0.0)  # ignored (nothing picked)
    assert picker.positions() == (half0, int0)


def test_conjugate_drag_moves_both_lines_together():
    picker = _make_picker()
    half0, int0 = picker.positions()
    picker.set_conjugate(on=True)
    picker.on_press(half0)
    picker.on_move(half0 + 0.5)
    half1, int1 = picker.positions()
    # both shift by the same delta -> their gap (period) is preserved
    assert abs((half1 - half0) - (int1 - int0)) < 1e-6


def test_min_distance_clamp_keeps_lines_apart():
    picker = _make_picker()
    half0, int0 = picker.positions()
    # Drag the half line to just left of the int line (inside the min gap); the
    # clamp must push it back so the two stay at least min_flux_dist apart.
    picker.on_press(half0)
    picker.on_move(int0 - 0.001)
    half1, int1 = picker.positions()
    # The minimum separation is 1% of this spectrum's 10-unit span.
    assert half1 == pytest.approx(int1 - 0.1)


def test_swap_exchanges_positions():
    picker = _make_picker()
    half0, int0 = picker.positions()
    picker.swap()
    half1, int1 = picker.positions()
    assert (half1, int1) == (int0, half0)


# --- mirror-loss refresh through the public release gesture ----------------


def test_release_refreshes_loss_view_at_latest_picked_position():
    fig = Figure()
    picker = _make_picker(figure=fig)
    half0, _int0 = picker.positions()
    picker.on_press(half0)
    target = half0 + 1.5
    picker.on_move(target)
    picker.on_release(target, 4.5)
    loss_axes = next(ax for ax in fig.axes if not picker.is_main_axes(ax))
    lo, hi = loss_axes.get_xlim()
    assert abs((lo + hi) / 2 - target) < 1e-6


def test_release_preserves_loss_view_without_a_picked_line():
    fig = Figure()
    picker = _make_picker(figure=fig)
    loss_axes = next(ax for ax in fig.axes if not picker.is_main_axes(ax))
    before = (loss_axes.get_xlim(), loss_axes.get_ylim(), loss_axes.get_title())
    picker.on_release(0.0, 4.5)
    assert (loss_axes.get_xlim(), loss_axes.get_ylim(), loss_axes.get_title()) == before


# --- explicit positions ----------------------------------------------------


def test_apply_positions_sets_close_lines_and_rejects_coincidence():
    picker = _make_picker()
    picker.apply_positions(1.25, 1.3125)
    with pytest.raises(ValueError, match="separated"):
        picker.apply_positions(1.25, 1.25)
    assert picker.positions() == (1.25, 1.3125)


# --- magnitude toggle ------------------------------------------------------


def test_magnitude_only_toggle():
    picker = _make_picker()
    assert picker.magnitude_only is False
    picker.set_magnitude_only(on=True)
    assert picker.magnitude_only is True


def test_force_magnitude_starts_on():
    picker = _make_picker(force_magnitude=True)
    assert picker.magnitude_only is True
