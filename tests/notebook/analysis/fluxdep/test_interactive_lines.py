from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from zcu_tools.notebook.analysis.fluxdep.interactive.find_line import InteractiveLines


def _spectrum() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    devs = np.linspace(-5.0, 5.0, 60, dtype=np.float64)
    freqs = np.linspace(4.0, 5.0, 30, dtype=np.float64)
    signals = np.repeat(np.exp(-(devs[:, None] ** 2) / 2), freqs.size, axis=1).astype(
        np.complex128
    )
    return signals, devs, freqs


def test_interactive_lines_accepts_equal_seed_but_only_distinct_result() -> None:
    signals, devs, freqs = _spectrum()
    picker = InteractiveLines(signals, devs, freqs, flux_half=0.0, flux_int=0.0)
    try:
        assert picker.get_positions(finish=False) == (0.0, 0.0)
        with pytest.raises(ValueError, match="separated"):
            picker.get_positions()
        assert not picker.is_finished
        picker.flux_int = 0.0625
        assert picker.get_positions() == (0.0, 0.0625)
        assert picker.is_finished
    finally:
        if not picker.is_finished:
            picker.flux_int = 0.0625
            picker.finish_interactive()


def test_interactive_lines_forwards_selection_and_drag() -> None:
    signals, devs, freqs = _spectrum()
    picker = InteractiveLines(signals, devs, freqs)
    half0, _ = picker.get_positions(finish=False)

    picker.set_picked_half_flux(None)
    picker.onmove(
        SimpleNamespace(
            inaxes=next(
                axes for axes in picker.fig.axes if picker.picker.is_main_axes(axes)
            ),
            xdata=half0 + 0.5,
            ydata=float(freqs[len(freqs) // 2]),
        )
    )

    half1, _ = picker.get_positions(finish=False)
    assert half1 == half0 + 0.5
    picker.finish_interactive()


def test_interactive_lines_ignores_loss_axes_motion() -> None:
    signals, devs, freqs = _spectrum()
    picker = InteractiveLines(signals, devs, freqs)
    before = picker.get_positions(finish=False)

    picker.set_picked_half_flux(None)
    picker.onmove(
        SimpleNamespace(
            inaxes=next(
                axes for axes in picker.fig.axes if not picker.picker.is_main_axes(axes)
            ),
            xdata=before[0] + 1.0,
            ydata=float(freqs[len(freqs) // 2]),
        )
    )

    assert picker.get_positions(finish=False) == before
    picker.finish_interactive()


def test_interactive_lines_align_one_line_and_explain_the_other() -> None:
    signals, devs, freqs = _spectrum()
    picker = InteractiveLines(signals, devs, freqs, flux_half=-0.2, flux_int=2.0)
    try:
        assert picker.align_signal_dropdown.value == "iq"

        picker.auto_align_button.click()

        half, integer = picker.get_positions(finish=False)
        assert half == pytest.approx(0.0, abs=0.1)
        assert integer == 2.0
        assert "no clear mirror symmetry for integer flux" in picker.status_text.value
    finally:
        picker.finish_interactive()


def test_interactive_lines_align_on_magnitude_despite_phase_drift() -> None:
    signals, devs, freqs = _spectrum()
    drifting = (1 - 0.5 * signals) * np.exp(1j * devs[:, None])
    picker = InteractiveLines(
        drifting, devs, freqs, flux_half=-0.2, flux_int=2.0, onetone=True
    )
    try:
        picker.auto_align_button.click()
        assert picker.get_positions(finish=False) == (-0.2, 2.0)

        picker.align_signal_dropdown.value = "magnitude"
        assert not picker.only_use_magnitude
        picker.auto_align_button.click()

        assert picker.get_positions(finish=False)[0] == pytest.approx(0.0, abs=0.1)
    finally:
        picker.finish_interactive()
