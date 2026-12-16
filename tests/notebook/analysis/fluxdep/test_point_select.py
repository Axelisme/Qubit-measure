from __future__ import annotations

import numpy as np
import pytest
from zcu_tools.analysis.fluxdep.models import SpectrumResult
from zcu_tools.notebook.analysis.fluxdep.interactive.point_select import (
    InteractiveSelector,
)


def _spectrum_result() -> SpectrumResult:
    fluxs = np.array([0.0, 0.5, 1.0], dtype=np.float64)
    freqs = np.array([4.0, 4.5, 5.0], dtype=np.float64)
    return {
        "offset": 0.5,
        "period": 2.0,
        "device": "unnamed_device",
        "unit": "native",
        "spectrum": {
            "dev_values": fluxs,
            "fluxs": fluxs,
            "freqs": freqs,
            "signals": np.ones((3, 3), dtype=np.complex128),
        },
        "points": {
            "dev_values": fluxs,
            "fluxs": fluxs,
            "freqs": freqs,
        },
    }


def test_selector_initial_filter_mask_matches_selected_points() -> None:
    selected = np.array([True, False, True], dtype=bool)

    selector = InteractiveSelector({"sample": _spectrum_result()}, selected=selected)

    assert selector.filter_mask.shape == (2,)
    np.testing.assert_array_equal(selector.get_cur_selected(), selected)
    selector.finish_interactive()


def test_selector_opens_a_spectrum_without_points() -> None:
    spectrum = _spectrum_result()
    empty = np.empty(0, dtype=np.float64)
    spectrum["points"] = {"fluxs": empty, "dev_values": empty, "freqs": empty}

    selector = InteractiveSelector({"sample": spectrum})
    try:
        assert selector.ax.get_xlim() == (0.0, 1.0)
        assert selector.ax.get_ylim() == (4.0, 5.0)
        assert selector.ax.get_title() == "Selected 0/0 points"
        assert all(values.size == 0 for values in selector.get_positions(finish=False))
    finally:
        selector.finish_interactive()


def test_selector_rejects_misaligned_selected_mask() -> None:

    with pytest.raises(ValueError, match="selected"):
        InteractiveSelector(
            {"sample": _spectrum_result()},
            selected=np.array([True, False], dtype=bool),
        )
