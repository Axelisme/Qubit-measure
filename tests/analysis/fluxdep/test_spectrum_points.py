import numpy as np
import pytest
from numpy.typing import NDArray
from zcu_tools.analysis.fluxdep import search
from zcu_tools.analysis.fluxdep.models import SpectrumResult


def _spectrum(fluxs: NDArray[np.float64], freqs: NDArray[np.float64]) -> SpectrumResult:
    return {
        "offset": 0.0,
        "period": 1.0,
        "device": "coil",
        "unit": "A",
        "spectrum": {
            "fluxs": fluxs,
            "freqs": freqs,
            "dev_values": fluxs,
            "signals": np.zeros((fluxs.size, freqs.size), dtype=np.complex128),
        },
        "points": {
            "fluxs": fluxs[::2],
            "freqs": freqs[:2],
            "dev_values": fluxs[::2],
        },
    }


def test_selected_groups_keep_scan_spacing_and_window_in_mapping_order():
    spectrums = {
        "wide": _spectrum(np.array([1.5, 1.25, 1.0, 0.5]), np.array([7.0, 5.0, 3.0])),
        "empty": _spectrum(np.array([0.0, 0.1, 0.2, 0.3]), np.array([1.0, 2.0])),
        "narrow": _spectrum(
            np.array([-0.5, -0.375, -0.25, -0.125]), np.array([2.0, 3.0])
        ),
    }
    selected = np.array([False, True, False, False, True, True])
    wide, narrow = search.spectrum_points(spectrums, selected)

    np.testing.assert_array_equal(wide.fluxs, [1.0])
    np.testing.assert_array_equal(wide.freqs, [5.0])
    assert wide.trace_spacing == 0.25
    assert wide.freq_range == (3.0, 7.0)
    np.testing.assert_array_equal(narrow.fluxs, [-0.5, -0.25])
    np.testing.assert_array_equal(narrow.freqs, [2.0, 3.0])
    assert narrow.trace_spacing == 0.125
    assert narrow.freq_range == (2.0, 3.0)
    assert len(search.spectrum_points(spectrums)) == 3
    with pytest.raises(ValueError, match="selected"):
        search.spectrum_points(spectrums, selected[:-1])
