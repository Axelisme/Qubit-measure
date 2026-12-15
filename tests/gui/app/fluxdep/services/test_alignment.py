"""Tests for AlignmentService + PointsService."""

from __future__ import annotations

import numpy as np
import pytest
from zcu_tools.gui.app.fluxdep.services.alignment import AlignmentService, PointsService
from zcu_tools.gui.app.fluxdep.services.load import LoadService
from zcu_tools.gui.app.fluxdep.state import FluxDepState
from zcu_tools.simulate import value2flux

from tests.gui.app.fluxdep._points import synthetic_pick_state


def _loaded(spectrum_hdf5) -> tuple[FluxDepState, str]:
    filepath, *_ = spectrum_hdf5
    st = FluxDepState()
    name = LoadService(st).load_spectrum(filepath, "OneTone", "bias")
    return st, name


def test_set_alignment_derives_period_and_remaps_fluxs(spectrum_hdf5):
    st, name = _loaded(spectrum_hdf5)
    AlignmentService(st).set_alignment(name, flux_half=1.0, flux_int=1.0625)
    entry = st.spectrums[name]
    assert entry.aligned is True
    assert entry.flux_period == 0.125
    expected = value2flux(entry.raw["dev_values"], 1.0, 0.125)
    np.testing.assert_allclose(entry.raw["fluxs"], expected)


@pytest.mark.parametrize(
    ("integer", "message"), [(1.0, "separated"), (float("inf"), "finite")]
)
def test_set_alignment_rejects_invalid_lines_without_publication(
    spectrum_hdf5, integer, message
):
    st, name = _loaded(spectrum_hdf5)
    original = st.spectrums[name]
    versions = st.version.snapshot()
    with pytest.raises(ValueError, match=message):
        AlignmentService(st).set_alignment(name, flux_half=1.0, flux_int=integer)
    assert st.spectrums[name] is original
    assert st.version.snapshot() == versions


def test_set_points_sorts_native_points(spectrum_hdf5):
    st, name = _loaded(spectrum_hdf5)
    # unsorted device values
    devs = np.array([3.0, -1.0, 2.0])
    freqs = np.array([5.3, 5.1, 5.2])
    PointsService(st).set_points(name, devs, freqs, synthetic_pick_state(st, name))
    pts = st.spectrums[name].points
    # sorted by device value
    np.testing.assert_allclose(pts["dev_values"], [-1.0, 2.0, 3.0])
    np.testing.assert_allclose(pts["freqs"], [5.1, 5.2, 5.3])
    assert st.spectrums[name].points_completed is True
