"""Tests for AlignmentService + PointsService."""

from __future__ import annotations

import numpy as np
import pytest
from zcu_tools.gui.app.analysis_project.native import NativeSpectrumSelection
from zcu_tools.gui.app.fluxdep.services.alignment import AlignmentService, PointsService
from zcu_tools.gui.app.fluxdep.services.load import LoadService
from zcu_tools.gui.app.fluxdep.state import AlignmentPublication, FluxDepState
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


def test_link_copies_signed_alignment_across_units_and_close_lines(
    spectrum_hdf5, write_spectrum
):
    state, source = _loaded(spectrum_hdf5)
    target = LoadService(state).load_spectrum(
        str(write_spectrum("native", np.ones((3, 2), dtype=complex), "native")),
        "TwoTone",
        "different_device",
        selection=NativeSpectrumSelection("signal", "bias"),
    )
    dev_values = state.get_spectrum(source).raw["dev_values"]
    state.set_alignment(
        source, AlignmentPublication(1.0, 0.9375, -0.125), 0.5 - (dev_values - 1.0) * 8
    )

    assert state.alignment_source_candidates(target) == [source]
    service = AlignmentService(state)
    service.link_alignment(target, source)

    entry = state.get_spectrum(target)
    assert entry.aligned
    assert (entry.flux_half, entry.flux_int, entry.flux_period) == (1.0, 0.9375, -0.125)
    assert entry.alignment_source == source
    np.testing.assert_allclose(entry.raw["fluxs"], [8.5, 0.5, -7.5])
    service.set_alignment(target, 1.0, 0.9375)
    detached = state.get_spectrum(target)
    assert detached.alignment_source is None
    assert detached.flux_period == -0.125
    np.testing.assert_array_equal(detached.raw["fluxs"], entry.raw["fluxs"])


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


@pytest.mark.parametrize(("devs", "freqs"), [([1.0], [4.0, 5.0]), ([1.0, 2.0], [4.0])])
def test_set_points_rejects_unpaired_coordinates(spectrum_hdf5, devs, freqs):
    state, name = _loaded(spectrum_hdf5)
    before = state.get_spectrum(name)

    with pytest.raises(ValueError, match="same length"):
        PointsService(state).set_points(
            name, np.array(devs), np.array(freqs), synthetic_pick_state(state, name)
        )

    assert state.get_spectrum(name) is before
