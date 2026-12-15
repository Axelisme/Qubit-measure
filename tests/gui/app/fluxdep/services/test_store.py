"""Tests for SpectrumStore + SelectionService."""

from __future__ import annotations

import numpy as np
import pytest
from zcu_tools.analysis.fluxdep.models import NativePoints
from zcu_tools.analysis.spectrum import SpectrumData
from zcu_tools.gui.app.fluxdep.services.alignment import AlignmentService, PointsService
from zcu_tools.gui.app.fluxdep.services.store import SelectionService, SpectrumStore
from zcu_tools.gui.app.fluxdep.state import (
    SELECTION_VERSION_KEY,
    FluxDepState,
    SpectrumEntry,
)
from zcu_tools.gui.expected_error import InvalidInputError

from tests.gui.app.fluxdep._points import synthetic_pick_state


def _empty_points() -> NativePoints:
    e = np.empty(0, dtype=np.float64)
    return NativePoints(dev_values=e.copy(), freqs=e.copy())


def _entry(name: str) -> SpectrumEntry:
    e = np.linspace(0.0, 1.0, 3).astype(np.float64)
    raw = SpectrumData(
        dev_values=e.copy(),
        fluxs=e.copy(),
        freqs=e.copy(),
        signals=np.zeros((3, 3), dtype=np.complex128),
    )
    return SpectrumEntry(
        name=name, spec_type="OneTone", raw=raw, points=_empty_points()
    )


# --- SpectrumStore ---------------------------------------------------------


def test_store_list_get_remove():
    st = FluxDepState()
    store = SpectrumStore(st)
    st.put_spectrum(_entry("a"))
    st.put_spectrum(_entry("b"))
    assert set(store.list_spectrums()) == {"a", "b"}
    assert store.get_spectrum("a").name == "a"
    store.remove_spectrum("a")
    assert store.list_spectrums() == ["b"]


def test_store_unknown_lookup_uses_nominal_state_contract():
    st = FluxDepState()
    with pytest.raises(InvalidInputError) as caught:
        SpectrumStore(st).get_spectrum("missing")
    assert caught.value.reason_code == "unknown_spectrum"
    assert st.version.snapshot() == {}


def test_store_set_active():
    st = FluxDepState()
    st.put_spectrum(_entry("a"))
    SpectrumStore(st).set_active("a")
    assert st.active_spectrum == "a"


# --- SelectionService ------------------------------------------------------


def _with_points(st: FluxDepState, name: str, devs, freqs) -> None:
    st.put_spectrum(_entry(name))
    PointsService(st).set_points(
        name, np.array(devs), np.array(freqs), synthetic_pick_state(st, name)
    )
    if devs:
        AlignmentService(st).set_alignment(name, 0.0, 1.0)


def test_derive_pointcloud_concatenates_in_order():
    st = FluxDepState()
    _with_points(st, "a", [0.0, 1.0], [5.0, 5.1])
    _with_points(st, "noise", [], [])
    _with_points(st, "b", [2.0], [5.2])
    assert st.spectrums["noise"].points_completed
    sel = SelectionService(st)
    fluxs, freqs = sel.derive_pointcloud()
    np.testing.assert_allclose(fluxs, [0.5, 1.0, 1.5])
    np.testing.assert_allclose(freqs, [5.0, 5.1, 5.2])


def test_derive_pointcloud_empty():
    st = FluxDepState()
    _with_points(st, "noise", [], [])
    fluxs, freqs = SelectionService(st).derive_pointcloud()
    assert fluxs.size == 0 and freqs.size == 0


def test_set_selection_bumps_and_stores():
    st = FluxDepState()
    _with_points(st, "a", [0.0, 1.0, 2.0], [5.0, 5.1, 5.2])
    sel = SelectionService(st)
    region = np.zeros_like(st.get_spectrum("a").raw["signals"], dtype=np.bool_)
    sel.set_selection({"a": region}, 0.0)
    assert st.version.get(SELECTION_VERSION_KEY) == 1
    np.testing.assert_array_equal(st.get_spectrum("a").region_mask, region)


def test_set_selection_grid_shape_mismatch_raises():
    st = FluxDepState()
    _with_points(st, "a", [0.0, 1.0], [5.0, 5.1])
    with pytest.raises(ValueError, match="region mask"):
        SelectionService(st).set_selection({"a": np.array([True, False, True])}, 0.0)
