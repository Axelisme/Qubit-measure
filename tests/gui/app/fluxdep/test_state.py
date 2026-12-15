"""Public state writes and resource versions for fluxdep-gui."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from zcu_tools.analysis.fluxdep.models import NativePoints
from zcu_tools.analysis.fluxdep.search import ParamBounds
from zcu_tools.analysis.spectrum import SpectrumData
from zcu_tools.gui.app.fluxdep.state import (
    PROJECT_VERSION_KEY,
    SELECTION_VERSION_KEY,
    SPECTRUM_SET_VERSION_KEY,
    AlignmentPublication,
    FluxDepState,
    SpectrumEntry,
    SpecType,
    VersionTable,
    spectrum_version_key,
)
from zcu_tools.gui.expected_error import (
    ExpectedError,
    ExpectedErrorCategory,
    InvalidInputError,
)

from tests.gui.app.fluxdep._points import synthetic_pick_state


def _empty_points() -> NativePoints:
    e = np.empty(0, dtype=np.float64)
    return NativePoints(dev_values=e.copy(), freqs=e.copy())


def _make_entry(name: str, spec_type: SpecType = "OneTone") -> SpectrumEntry:
    e = np.linspace(0.0, 1.0, 3).astype(np.float64)
    raw = SpectrumData(
        dev_values=e.copy(),
        fluxs=e.copy(),
        freqs=e.copy(),
        signals=np.zeros((3, 3), dtype=np.complex128),
    )
    return SpectrumEntry(
        name=name, spec_type=spec_type, raw=raw, points=_empty_points()
    )


# ---------------------------------------------------------------------------
# Shared VersionTable's existing bump/forget behavior
# ---------------------------------------------------------------------------


def test_version_absent_is_zero():
    vt = VersionTable()
    assert vt.get("anything") == 0


def test_version_bump_monotonic():
    vt = VersionTable()
    assert vt.bump("k") == 1
    assert vt.bump("k") == 2
    assert vt.get("k") == 2


def test_version_drop_prefix_resets_to_zero():
    vt = VersionTable()
    vt.bump("spectrum:a")
    vt.bump("spectrum:ab")
    vt.bump("other")
    vt.drop_prefix("spectrum:a")
    assert vt.get("spectrum:a") == 0
    assert vt.get("spectrum:ab") == 0  # prefix match
    assert vt.get("other") == 1  # untouched


def test_version_snapshot_is_copy():
    vt = VersionTable()
    vt.bump("k")
    snap = vt.snapshot()
    snap["k"] = 99
    assert vt.get("k") == 1


# ---------------------------------------------------------------------------
# FluxDepState — spectrum collection + version bump↔drop
# ---------------------------------------------------------------------------


def test_put_spectrum_new_bumps_per_key_and_set():
    st = FluxDepState()
    st.put_spectrum(_make_entry("a"))
    assert st.version.get(spectrum_version_key("a")) == 1
    assert st.version.get(SPECTRUM_SET_VERSION_KEY) == 1
    assert "a" in st.spectrums


def test_put_spectrum_rejects_duplicate_without_mutation():
    st = FluxDepState()
    original = _make_entry("a")
    st.put_spectrum(original)
    st.set_active("a")
    versions = st.version.snapshot()

    with pytest.raises(ValueError, match="already exists"):
        st.put_spectrum(_make_entry("a", spec_type="TwoTone"))

    assert list(st.spectrums) == ["a"]
    assert st.get_spectrum("a") is original
    assert st.active_spectrum == "a"
    assert st.version.snapshot() == versions


def test_put_spectrum_rejects_a_prepopulated_region_without_mutation():
    st = FluxDepState()
    st.put_spectrum(_make_entry("a"))
    st.set_active("a")
    st.set_selection({}, 0.2)
    stored_entry = st.get_spectrum("a")
    before_versions = st.version.snapshot()
    incoming = _make_entry("new")
    incoming.region_mask = np.ones((3, 3), dtype=np.bool_)
    incoming_mask = incoming.region_mask

    with pytest.raises(ValueError, match="cannot carry a region mask"):
        st.put_spectrum(incoming)

    assert incoming.region_mask is incoming_mask
    assert list(st.spectrums) == ["a"]
    assert st.get_spectrum("a") is stored_entry
    assert st.active_spectrum == "a"
    assert st.selection.min_distance == 0.2
    assert st.version.snapshot() == before_versions


def test_remove_spectrum_drops_key_bumps_set():
    st = FluxDepState()
    st.put_spectrum(_make_entry("a"))
    st.remove_spectrum("a")
    assert "a" not in st.spectrums
    assert st.version.get(spectrum_version_key("a")) == 0  # dropped
    assert st.version.get(SPECTRUM_SET_VERSION_KEY) == 2  # add + remove


@pytest.mark.parametrize("name", ["foo", "譜:*", "a:b"])
def test_remove_spectrum_preserves_prefix_sibling(name: str):
    st = FluxDepState()
    sibling = _make_entry(name + "bar")
    st.put_spectrum(_make_entry(name))
    st.put_spectrum(sibling)
    sibling_version = st.version.get(spectrum_version_key(sibling.name))
    st.set_active(sibling.name)

    st.remove_spectrum(name)

    assert st.spectrums == {sibling.name: sibling}
    assert st.active_spectrum == sibling.name
    assert st.version.get(spectrum_version_key(name)) == 0
    assert st.version.get(spectrum_version_key(sibling.name)) == sibling_version
    assert st.version.get(SPECTRUM_SET_VERSION_KEY) == 3


def test_same_name_recreation_never_reuses_a_spectrum_version():
    st = FluxDepState()
    entry = _make_entry("a")
    key = spectrum_version_key(entry.name)
    st.put_spectrum(entry)
    assert st.version.get(key) == 1

    st.remove_spectrum(entry.name)
    assert st.version.get(key) == 0
    st.put_spectrum(_make_entry(entry.name))
    assert st.version.get(key) == 2

    st.remove_spectrum(entry.name)
    assert st.version.get(key) == 0
    st.put_spectrum(_make_entry(entry.name))
    assert st.version.get(key) == 3
    assert st.version.get(SPECTRUM_SET_VERSION_KEY) == 5


def _publish_alignment(
    state: FluxDepState,
    name: str,
    half: float,
    integer: float,
    source: str | None = None,
) -> None:
    period = 2 * (integer - half)
    entry = state.get_spectrum(name)
    axis = 0.5 + (entry.raw["dev_values"] - half) / period
    state.set_alignment(name, AlignmentPublication(half, integer, period, source), axis)


def test_alignment_updates_followers_retargets_and_detaches_on_removal():
    state = FluxDepState()
    for name in ("a", "b", "c"):
        state.put_spectrum(_make_entry(name))
    _publish_alignment(state, "a", 0.0, 0.5)
    _publish_alignment(state, "b", 0.0, 0.5, "a")
    _publish_alignment(state, "c", 1.0, 0.5)
    version_b = spectrum_version_key("b")
    before = state.version.get(version_b)

    _publish_alignment(state, "a", 0.5, 1.0)

    b = state.get_spectrum("b")
    assert (b.flux_half, b.flux_int) == (0.5, 1.0)
    np.testing.assert_allclose(b.raw["fluxs"], [0.0, 0.5, 1.0])
    assert state.version.get(version_b) == before + 1

    _publish_alignment(state, "a", 1.0, 0.5, "c")

    b = state.get_spectrum("b")
    assert (b.flux_half, b.flux_int, b.flux_period, b.alignment_source) == (
        1.0,
        0.5,
        -1.0,
        "c",
    )
    assert state.version.get(version_b) == before + 2
    state.remove_spectrum("a")
    assert state.get_spectrum("b").alignment_source == "c"

    state.remove_spectrum("c")

    b = state.get_spectrum("b")
    assert (b.flux_half, b.flux_int, b.alignment_source) == (1.0, 0.5, None)
    assert b.aligned
    assert state.version.get(version_b) == before + 3


@pytest.mark.parametrize("invalid", ["missing", "target", "unpublished", "follower"])
def test_alignment_rejects_invalid_sources_without_mutation(invalid):
    state = FluxDepState()
    for name in ("target", "source", "unpublished", "follower"):
        state.put_spectrum(_make_entry(name))
    _publish_alignment(state, "target", 0.0, 0.5)
    _publish_alignment(state, "source", 0.25, 0.75)
    _publish_alignment(state, "follower", 0.25, 0.75, "source")
    before = state.spectrums.copy()
    versions = state.version.snapshot()

    with pytest.raises(InvalidInputError, match=invalid):
        _publish_alignment(state, "target", 0.25, 0.75, invalid)

    assert state.spectrums == before
    assert state.version.snapshot() == versions
    assert state.alignment_source_candidates("target") == ["source"]
    assert state.alignment_source_candidates(None) == ["target", "source"]


def test_remove_active_spectrum_clears_active():
    st = FluxDepState()
    st.put_spectrum(_make_entry("a"))
    st.set_active("a")
    st.remove_spectrum("a")
    assert st.active_spectrum is None


def test_unknown_named_commands_leave_state_unchanged():
    st = FluxDepState()
    st.put_spectrum(_make_entry("譜:*"))
    st.set_active("譜:*")
    before = st.version.snapshot()
    entry = st.spectrums["譜:*"]
    for command in (
        lambda: st.get_spectrum("nope"),
        lambda: st.remove_spectrum("nope"),
        lambda: st.set_active("nope"),
    ):
        with pytest.raises(InvalidInputError) as caught:
            command()
        assert caught.value.category is ExpectedErrorCategory.INVALID_INPUT
        assert caught.value.reason_code == "unknown_spectrum"
        assert st.spectrums == {"譜:*": entry}
        assert st.active_spectrum == "譜:*"
        assert st.version.snapshot() == before


@pytest.mark.parametrize("name", ["譜:*", "a:b", "plain"])
def test_get_spectrum_returns_live_literal_entry(name: str):
    st = FluxDepState()
    entry = _make_entry(name)
    st.put_spectrum(entry)
    before = st.version.snapshot()
    assert st.get_spectrum(name) is entry
    assert st.version.snapshot() == before


def test_get_spectrum_rejects_foreign_thread_without_mutation():
    st = FluxDepState()
    entry = _make_entry("a")
    st.put_spectrum(entry)
    before = st.version.snapshot()
    with (
        ThreadPoolExecutor(max_workers=1) as pool,
        pytest.raises(RuntimeError, match="owner|thread") as caught,
    ):
        # The submitted foreign-thread call must reject without any owner delivery.
        pool.submit(st.get_spectrum, "a").result(timeout=30)
    assert not isinstance(caught.value, ExpectedError)
    assert st.get_spectrum("a") is entry
    assert st.version.snapshot() == before


def test_set_alignment_marks_aligned_and_bumps():
    st = FluxDepState()
    st.put_spectrum(_make_entry("a"))
    v0 = st.version.get(spectrum_version_key("a"))
    new_fluxs = st.spectrums["a"].raw["dev_values"].copy()
    st.set_alignment(
        "a",
        alignment=AlignmentPublication(flux_half=1.0, flux_int=2.0, flux_period=2.0),
        new_fluxs=new_fluxs,
    )
    entry = st.spectrums["a"]
    assert entry.aligned is True
    assert (entry.flux_half, entry.flux_int, entry.flux_period) == (1.0, 2.0, 2.0)
    assert st.version.get(spectrum_version_key("a")) == v0 + 1


def test_set_points_marks_selected_and_bumps():
    st = FluxDepState()
    st.put_spectrum(_make_entry("a"))
    v0 = st.version.get(spectrum_version_key("a"))
    pts = NativePoints(
        dev_values=np.array([1.0]),
        freqs=np.array([5.0]),
    )
    st.set_points("a", pts, synthetic_pick_state(st, "a"))
    assert st.spectrums["a"].points_completed is True
    assert st.version.get(spectrum_version_key("a")) == v0 + 1


def test_set_points_empty_completes_stage_without_available_points():
    st = FluxDepState()
    st.put_spectrum(_make_entry("a"))
    v0 = st.version.get(spectrum_version_key("a"))
    empty = NativePoints(
        dev_values=np.array([], dtype=np.float64),
        freqs=np.array([], dtype=np.float64),
    )
    st.set_points("a", empty, synthetic_pick_state(st, "a"))
    assert st.spectrums["a"].points_completed is True
    assert st.spectrums["a"].point_count == 0
    assert st.version.get(spectrum_version_key("a")) == v0 + 1


def test_republishing_points_and_alignment_leaves_the_published_region_unchanged():
    state = _three_point_state()
    assert state.get_spectrum("a").region_mask is None
    area = np.ones((3, 3), dtype=np.bool_)
    area[1, 2] = False
    state.set_selection({"a": area}, 0.1)
    selection_version = state.version.get(SELECTION_VERSION_KEY)

    state.set_points(
        "a",
        NativePoints(dev_values=np.array([0.51]), freqs=np.array([0.95])),
        synthetic_pick_state(state, "a"),
    )
    state.set_alignment(
        "a", AlignmentPublication(0.5, 1.5, 2.0, None), np.array([0.25, 0.5, 0.75])
    )

    np.testing.assert_array_equal(state.get_spectrum("a").region_mask, area)
    assert state.selection.min_distance == 0.1
    assert state.version.get(SELECTION_VERSION_KEY) == selection_version


def test_set_selection_bumps_selection():
    st = FluxDepState()
    st.put_spectrum(_make_entry("a"))
    st.set_points(
        "a",
        NativePoints(dev_values=np.arange(3.0), freqs=np.arange(3.0)),
        synthetic_pick_state(st, "a"),
    )
    region = np.eye(3, dtype=np.bool_)
    st.set_selection({"a": region}, 0.0)
    assert st.version.get(SELECTION_VERSION_KEY) == 1
    region[:] = False
    np.testing.assert_array_equal(
        st.get_spectrum("a").region_mask, np.eye(3, dtype=np.bool_)
    )


def _three_point_state() -> FluxDepState:
    st = FluxDepState()
    for name in ("a", "b"):
        st.put_spectrum(_make_entry(name))
        st.set_alignment(
            name,
            AlignmentPublication(0.0, 1.0, 2.0, None),
            np.linspace(0.0, 1.0, 3),
        )
        three = np.arange(3.0)
        st.set_points(
            name,
            NativePoints(dev_values=three, freqs=three),
            synthetic_pick_state(st, name),
        )
    return st


@pytest.mark.parametrize(
    "invalid",
    [np.ones(3, dtype=np.bool_), np.ones((3, 3), dtype=np.float64)],
)
def test_rejecting_one_invalid_grid_publishes_no_regions(invalid):
    st = _three_point_state()
    before = st.version.snapshot()
    with pytest.raises(ValueError, match="region mask"):
        st.set_selection({"a": np.ones((3, 3), dtype=np.bool_), "b": invalid}, 0.1)
    assert st.get_spectrum("a").region_mask is None
    assert st.get_spectrum("b").region_mask is None
    assert st.version.snapshot() == before


def test_set_project_bumps_project():
    st = FluxDepState()
    st.set_project(None)
    assert st.version.get(PROJECT_VERSION_KEY) == 1
    assert st.project is None


def test_set_fit_params_bumps_and_clears_result():
    from zcu_tools.analysis.fluxdep.models import TransitionDict
    from zcu_tools.gui.app.fluxdep.state import FIT_VERSION_KEY

    st = FluxDepState()
    st.set_fit_result((5.0, 1.0, 0.5))  # a stale result
    assert st.fit.has_result
    before = st.version.get(FIT_VERSION_KEY)
    st.set_fit_params(
        "db.h5",
        ParamBounds(EJ=(2.0, 7.0), EC=(0.5, 1.5), EL=(0.2, 0.8)),
        TransitionDict({"transitions": [(0, 1)]}),
        5.5,
        9.0,
    )
    # changing inputs clears the stale result and bumps the version
    assert st.fit.params is None
    assert st.fit.search_db == "db.h5"
    assert st.fit.r_f == 5.5
    assert st.version.get(FIT_VERSION_KEY) == before + 1


def test_set_fit_result_records_params():
    from zcu_tools.gui.app.fluxdep.state import FIT_VERSION_KEY

    st = FluxDepState()
    before = st.version.get(FIT_VERSION_KEY)
    st.set_fit_result((4.2, 1.1, 0.3))
    assert st.fit.params == (4.2, 1.1, 0.3)
    assert st.fit.has_result
    assert st.version.get(FIT_VERSION_KEY) == before + 1


# --- transitions r_f/sample_f helpers (Optional) ---------------------------


def test_transitions_need_r_f():
    from zcu_tools.analysis.fluxdep.models import TransitionDict
    from zcu_tools.gui.app.fluxdep.state import transitions_need_r_f

    assert transitions_need_r_f(TransitionDict({"red side": [(0, 1)]}))
    assert transitions_need_r_f(TransitionDict({"blue side": [(0, 1)]}))
    assert not transitions_need_r_f(TransitionDict({"transitions": [(0, 1)]}))
    assert not transitions_need_r_f(
        TransitionDict({"mirror": [(0, 1)]})
    )  # needs sample_f


def test_transitions_need_sample_f():
    from zcu_tools.analysis.fluxdep.models import TransitionDict
    from zcu_tools.gui.app.fluxdep.state import transitions_need_sample_f

    assert transitions_need_sample_f(TransitionDict({"mirror": [(0, 1)]}))
    assert transitions_need_sample_f(TransitionDict({"mirror blue": [(0, 1)]}))
    assert not transitions_need_sample_f(TransitionDict({"transitions": [(0, 1)]}))


def test_fit_state_freqs_default_none():
    st = FluxDepState()
    assert st.fit.r_f is None
    assert st.fit.sample_f is None
