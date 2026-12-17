"""Live cross-spectrum region editing and published point projection."""

from dataclasses import replace

import numpy as np
import pytest
from zcu_tools.analysis.fluxdep.cross_selection import analyze_cross_selection
from zcu_tools.analysis.fluxdep.processing import cast2real_and_norm
from zcu_tools.analysis.fluxdep.stroke import BrushPoint, BrushStroke, BrushTool
from zcu_tools.gui.app.fluxdep.controller import Controller
from zcu_tools.gui.app.fluxdep.interactive import (
    CrossSelectionContext,
)
from zcu_tools.gui.app.fluxdep.state import (
    SELECTION_VERSION_KEY,
    FluxDepState,
    SpectrumEntry,
)
from zcu_tools.gui.expected_error import FailedPreconditionError

from tests.gui.app.fluxdep._points import synthetic_pick_state
from tests.gui.app.fluxdep._regions import full_regions


def _draft_mask(context: CrossSelectionContext) -> np.ndarray:
    return analyze_cross_selection(
        context.read_inputs(), context.session.snapshot()
    ).point_mask


def test_filter_publishes_on_open_commit_and_undo_without_bumping_on_noop(
    cross_controller,
):
    ctrl = cross_controller
    owner = ctrl.interactive
    context = owner.begin_cross_selection()
    for name in ("a", "b"):
        region = ctrl.state.get_spectrum(name).region_mask
        assert region is not None and region.all()

    context.plugin.erase_all.execute(context.session, None)
    assert ctrl.selected_pointcloud()[0].size == 0
    ctrl.state.set_fit_result((5.0, 1.0, 0.5))
    before = ctrl.state.version.get(SELECTION_VERSION_KEY)
    assert owner.begin_cross_selection() is context
    context.plugin.erase_all.execute(context.session, None)
    context.plugin.set_tool.execute(context.session, BrushTool(width=0.1))
    assert ctrl.state.version.get(SELECTION_VERSION_KEY) == before
    assert not ctrl.state.fit_stale_reasons
    context.plugin.set_tool.execute(context.session, BrushTool(mode="select"))
    assert ctrl.state.version.get(SELECTION_VERSION_KEY) == before
    assert not ctrl.state.fit_stale_reasons
    context.plugin.restore_all.execute(context.session, None)
    assert ctrl.selected_pointcloud()[0].size == 4
    context.session.undo()
    assert ctrl.selected_pointcloud()[0].size == 0
    assert ctrl.state.fit_stale_reasons


def test_external_selection_keeps_session_and_undo(cross_controller):
    ctrl = cross_controller
    owner = ctrl.interactive
    context = owner.begin_cross_selection()
    context.plugin.set_min_distance.execute(context.session, 0.1)
    ctrl.set_selection(full_regions(ctrl.state, erased={"a": [(0, 0)]}), 0.5)
    assert owner.current_cross_selection() is context
    assert context.session.can_undo()
    assert context.session.snapshot().min_distance == 0.1
    context.session.undo()
    assert ctrl.state.selection.min_distance == 0.0
    assert ctrl.selected_pointcloud()[0].size == 4


def test_same_distance_commit_republishes_filter_after_an_external_write(
    cross_controller,
):
    ctrl = cross_controller
    context = ctrl.interactive.begin_cross_selection()
    context.plugin.erase_all.execute(context.session, None)
    ctrl.set_selection(full_regions(ctrl.state), 0.5)
    before = ctrl.state.version.get(SELECTION_VERSION_KEY)

    context.plugin.set_min_distance.execute(context.session, 0.0)

    assert ctrl.state.selection.min_distance == 0.0
    assert ctrl.selected_pointcloud()[0].size == 0
    assert ctrl.state.version.get(SELECTION_VERSION_KEY) == before + 1


def test_republished_points_use_the_published_region_and_search_cloud(cross_controller):
    ctrl = cross_controller
    context = ctrl.interactive.begin_cross_selection()
    context.plugin.stroke.execute(
        context.session, BrushStroke((BrushPoint(0.0, 4.0),), 0.0, "erase")
    )

    ctrl.set_points(
        "a",
        np.array([0.08, 0.28]),
        np.array([4.08, 4.32]),
        synthetic_pick_state(ctrl.state, "a"),
    )

    fluxs, freqs = ctrl.selected_pointcloud()
    np.testing.assert_allclose(fluxs, [0.28, 0.5])
    np.testing.assert_allclose(freqs, [4.32, 4.5])
    summaries = {item.name: item for item in ctrl.spectrum_rows()}
    assert summaries["a"].filter_excluded_count == 1


def test_live_filter_survives_republication_and_new_spectra_start_selected(
    cross_controller,
):
    ctrl = cross_controller
    context = ctrl.interactive.begin_cross_selection()
    context.plugin.erase_all.execute(context.session, None)

    ctrl.set_points(
        "a", np.array([0.2]), np.array([4.3]), synthetic_pick_state(ctrl.state, "a")
    )
    ctrl.set_alignment("a", 0.4, 1.0)
    ctrl.state.put_spectrum(
        replace(ctrl.state.get_spectrum("b"), name="new", region_mask=None)
    )

    assert ctrl.interactive.current_cross_selection() is context
    assert context.session.can_undo()
    ctrl.interactive.begin_cross_selection()
    np.testing.assert_array_equal(ctrl.selected_pointcloud()[0], [0.5])


def test_removing_spectrum_without_filter_region_keeps_undo(cross_controller):
    ctrl = cross_controller
    ctrl.state.put_spectrum(
        replace(
            ctrl.state.get_spectrum("b"),
            name="unsampled",
            points={"dev_values": np.empty(0), "freqs": np.empty(0)},
            points_completed=False,
            region_mask=None,
        )
    )
    context = ctrl.interactive.begin_cross_selection()
    context.plugin.erase_all.execute(context.session, None)
    assert ctrl.selected_pointcloud()[0].size == 0

    ctrl.remove_spectrum("unsampled")

    assert context.session.can_undo()
    context.session.undo()
    assert ctrl.selected_pointcloud()[0].size == 4


def test_removal_forgets_the_region_and_undo_before_same_name_reload(
    cross_controller,
):
    ctrl = cross_controller
    original = ctrl.state.get_spectrum("b")
    context = ctrl.interactive.begin_cross_selection()
    context.plugin.erase_all.execute(context.session, None)
    context.plugin.set_min_distance.execute(context.session, 0.01)
    assert context.session.can_undo()
    version = ctrl.state.version.get(SELECTION_VERSION_KEY)
    remaining_region = ctrl.state.get_spectrum("a").region_mask

    ctrl.remove_spectrum("b")
    assert ctrl.state.version.get(SELECTION_VERSION_KEY) == version
    np.testing.assert_array_equal(
        ctrl.state.get_spectrum("a").region_mask, remaining_region
    )
    ctrl.state.put_spectrum(original)

    assert ctrl.interactive.current_cross_selection() is context
    assert not context.session.can_undo()
    assert ctrl.selected_pointcloud()[0].size == 1


def test_removing_a_filtered_spectrum_invalidates_undo_and_redo(cross_controller):
    ctrl = cross_controller
    context = ctrl.interactive.begin_cross_selection()
    context.plugin.erase_all.execute(context.session, None)
    context.plugin.restore_all.execute(context.session, None)
    assert ctrl.selected_pointcloud()[0].size == 4
    context.session.undo()
    assert ctrl.selected_pointcloud()[0].size == 0
    assert context.session.can_undo() and context.session.can_redo()

    ctrl.remove_spectrum("b")

    assert ctrl.selected_pointcloud()[0].size == 0
    assert not context.session.can_undo()
    assert not context.session.can_redo()


def test_filter_seeds_from_published_regions_and_distance(cross_controller):
    ctrl = cross_controller
    regions = full_regions(ctrl.state, erased={"a": [(0, 0), (4, 2)], "b": [(2, 1)]})
    ctrl.set_selection(regions, 0.08)
    first = ctrl.interactive.begin_cross_selection()
    assert ctrl.interactive.begin_cross_selection() is first
    inputs = first.read_inputs()
    assert tuple(item.name for item in inputs.backgrounds) == ("a", "b")
    assert inputs.flux_bound == (0.0, 1.0)
    assert inputs.freq_bound == (4.0, 5.0)
    np.testing.assert_array_equal(_draft_mask(first), [False, True, False, False])
    assert first.session.snapshot().min_distance == 0.08
    assert not first.session.can_undo()


def test_no_cloud_and_disposed_owner_fail_without_session(cross_controller):
    ctrl = cross_controller
    for name in list(ctrl.state.spectrums):
        ctrl.set_points(
            name, np.empty(0), np.empty(0), synthetic_pick_state(ctrl.state, name)
        )
    with pytest.raises(FailedPreconditionError):
        ctrl.interactive.begin_cross_selection()
    assert ctrl.interactive.current_cross_selection() is None
    ctrl.interactive.dispose()
    with pytest.raises(FailedPreconditionError):
        ctrl.interactive.begin_cross_selection()


def test_live_background_follows_removed_and_reloaded_signals(cross_controller):
    ctrl = cross_controller
    context = ctrl.interactive.begin_cross_selection()
    entry = ctrl.state.get_spectrum("a")
    signals = np.arange(15, dtype=np.float64).reshape(5, 3) * (1 + 1j)
    ctrl.remove_spectrum("a")
    ctrl.state.put_spectrum(
        replace(entry, raw={**entry.raw, "signals": signals}, region_mask=None)
    )

    background = next(bg for bg in context.read_inputs().backgrounds if bg.name == "a")
    np.testing.assert_array_equal(
        background.real_signals, cast2real_and_norm(signals, use_phase=True)
    )


@pytest.fixture
def column_cloud_controller():
    """One aligned spectrum: same-flux columns of three, singles between them.

    Raw axes span flux [0, 1] and 4-5 GHz, so normalized distances equal the
    point offsets below. At min_distance 0.1 a second downsample of the kept
    points drops more of them, so a reopen seeded from kept would not round-trip.
    """
    columns = np.linspace(0.0, 1.0, 6)
    fluxs = np.concatenate([np.repeat(columns, 3), columns[:-1] + 0.02])
    offsets = np.concatenate([np.tile([0.0, 0.1, 0.2], 6), np.full(5, 0.05)])
    freqs = 4.0 + offsets
    state = FluxDepState()
    state.put_spectrum(
        SpectrumEntry(
            name="a",
            spec_type="TwoTone",
            raw={
                "dev_values": np.array([0.0, 0.5, 1.0]),
                "fluxs": np.array([0.0, 0.5, 1.0]),
                "freqs": np.array([4.0, 4.5, 5.0]),
                "signals": np.ones((3, 3), dtype=np.complex128),
            },
            points={"dev_values": fluxs.copy(), "freqs": freqs},
            flux_half=0.5,
            flux_int=1.0,
            flux_period=1.0,
            aligned=True,
            points_completed=True,
        )
    )
    ctrl = Controller(state)
    yield ctrl
    ctrl.interactive.dispose()


def test_reopening_or_changing_distance_filters_from_published_regions(
    column_cloud_controller,
):
    ctrl = column_cloud_controller
    draft = ctrl.interactive.begin_cross_selection()
    draft.plugin.stroke.execute(
        draft.session, BrushStroke((BrushPoint(0.0, 4.0),), 0.0, "erase")
    )
    ctrl.state.set_fit_result((5.0, 1.0, 0.5))
    version = ctrl.state.version.get(SELECTION_VERSION_KEY)
    draft.plugin.set_min_distance.execute(draft.session, 0.1)
    assert ctrl.state.version.get(SELECTION_VERSION_KEY) == version + 1
    assert ctrl.state.fit_stale_reasons
    first = ctrl.selected_pointcloud()
    region = ctrl.state.get_spectrum("a").region_mask
    assert region is not None and not region[0, 0]

    reopened = ctrl.interactive.begin_cross_selection()
    np.testing.assert_array_equal(ctrl.selected_pointcloud(), first)

    reopened.plugin.set_min_distance.execute(reopened.session, 0.0)
    fluxs, _ = ctrl.selected_pointcloud()
    assert fluxs.size > first[0].size
    assert 0.0 not in fluxs
    assert ctrl.state.selection.min_distance == 0.0
    np.testing.assert_array_equal(ctrl.state.get_spectrum("a").region_mask, region)


def test_reopened_filter_keeps_published_region_and_starts_without_undo(
    column_cloud_controller, tmp_path
):
    ctrl = column_cloud_controller
    first = ctrl.interactive.begin_cross_selection()
    first.plugin.erase_all.execute(first.session, None)
    filepath = ctrl.save_session(str(tmp_path / "session.hdf5"))
    ctrl.open_session(filepath)

    reopened = ctrl.interactive.begin_cross_selection()
    assert not _draft_mask(reopened).any()
    assert not reopened.session.can_undo()
