"""Live cross-spectrum region editing and published point projection."""

from dataclasses import replace

import numpy as np
import pytest
from zcu_tools.analysis.fluxdep.cross_selection import analyze_cross_selection
from zcu_tools.analysis.fluxdep.processing import cast2real_and_norm
from zcu_tools.analysis.fluxdep.stroke import BrushPoint, BrushStroke
from zcu_tools.gui.app.fluxdep.controller import Controller
from zcu_tools.gui.app.fluxdep.event_bus import SelectionChangedPayload
from zcu_tools.gui.app.fluxdep.interactive import (
    CrossSelectionContext,
    FluxDepInteractiveOwner,
    FluxDepInteractivePorts,
)
from zcu_tools.gui.app.fluxdep.state import (
    SELECTION_VERSION_KEY,
    FluxDepState,
    SpectrumEntry,
)
from zcu_tools.gui.expected_error import FailedPreconditionError
from zcu_tools.gui.session.adapters.manual_owner_scheduler import ManualOwnerScheduler

from tests.gui.app.fluxdep._regions import full_regions


def _draft_mask(context: CrossSelectionContext) -> np.ndarray:
    return analyze_cross_selection(
        context.read_inputs(), context.session.snapshot()
    ).point_mask


def test_republished_points_use_the_published_region_and_search_cloud(cross_controller):
    ctrl = cross_controller
    context = ctrl.interactive.begin_cross_selection()
    context.plugin.stroke.execute(
        context.session, BrushStroke((BrushPoint(0.0, 4.0),), 0.0, "erase")
    )
    ctrl.interactive.finish_cross_selection()

    ctrl.set_points("a", np.array([0.08, 0.28]), np.array([4.08, 4.32]))

    fluxs, freqs = ctrl.selected_pointcloud()
    np.testing.assert_allclose(fluxs, [0.28, 0.5])
    np.testing.assert_allclose(freqs, [4.32, 4.5])
    summaries = {item.name: item for item in ctrl.spectrum_rows()}
    assert summaries["a"].filter_excluded_count == 1


def test_live_draft_survives_republication_and_new_spectra_start_selected(
    cross_controller,
):
    ctrl = cross_controller
    context = ctrl.interactive.begin_cross_selection()
    context.plugin.clear.execute(context.session, None)

    ctrl.set_points("a", np.array([0.2]), np.array([4.3]))
    ctrl.set_alignment("a", 0.4, 1.0)
    ctrl.state.put_spectrum(replace(ctrl.state.get_spectrum("b"), name="new"))

    assert ctrl.interactive.current_cross_selection() is context
    assert context.session.can_undo()
    result = ctrl.interactive.apply_cross_selection()
    np.testing.assert_array_equal(result.point_mask, [False, False, True])


def test_removal_forgets_the_draft_region_and_undo_before_same_name_reload(
    cross_controller,
):
    ctrl = cross_controller
    original = ctrl.state.get_spectrum("b")
    context = ctrl.interactive.begin_cross_selection()
    context.plugin.clear.execute(context.session, None)
    context.plugin.set_min_distance.execute(context.session, 0.01)
    assert context.session.can_undo()

    ctrl.remove_spectrum("b")
    ctrl.state.put_spectrum(original)

    assert ctrl.interactive.current_cross_selection() is context
    assert not context.session.can_undo()
    result = ctrl.interactive.apply_cross_selection()
    np.testing.assert_array_equal(result.point_mask, [False, False, False, True])


def test_seed_uses_published_regions_and_distance_after_discard(cross_controller):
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
    first.plugin.clear.execute(first.session, None)
    ctrl.interactive.cancel_selection()

    new = ctrl.interactive.begin_cross_selection()
    assert new is not first
    np.testing.assert_array_equal(_draft_mask(new), [False, True, False, False])
    assert new.session.snapshot().min_distance == 0.08


def test_apply_publishes_once_and_detaches_the_kept_masks(cross_controller):
    ctrl = cross_controller
    context = ctrl.interactive.begin_cross_selection()
    notifications: list[SelectionChangedPayload] = []
    subscription = ctrl.bus.subscribe(SelectionChangedPayload, notifications.append)
    try:
        before_version = ctrl.state.version.get(SELECTION_VERSION_KEY)
        # The two coincident points at (0.5, 4.5) occupy the grid cell (0.4, 4.3).
        context.plugin.stroke.execute(
            context.session, BrushStroke((BrushPoint(0.4, 4.3),), 0.0, "erase")
        )
        result = ctrl.interactive.apply_cross_selection()
        np.testing.assert_array_equal(result.point_mask, [True, False, True, False])
        result.selected[0][:] = False
        np.testing.assert_array_equal(ctrl.selected_pointcloud()[0], [0.0, 1.0])
        np.testing.assert_array_equal(_draft_mask(context), [True, False, True, False])
        assert len(notifications) == 1
        assert ctrl.state.version.get(SELECTION_VERSION_KEY) == before_version + 1
        assert ctrl.interactive.current_cross_selection() is context

        context.session.undo()
        assert _draft_mask(context).all()
        context.plugin.clear.execute(context.session, None)
        assert not ctrl.interactive.apply_cross_selection().point_mask.any()
        assert len(notifications) == 2
    finally:
        subscription.unsubscribe()


def test_external_selection_retires_the_current_draft(cross_controller):
    ctrl = cross_controller
    context = ctrl.interactive.begin_cross_selection()
    ctrl.set_selection(full_regions(ctrl.state), 0.01)
    assert ctrl.interactive.current_cross_selection() is None
    with pytest.raises(FailedPreconditionError):
        context.plugin.clear.execute(context.session, None)
    with pytest.raises(FailedPreconditionError):
        ctrl.interactive.apply_cross_selection()


def test_no_cloud_and_disposed_owner_fail_without_session(cross_controller):
    ctrl = cross_controller
    for name in list(ctrl.state.spectrums):
        ctrl.set_points(name, np.empty(0), np.empty(0))
    with pytest.raises(FailedPreconditionError):
        ctrl.interactive.begin_cross_selection()
    assert ctrl.interactive.current_cross_selection() is None
    ctrl.interactive.dispose()
    with pytest.raises(FailedPreconditionError):
        ctrl.interactive.begin_cross_selection()


@pytest.mark.parametrize("publish_before_failure", [False, True])
def test_apply_failure_keeps_input_and_releases_self_publication_guard(
    cross_controller, publish_before_failure
):
    ctrl = cross_controller

    def fail_selection(regions, distance):
        if publish_before_failure:
            ctrl.set_selection(regions, distance)
        raise OSError("selection publication unavailable")

    owner = FluxDepInteractiveOwner(
        ctrl.state,
        ctrl.bus,
        ManualOwnerScheduler(),
        ports=FluxDepInteractivePorts(
            background=None,
            publish_alignment=ctrl.set_alignment,
            publish_points=ctrl.set_points,
            cross_selection_inputs=ctrl.cross_selection_inputs,
            publish_selection=fail_selection,
        ),
    )
    try:
        context = owner.begin_cross_selection()
        context.plugin.clear.execute(context.session, None)
        with pytest.raises(OSError, match="publication unavailable"):
            owner.apply_cross_selection()
        assert owner.current_cross_selection() is context
        context.session.undo()
        assert _draft_mask(context).all()
        if publish_before_failure:
            assert ctrl.selected_pointcloud()[0].size == 0
        ctrl.set_selection(full_regions(ctrl.state), 0.0)
        assert owner.current_cross_selection() is None
        with pytest.raises(FailedPreconditionError):
            context.plugin.clear.execute(context.session, None)
    finally:
        owner.dispose()


def test_live_background_follows_removed_and_reloaded_signals(cross_controller):
    ctrl = cross_controller
    context = ctrl.interactive.begin_cross_selection()
    entry = ctrl.state.get_spectrum("a")
    signals = np.arange(15, dtype=np.float64).reshape(5, 3) * (1 + 1j)
    ctrl.remove_spectrum("a")
    ctrl.state.put_spectrum(replace(entry, raw={**entry.raw, "signals": signals}))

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
    draft.plugin.set_min_distance.execute(draft.session, 0.1)
    ctrl.interactive.finish_cross_selection()
    first = ctrl.selected_pointcloud()
    region = ctrl.state.get_spectrum("a").region_mask
    assert region is not None and not region[0, 0]

    reopened = ctrl.interactive.begin_cross_selection()
    unchanged = ctrl.interactive.apply_cross_selection()
    np.testing.assert_array_equal(unchanged.fluxs[unchanged.point_mask], first[0])
    np.testing.assert_array_equal(unchanged.freqs[unchanged.point_mask], first[1])

    reopened.plugin.set_min_distance.execute(reopened.session, 0.0)
    ctrl.interactive.finish_cross_selection()
    fluxs, _ = ctrl.selected_pointcloud()
    assert fluxs.size > first[0].size
    assert 0.0 not in fluxs
    assert ctrl.state.selection.min_distance == 0.0
    np.testing.assert_array_equal(ctrl.state.get_spectrum("a").region_mask, region)


def test_v2_restored_spectrum_reopens_without_a_published_region(
    column_cloud_controller, tmp_path
):
    ctrl = column_cloud_controller
    first = ctrl.interactive.begin_cross_selection()
    first.plugin.clear.execute(first.session, None)
    ctrl.interactive.finish_cross_selection()
    filepath = ctrl.export_spectrums(str(tmp_path / "checkpoint.hdf5"))
    ctrl.remove_spectrum("a")
    ctrl.load_processed_spectrums(filepath)

    reopened = ctrl.interactive.begin_cross_selection()
    assert bool(_draft_mask(reopened).all())
    assert _draft_mask(reopened).size == 23
