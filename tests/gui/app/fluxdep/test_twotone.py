"""TwoTone actions commit selections and undo history through a Session."""

from __future__ import annotations

from dataclasses import replace
from functools import partial

import numpy as np
import pytest
from zcu_tools.analysis.fluxdep.line_state import FluxPickInputs
from zcu_tools.analysis.fluxdep.stroke import (
    BrushMode,
    BrushPoint,
    BrushStroke,
    BrushTool,
)
from zcu_tools.analysis.fluxdep.twotone import (
    analyze_twotone_pick,
    project_twotone_pick,
)
from zcu_tools.analysis.fluxdep.twotone_detect import (
    PeakSourceParams,
    TwoToneDetectorParams,
    TwoToneInputs,
    default_twotone_params,
    detect_twotone,
)
from zcu_tools.gui.app.fluxdep.twotone import TwoTonePickPlugin
from zcu_tools.gui.expected_error import InvalidInputError
from zcu_tools.gui.session.adapters.manual_owner_scheduler import ManualOwnerScheduler


def test_open_and_finish_returns_the_same_points_as_direct_detection(
    twotone_inputs: TwoToneInputs,
) -> None:
    expected_devs, expected_freqs = detect_twotone(twotone_inputs).points
    plugin = TwoTonePickPlugin(twotone_inputs)
    session = plugin.open(ManualOwnerScheduler())

    assert session.snapshot().mode == "erase"
    assert session.snapshot().mask.all()
    assert not session.can_undo()
    actual = plugin.finish(session)

    assert expected_freqs.size > 0
    np.testing.assert_array_equal(actual.dev_values, expected_devs)
    np.testing.assert_array_equal(actual.freqs, expected_freqs)


def test_plugin_seeds_spectrum_defaults_unless_settings_are_supplied(
    twotone_inputs: TwoToneInputs,
) -> None:
    expected = default_twotone_params(twotone_inputs)
    custom = TwoToneDetectorParams(source1=PeakSourceParams(nfa=2.0))
    scheduler = ManualOwnerScheduler()

    plugin = TwoTonePickPlugin(twotone_inputs)
    overridden = TwoTonePickPlugin(twotone_inputs, params=custom)

    assert plugin.open(scheduler).snapshot().params == expected
    assert plugin.default_params == overridden.default_params == expected
    assert overridden.open(scheduler).snapshot().params == custom


def test_plugin_opens_and_finishes_a_small_spectrum(
    twotone_inputs: TwoToneInputs,
) -> None:
    base = twotone_inputs.spectrum
    inputs = TwoToneInputs(
        FluxPickInputs(base.signals[:5, :13], base.dev_values[:5], base.freqs[:13])
    )
    plugin = TwoTonePickPlugin(inputs)
    session = plugin.open(ManualOwnerScheduler())

    assert session.snapshot().mask.all()
    view = project_twotone_pick(inputs, session.snapshot())
    result = plugin.finish(session)

    np.testing.assert_array_equal(result.dev_values, view.result.dev_values)
    np.testing.assert_array_equal(result.freqs, view.result.freqs)


@pytest.mark.parametrize("mode", ["select", "erase"])
def test_stroke_commits_once_and_undo_restores_selection(
    twotone_inputs: TwoToneInputs, mode: BrushMode
) -> None:
    plugin = TwoTonePickPlugin(twotone_inputs)
    session = plugin.open(ManualOwnerScheduler())
    if mode == "select":
        plugin.erase_all.execute(session, None)
    before = session.snapshot()
    observed: list[bool] = []
    session.subscribe(lambda: observed.append(True))
    payload = BrushStroke((BrushPoint(-0.8, 4.6), BrushPoint(0.8, 5.0)), 0.03, mode)

    plugin.stroke.execute(session, payload)

    assert len(observed) == 1
    actual = session.snapshot()
    assert actual.mask.any() and not actual.mask.all()
    np.testing.assert_array_equal(session.undo().mask, before.mask)
    if mode == "select":
        assert session.undo().mask.all()
    assert not session.can_undo()


def test_tool_update_preserves_undo_snapshot(twotone_inputs: TwoToneInputs) -> None:
    plugin = TwoTonePickPlugin(twotone_inputs)
    session = plugin.open(ManualOwnerScheduler())
    plugin.set_tool.execute(session, BrushTool(0.004, "erase"))
    assert not session.can_undo()
    plugin.stroke.execute(session, BrushStroke((BrushPoint(0.0, 4.8),), 0.02, "erase"))
    plugin.set_tool.execute(session, BrushTool(width=0.05, mode="select"))
    restored = session.undo()
    assert restored.mask.all()
    assert restored.width == 0.004
    assert restored.mode == "erase"
    assert not session.can_undo()


def test_settings_preserve_erasure_and_are_undoable(
    twotone_inputs: TwoToneInputs,
) -> None:
    plugin = TwoTonePickPlugin(twotone_inputs)
    session = plugin.open(ManualOwnerScheduler())
    initial = detect_twotone(twotone_inputs)
    source1 = initial.source1.points
    midpoint = source1.dev_values.size // 2
    point = BrushPoint(
        float(source1.dev_values[midpoint]), float(source1.freqs[midpoint])
    )
    plugin.stroke.execute(session, BrushStroke((point,), 0.01, "erase"))
    before = session.snapshot()
    params = replace(before.params, source1=PeakSourceParams(nfa=2))
    plugin.set_settings.execute(session, params)

    state = session.snapshot()
    view = project_twotone_pick(twotone_inputs, state)
    assert view.detection.source1.threshold < initial.source1.threshold
    unmasked = view.detection.source1.points
    assert np.any((unmasked.dev_values == point.x) & (unmasked.freqs == point.y))
    np.testing.assert_array_equal(state.mask, before.mask)
    assert view.hidden_points >= 1
    assert not np.any(
        (view.result.dev_values == point.x) & (view.result.freqs == point.y)
    )
    restored = session.undo()
    assert restored.params == before.params
    np.testing.assert_array_equal(restored.mask, before.mask)


def test_invalid_detector_settings_do_not_enter_undo_history(
    twotone_inputs: TwoToneInputs,
) -> None:
    plugin = TwoTonePickPlugin(twotone_inputs)
    session = plugin.open(ManualOwnerScheduler())
    before = session.snapshot()
    params = replace(before.params, source1=PeakSourceParams(nfa=1e12))

    with pytest.raises(InvalidInputError, match="source1 nfa.*test count"):
        plugin.set_settings.execute(session, params)

    assert session.snapshot().params == before.params
    assert not session.can_undo()


def test_erase_and_restore_all_ignore_the_brush_mode_and_undo_separately(
    twotone_inputs: TwoToneInputs,
) -> None:
    plugin = TwoTonePickPlugin(twotone_inputs)
    session = plugin.open(ManualOwnerScheduler())
    original = analyze_twotone_pick(twotone_inputs, session.snapshot())
    assert original.dev_values.size > 0
    plugin.set_tool.execute(session, BrushTool(mode="select"))
    plugin.erase_all.execute(session, None)
    assert analyze_twotone_pick(twotone_inputs, session.snapshot()).dev_values.size == 0
    assert session.undo().mask.all()
    assert not session.can_undo()

    plugin.erase_all.execute(session, None)
    plugin.set_tool.execute(session, BrushTool(mode="erase"))
    plugin.restore_all.execute(session, None)
    selected = analyze_twotone_pick(twotone_inputs, session.snapshot())
    np.testing.assert_array_equal(selected.dev_values, original.dev_values)
    np.testing.assert_array_equal(selected.freqs, original.freqs)
    assert session.snapshot().mode == "erase"

    assert not session.undo().mask.any()
    assert session.undo().mask.all()


def test_brush_tool_accepts_a_wide_radius_and_uses_it_to_erase(
    twotone_inputs: TwoToneInputs,
) -> None:
    plugin = TwoTonePickPlugin(twotone_inputs)
    session = plugin.open(ManualOwnerScheduler())
    tool = plugin.set_tool.execute(session, BrushTool(width=1e308))
    erased = plugin.stroke.execute(
        session, BrushStroke((BrushPoint(0.0, 4.8),), tool.width, "erase")
    )
    assert not erased.mask.any()
    assert session.undo().mask.all()


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param(BrushTool(), id="empty-tool-update"),
        pytest.param(BrushTool(width=-1.0), id="negative-width"),
        pytest.param(
            BrushStroke((BrushPoint(float("nan"), 4.8),), 0.0, "erase"),
            id="invalid-vertex",
        ),
    ],
)
def test_invalid_actions_preserve_selection_and_history(
    twotone_inputs: TwoToneInputs, payload: BrushTool | BrushStroke
) -> None:
    plugin = TwoTonePickPlugin(twotone_inputs)
    session = plugin.open(ManualOwnerScheduler())
    plugin.erase_all.execute(session, None)
    attempt = (
        partial(plugin.set_tool.execute, session, payload)
        if isinstance(payload, BrushTool)
        else partial(plugin.stroke.execute, session, payload)
    )
    with pytest.raises(InvalidInputError):
        attempt()
    assert not session.snapshot().mask.any()
    assert session.undo().mask.all()
    assert not session.can_undo()
