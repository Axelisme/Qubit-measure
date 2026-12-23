"""TwoTone actions commit selections and undo history through a Session."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from zcu_tools.analysis.fluxdep.line_state import FluxPickInputs
from zcu_tools.analysis.fluxdep.stroke import (
    BrushMode,
    BrushPoint,
    BrushStroke,
)
from zcu_tools.analysis.fluxdep.twotone import (
    analyze_twotone_pick,
    project_twotone_pick,
)
from zcu_tools.analysis.fluxdep.twotone.detect import (
    PeakSourceParams,
    TwoToneDetectorParams,
    TwoToneInputs,
    default_twotone_params,
    detect_twotone,
)
from zcu_tools.gui.app.fluxdep.twotone import TwoTonePickPlugin
from zcu_tools.gui.expected_error import InvalidInputError
from zcu_tools.gui.session.adapters.manual_owner_scheduler import ManualOwnerScheduler


def test_plugin_result_has_the_same_points_as_direct_detection(
    twotone_inputs: TwoToneInputs,
) -> None:
    expected_devs, expected_freqs = detect_twotone(twotone_inputs).points
    plugin = TwoTonePickPlugin(twotone_inputs)
    session = plugin.open(ManualOwnerScheduler())

    assert session.snapshot().mask.all()
    assert not session.can_undo()
    actual = plugin.build_result(session.snapshot())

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


def test_plugin_result_matches_the_view_of_a_small_spectrum(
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
    result = plugin.build_result(session.snapshot())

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
    payload = BrushStroke(
        (BrushPoint(-0.8, 4.6), BrushPoint(0.8, 5.0)), (0.06, 0.03), mode
    )

    plugin.stroke.execute(session, payload)

    assert len(observed) == 1
    actual = session.snapshot()
    assert actual.mask.any() and not actual.mask.all()
    np.testing.assert_array_equal(session.undo().mask, before.mask)
    if mode == "select":
        assert session.undo().mask.all()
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
    plugin.stroke.execute(session, BrushStroke((point,), (0.02, 0.01), "erase"))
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


def test_erase_and_restore_all_undo_separately(
    twotone_inputs: TwoToneInputs,
) -> None:
    plugin = TwoTonePickPlugin(twotone_inputs)
    session = plugin.open(ManualOwnerScheduler())
    original = analyze_twotone_pick(twotone_inputs, session.snapshot())
    assert original.dev_values.size > 0
    plugin.erase_all.execute(session, None)
    assert analyze_twotone_pick(twotone_inputs, session.snapshot()).dev_values.size == 0
    assert session.undo().mask.all()
    assert not session.can_undo()

    plugin.erase_all.execute(session, None)
    plugin.restore_all.execute(session, None)
    selected = analyze_twotone_pick(twotone_inputs, session.snapshot())
    np.testing.assert_array_equal(selected.dev_values, original.dev_values)
    np.testing.assert_array_equal(selected.freqs, original.freqs)

    assert not session.undo().mask.any()
    assert session.undo().mask.all()


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param(
            BrushStroke((BrushPoint(0.0, 4.8),), (-1.0, 0.1), "erase"),
            id="negative-radius",
        ),
        pytest.param(
            BrushStroke((BrushPoint(float("nan"), 4.8),), (0.05, 0.05), "erase"),
            id="invalid-vertex",
        ),
    ],
)
def test_invalid_strokes_preserve_selection_and_history(
    twotone_inputs: TwoToneInputs, payload: BrushStroke
) -> None:
    plugin = TwoTonePickPlugin(twotone_inputs)
    session = plugin.open(ManualOwnerScheduler())
    plugin.erase_all.execute(session, None)
    with pytest.raises(InvalidInputError):
        plugin.stroke.execute(session, payload)
    assert not session.snapshot().mask.any()
    assert session.undo().mask.all()
    assert not session.can_undo()
