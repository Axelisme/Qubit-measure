"""TwoTone actions commit selections and undo history through a Session."""

from __future__ import annotations

from functools import partial

import numpy as np
import pytest
from zcu_tools.analysis.fluxdep.processing import (
    cast2real_and_norm,
    spectrum2d_findpoint,
)
from zcu_tools.analysis.fluxdep.stroke import (
    BrushMode,
    BrushPoint,
    BrushStroke,
    BrushTool,
    apply_mask_stroke,
)
from zcu_tools.analysis.fluxdep.twotone import (
    TwoTonePickState,
    TwoToneSettings,
    analyze_twotone_pick,
    project_twotone_pick,
)
from zcu_tools.analysis.fluxdep.twotone_detect import TwoToneInputs
from zcu_tools.gui.app.fluxdep.twotone import TwoTonePickPlugin
from zcu_tools.gui.expected_error import (
    ExpectedErrorCategory,
    FailedPreconditionError,
    InvalidInputError,
)
from zcu_tools.gui.session.adapters.manual_owner_scheduler import ManualOwnerScheduler


def assert_same_state(actual: TwoTonePickState, expected: TwoTonePickState) -> None:
    np.testing.assert_array_equal(actual.mask, expected.mask)
    assert (
        actual.threshold,
        actual.sigma,
        actual.smooth_method,
        actual.width,
        actual.mode,
    ) == (
        expected.threshold,
        expected.sigma,
        expected.smooth_method,
        expected.width,
        expected.mode,
    )
    if expected.last_change is None:
        assert actual.last_change is None
    else:
        assert actual.last_change is not None
        np.testing.assert_array_equal(
            actual.last_change.mask, expected.last_change.mask
        )
        assert (
            actual.last_change.threshold,
            actual.last_change.sigma,
            actual.last_change.smooth_method,
            actual.last_change.vertices,
            actual.last_change.width,
        ) == (
            expected.last_change.threshold,
            expected.last_change.sigma,
            expected.last_change.smooth_method,
            expected.last_change.vertices,
            expected.last_change.width,
        )


@pytest.mark.parametrize("mode", ["select", "erase"])
def test_stroke_matches_kernel_and_commits_once(
    twotone_inputs: TwoToneInputs, mode: BrushMode
) -> None:
    plugin = TwoTonePickPlugin(twotone_inputs)
    session = plugin.open(ManualOwnerScheduler())
    if mode == "erase":
        plugin.perform_on_all.execute(session, None)
    vertices = (BrushPoint(-0.8, 4.6), BrushPoint(0.8, 5.0))
    payload = BrushStroke(vertices, 0.03, mode)
    before = session.snapshot()
    expected_mask = before.mask.copy()
    spectrum = twotone_inputs.spectrum
    apply_mask_stroke(
        spectrum.dev_values,
        spectrum.freqs,
        expected_mask,
        vertices,
        0.03,
        select=mode == "select",
    )
    observed: list[TwoTonePickState] = []
    session.subscribe(lambda: observed.append(session.snapshot()))
    plugin.stroke.execute(session, payload)
    assert len(observed) == 1
    np.testing.assert_array_equal(session.snapshot().mask, expected_mask)
    assert expected_mask.any()
    assert not expected_mask.all()
    assert_same_state(session.undo(), before)
    with pytest.raises(FailedPreconditionError):
        session.undo()


@pytest.mark.parametrize("tool_before_stroke", [False, True])
def test_tool_update_preserves_undo_snapshot(
    twotone_inputs: TwoToneInputs, tool_before_stroke: bool
) -> None:
    plugin = TwoTonePickPlugin(twotone_inputs)
    session = plugin.open(ManualOwnerScheduler())
    seed = session.snapshot()
    plugin.set_tool.execute(session, BrushTool(0.004, "erase"))
    assert not session.can_undo()
    plugin.stroke.execute(session, BrushStroke((BrushPoint(0.0, 4.8),), 0.02, "erase"))
    if not tool_before_stroke:
        plugin.set_tool.execute(session, BrushTool(width=0.05, mode="select"))
    restored = session.undo()
    np.testing.assert_array_equal(restored.mask, seed.mask)
    assert restored.width == 0.004
    assert restored.mode == "erase"
    assert not session.can_undo()
    if tool_before_stroke:
        assert session.snapshot().width == 0.004


def test_tools_without_history_and_pure_projection_never_create_history(
    twotone_inputs: TwoToneInputs,
) -> None:
    plugin = TwoTonePickPlugin(twotone_inputs)
    session = plugin.open(ManualOwnerScheduler())
    plugin.set_tool.execute(session, BrushTool(width=0.004))
    before = session.snapshot()
    view = project_twotone_pick(twotone_inputs, before)
    assert not session.can_undo()
    assert_same_state(session.snapshot(), before)
    assert view.added_points.shape == (0, 2)
    assert view.removed_points.shape == (0, 2)
    view.state.mask[:] = False
    assert not session.snapshot().mask.any()


@pytest.mark.parametrize(
    "settings",
    [
        TwoToneSettings(threshold=2.0),
        TwoToneSettings(sigma=2.0),
        TwoToneSettings(sigma=0.0, smooth_method="wavelet"),
        TwoToneSettings(sigma=0.001, smooth_method="gaussian"),
        TwoToneSettings(smooth_method="gaussian"),
        TwoToneSettings(threshold=1.5, sigma=0.5, smooth_method="gaussian"),
    ],
)
def test_detector_updates_use_existing_numerical_owner_and_undo(
    twotone_inputs: TwoToneInputs, settings: TwoToneSettings
) -> None:
    plugin = TwoTonePickPlugin(twotone_inputs)
    session = plugin.open(ManualOwnerScheduler())
    plugin.perform_on_all.execute(session, None)
    before = session.snapshot()
    plugin.set_settings.execute(session, settings)
    state = session.snapshot()
    result = analyze_twotone_pick(twotone_inputs, state)
    spectrum = twotone_inputs.spectrum
    expected_real = cast2real_and_norm(
        spectrum.signals, sigma=state.sigma, smooth_method=state.smooth_method
    )
    devs, freqs = spectrum2d_findpoint(
        spectrum.dev_values,
        spectrum.freqs,
        expected_real,
        state.threshold,
        weight=state.mask,
    )
    order = np.argsort(devs)
    np.testing.assert_allclose(result.real_signals, expected_real)
    np.testing.assert_array_equal(result.dev_values, devs[order])
    np.testing.assert_array_equal(result.freqs, freqs[order])
    assert_same_state(session.undo(), before)


def test_fill_clear_and_positional_changes_are_not_net_counts(
    twotone_inputs: TwoToneInputs,
) -> None:
    plugin = TwoTonePickPlugin(twotone_inputs)
    session = plugin.open(ManualOwnerScheduler())
    plugin.perform_on_all.execute(session, None)
    original = analyze_twotone_pick(twotone_inputs, session.snapshot())
    assert original.dev_values.size > 0
    plugin.clear.execute(session, None)
    view = project_twotone_pick(twotone_inputs, session.snapshot())
    assert view.result.dev_values.size == 0
    assert view.mask_removed == session.snapshot().mask.size
    assert view.removed_points.shape == (original.dev_values.size, 2)
    plugin.set_tool.execute(session, BrushTool(mode="select"))
    plugin.perform_on_all.execute(session, None)
    selected = project_twotone_pick(twotone_inputs, session.snapshot())
    assert selected.mask_added == session.snapshot().mask.size
    assert selected.added_points.shape == (original.dev_values.size, 2)
    np.testing.assert_array_equal(selected.result.dev_values, original.dev_values)
    np.testing.assert_array_equal(selected.result.freqs, original.freqs)
    plugin.set_tool.execute(session, BrushTool(mode="erase"))
    plugin.perform_on_all.execute(session, None)
    assert not session.snapshot().mask.any()
    session.undo()
    assert session.snapshot().mask.all()


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param(TwoToneSettings(), id="empty-settings-update"),
        pytest.param(TwoToneSettings(threshold=0.0), id="threshold-below-range"),
        pytest.param(TwoToneSettings(threshold=21.0), id="threshold-above-range"),
        pytest.param(TwoToneSettings(threshold=float("nan")), id="nan-threshold"),
        pytest.param(TwoToneSettings(threshold=float("inf")), id="infinite-threshold"),
        pytest.param(TwoToneSettings(sigma=-1.0), id="negative-sigma"),
        pytest.param(TwoToneSettings(sigma=6.0), id="sigma-above-range"),
        pytest.param(
            TwoToneSettings(sigma=0.0, smooth_method="gaussian"),
            id="gaussian-zero-sigma",
        ),
        pytest.param(
            TwoToneSettings(sigma=1e-300, smooth_method="gaussian"),
            id="gaussian-sigma-below-range",
        ),
        pytest.param(BrushTool(), id="empty-tool-update"),
        pytest.param(BrushTool(width=-1.0), id="negative-width"),
        pytest.param(BrushTool(width=0.2), id="width-above-range"),
        pytest.param(
            BrushStroke((BrushPoint(-1.0, 4.8), BrushPoint(1.0, 4.8)), 1e-9, "erase"),
            id="stroke-exceeds-sample-budget",
        ),
        pytest.param(
            BrushStroke((BrushPoint(-1.0, 4.8), BrushPoint(1.0, 4.8)), 0.0, "erase"),
            id="moving-zero-width-stroke",
        ),
    ],
)
def test_invalid_actions_preserve_full_state_and_history(
    twotone_inputs: TwoToneInputs, payload: TwoToneSettings | BrushTool | BrushStroke
) -> None:
    plugin = TwoTonePickPlugin(twotone_inputs)
    session = plugin.open(ManualOwnerScheduler())
    seed = session.snapshot()
    plugin.clear.execute(session, None)
    before = session.snapshot()
    if isinstance(payload, TwoToneSettings):
        apply_edit = partial(plugin.set_settings.execute, session, payload)
    elif isinstance(payload, BrushTool):
        apply_edit = partial(plugin.set_tool.execute, session, payload)
    else:
        apply_edit = partial(plugin.stroke.execute, session, payload)
    with pytest.raises(InvalidInputError) as error:
        apply_edit()
    assert error.value.category is ExpectedErrorCategory.INVALID_INPUT
    assert_same_state(session.snapshot(), before)
    assert_same_state(session.undo(), seed)


@pytest.mark.parametrize(
    "value", [True, float("nan"), float("inf"), -1.0, 21.0, 10**100, 10**1000]
)
def test_typed_detector_action_rejects_without_commit(
    twotone_inputs: TwoToneInputs, value: float
) -> None:
    plugin = TwoTonePickPlugin(twotone_inputs)
    session = plugin.open(ManualOwnerScheduler())
    before = session.snapshot()
    with pytest.raises(InvalidInputError):
        plugin.set_settings.execute(session, TwoToneSettings(threshold=value))
    assert_same_state(session.snapshot(), before)
    assert not session.can_undo()
