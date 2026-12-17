"""Observable region editing and kept-point projection on the current grids."""

from dataclasses import replace

import numpy as np
import pytest
from zcu_tools.analysis.fluxdep.cross_selection import (
    CrossSelectionBackground,
    CrossSelectionChange,
    CrossSelectionInputs,
    CrossSelectionSpectrum,
    analyze_cross_selection,
    fill_cross_selection_state,
    make_cross_selection_state,
    project_cross_selection,
    select_points,
    set_cross_selection_distance,
    set_cross_selection_tool,
    stroke_cross_selection_state,
)
from zcu_tools.analysis.fluxdep.models import NativePoints
from zcu_tools.analysis.fluxdep.stroke import (
    BrushPoint,
    BrushTool,
    NormalizedBrushStroke,
)


def test_stroke_uses_current_alignment_but_keeps_the_region_on_native_cells():
    grid = CrossSelectionSpectrum(
        "scan",
        np.array([0.0, 1.0, 2.0]),
        np.array([7.0, 5.0, 4.0]),
        0.0,
        1.0,
        {"dev_values": np.array([0.9, 1.15, 1.9]), "freqs": np.array([5.1, 6.7, 5.0])},
    )
    first = CrossSelectionInputs((grid,), (), (0.0, 2.0), (4.0, 7.0))
    moved = CrossSelectionInputs(
        (replace(grid, offset=3.0, period=-1.0),), (), (1.0, 3.0), (4.0, 7.0)
    )

    seed = make_cross_selection_state(first)
    gesture = NormalizedBrushStroke(
        (BrushPoint(1.9, 5.0), BrushPoint(2.1, 5.0)), 0.001, "erase"
    )
    erased = stroke_cross_selection_state(moved, seed, gesture)

    # The middle cell is at (2 Φ0, 5 GHz) only after realignment.
    # Its off-grid point is hidden, independent of the alignment used for lookup.
    (kept,) = select_points(first, erased.regions, 0.0)
    np.testing.assert_array_equal(kept, [False, True, True])


@pytest.fixture
def inputs() -> CrossSelectionInputs:
    devs = np.array([0.0, 0.5, 1.0])
    freqs = np.array([4.0, 4.5, 5.0])
    a = CrossSelectionSpectrum(
        "a",
        devs,
        freqs,
        0.0,
        1.0,
        {"dev_values": np.array([0.0, 0.5, 1.0]), "freqs": np.array([4.0, 4.5, 5.0])},
    )
    b = CrossSelectionSpectrum(
        "b",
        devs,
        freqs,
        0.0,
        1.0,
        {"dev_values": np.array([0.01, 0.5]), "freqs": np.array([4.01, 4.5])},
    )
    return CrossSelectionInputs((a, b), (), (0.0, 1.0), (4.0, 5.0))


def test_spectrum_capture_detaches_native_grid_and_points():
    devs, freqs = np.array([1.0, 0.4, 0.0]), np.array([4.0, 4.7, 5.0])
    point_devs = np.array([0.0, 0.4])
    points = NativePoints(dev_values=point_devs, freqs=np.array([4.0, 4.7]))
    spectrum = CrossSelectionSpectrum("source", devs, freqs, 0.5, -2.0, points)
    devs[:] = 8.0
    freqs[:] = 8.0
    point_devs[:] = 8.0
    np.testing.assert_allclose(spectrum.grid_fluxs(), [0.0, 0.3, 0.5])
    np.testing.assert_allclose(spectrum.point_fluxs(), [0.5, 0.3])
    np.testing.assert_array_equal(spectrum.freqs, [4.0, 4.7, 5.0])


@pytest.mark.parametrize(
    "bad",
    [
        np.array([]),
        np.array([[0.0]]),
        np.array([np.nan]),
        np.array([np.inf]),
        np.array([True]),
        np.array([1], dtype=np.int64),
    ],
)
def test_spectrum_rejects_invalid_native_points(bad):
    with pytest.raises(ValueError, match="point"):
        CrossSelectionSpectrum(
            "scan",
            np.array([0.0, 1.0]),
            np.array([4.0, 5.0]),
            0.0,
            1.0,
            {"dev_values": bad, "freqs": bad},
        )


@pytest.mark.parametrize(
    "axis",
    [
        np.array([0.0]),
        np.array([0.0, 0.0]),
        np.array([0.0, 1.0, 0.5]),
        np.array([0.0, np.inf]),
    ],
)
def test_background_rejects_invalid_axes(axis):
    with pytest.raises(ValueError, match="axis|flux|monotone"):
        CrossSelectionBackground(
            "source", axis, np.array([4.0, 5.0]), np.ones((axis.size, 2))
        )


def test_capture_preserves_masked_background_missing_samples():
    real = np.ma.array(np.ones((2, 2)), mask=[[True, False], [False, False]])
    background = CrossSelectionBackground(
        "masked", np.array([0.0, 1.0]), np.array([4.0, 5.0]), real
    )
    real[:] = 8.0
    assert np.isnan(background.real_signals[0, 0])
    assert background.real_signals[1, 1] == 1.0


@pytest.mark.parametrize(
    "real", [np.full((2, 2), np.inf), np.ones((2, 3)), np.ones((2, 2), dtype=int)]
)
def test_background_rejects_invalid_real_matrix(real):
    with pytest.raises(ValueError, match="real_signals"):
        CrossSelectionBackground(
            "bad", np.array([0.0, 1.0]), np.array([4.0, 5.0]), real
        )


@pytest.mark.parametrize(
    "bound", [(0.0, 0.0), (1.0, 0.0), (0.0, np.inf), (False, 1.0), (0.1, 1.0)]
)
def test_capture_rejects_nonpositive_nonfinite_or_non_enclosing_bounds(inputs, bound):
    with pytest.raises(ValueError, match="flux_bound"):
        replace(inputs, flux_bound=bound)


def test_joint_downsampling_preserves_order_and_coincident_point_identity(inputs):
    state = set_cross_selection_distance(
        inputs, make_cross_selection_state(inputs), 0.1
    )
    result = analyze_cross_selection(inputs, state)
    a, b = result.selected
    # Of the two close points (0, 4) and (0.01, 4.01), only one may remain even
    # though they belong to different spectra. The identical fluxes at 0.5
    # remain together under the existing same-flux rule.
    assert bool(a[0]) != bool(b[0])
    np.testing.assert_array_equal(a[1:], [True, True])
    assert b[1]
    np.testing.assert_array_equal(result.fluxs, [0.0, 0.5, 1.0, 0.01, 0.5])


def test_joint_downsampling_keeps_the_same_points_after_reordering(inputs):
    reordered = replace(inputs, spectrums=inputs.spectrums[::-1])
    a, b = select_points(inputs, {}, 0.1)
    moved_b, moved_a = select_points(reordered, {}, 0.1)

    np.testing.assert_array_equal(moved_a, a)
    np.testing.assert_array_equal(moved_b, b)


def test_seed_detaches_the_grid_mask_and_leaves_missing_spectra_selected(inputs):
    mask = np.ones((3, 3), dtype=np.bool_)
    mask[1, 1] = False
    seed = make_cross_selection_state(inputs, regions={"a": mask}, min_distance=0.0)
    mask[:] = False

    assert seed.mode == "erase"
    assert seed.last_change is None
    a, b = analyze_cross_selection(inputs, seed).selected
    np.testing.assert_array_equal(a, [True, False, True])
    np.testing.assert_array_equal(b, [True, True])


@pytest.mark.parametrize(
    "mask",
    [
        np.ones(3, dtype=np.bool_),
        np.ones((3, 2), dtype=np.bool_),
        np.ones((3, 3), dtype=int),
    ],
)
def test_seed_and_projection_reject_invalid_grid_masks(inputs, mask):
    with pytest.raises(ValueError, match="region mask"):
        make_cross_selection_state(inputs, regions={"a": mask})
    with pytest.raises(ValueError, match="region mask"):
        select_points(inputs, {"a": mask}, 0.0)


def test_downsampling_normalizes_different_nonunit_joint_spans():
    spectrum = CrossSelectionSpectrum(
        "a",
        np.array([10.0, 14.0]),
        np.array([20.0, 30.0]),
        0.0,
        1.0,
        {
            "dev_values": np.array([10.0, 10.16, 12.0, 14.0]),
            "freqs": np.array([20.0, 20.3, 25.0, 30.0]),
        },
    )
    captured = CrossSelectionInputs((spectrum,), (), (10.0, 14.0), (20.0, 30.0))
    (kept,) = select_points(captured, {}, 0.1)
    np.testing.assert_array_equal(kept, [True, False, True, True])


def test_brush_scales_by_joint_bounds_not_each_spectrum_grid():
    devs = np.array([12.0, 12.16, 12.24])
    freqs = np.array([25.0, 25.4, 25.6])
    spectrum = CrossSelectionSpectrum(
        "a",
        devs,
        freqs,
        0.0,
        1.0,
        {
            "dev_values": np.array([12.0, 12.16, 12.24, 12.0, 12.0]),
            "freqs": np.array([25.0, 25.0, 25.0, 25.4, 25.6]),
        },
    )
    captured = CrossSelectionInputs((spectrum,), (), (10.0, 14.0), (20.0, 30.0))
    state = stroke_cross_selection_state(
        captured,
        make_cross_selection_state(captured),
        NormalizedBrushStroke((BrushPoint(12.0, 25.0),), 0.05, "erase"),
    )
    (kept,) = analyze_cross_selection(captured, state).selected
    np.testing.assert_array_equal(kept, [False, False, True, False, True])


def test_show_changes_and_undo_preserve_coincident_point_identity(inputs):
    seed = make_cross_selection_state(inputs)
    gesture = NormalizedBrushStroke((BrushPoint(0.5, 4.5),), 0.0, "erase")
    erased = stroke_cross_selection_state(inputs, seed, gesture)
    view = project_cross_selection(inputs, erased)
    np.testing.assert_array_equal(
        view.result.point_mask, [True, False, True, True, False]
    )
    np.testing.assert_array_equal(view.removed_points, [[0.5, 4.5], [0.5, 4.5]])
    assert view.added_points.shape == (0, 2)
    assert view.stroke_vertices == gesture.vertices
    inverse = project_cross_selection(inputs, seed, previous=erased)
    np.testing.assert_array_equal(inverse.added_points, [[0.5, 4.5], [0.5, 4.5]])
    assert inverse.removed_points.shape == (0, 2)


def test_fill_can_restore_the_full_grids(inputs):
    seed = make_cross_selection_state(inputs)
    cleared = fill_cross_selection_state(inputs, seed, select=False)
    assert not analyze_cross_selection(inputs, cleared).point_mask.any()
    restored = fill_cross_selection_state(inputs, cleared, select=True)
    assert analyze_cross_selection(inputs, restored).point_mask.all()
    assert all(region.all() for region in restored.regions.values())


@pytest.mark.parametrize("mode,select", [("unknown", 1)])
def test_invalid_mode_seed_fill_and_before_image_fail_atomically(inputs, mode, select):
    seed = make_cross_selection_state(inputs)
    with pytest.raises(ValueError, match="mode"):
        make_cross_selection_state(inputs, mode=mode)
    with pytest.raises(ValueError, match="select"):
        fill_cross_selection_state(inputs, seed, select=select)
    with pytest.raises(ValueError, match="min_distance"):
        analyze_cross_selection(
            inputs, replace(seed, last_change=CrossSelectionChange({}, True))
        )
    with pytest.raises(ValueError, match="mode"):
        stroke_cross_selection_state(
            inputs, seed, NormalizedBrushStroke((BrushPoint(0.5, 4.5),), 0.05, mode)
        )
    assert analyze_cross_selection(inputs, seed).point_mask.all()


def test_tool_update_keeps_before_image_and_projection_detaches(inputs):
    gesture = NormalizedBrushStroke((BrushPoint(0.5, 4.5),), 0.2, "erase")
    state = stroke_cross_selection_state(
        inputs, make_cross_selection_state(inputs), gesture
    )
    updated = set_cross_selection_tool(inputs, state, BrushTool(0.25, "select"))
    view = project_cross_selection(inputs, updated)
    assert view.stroke_vertices == gesture.vertices
    assert (updated.width, updated.mode) == (0.25, "select")
    view.state.regions["a"][:] = False
    view.result.selected[0][:] = False
    np.testing.assert_array_equal(
        analyze_cross_selection(inputs, updated).selected[0], [True, False, True]
    )


@pytest.mark.parametrize("distance,distinct_fluxs", [(0.25, 3), (1e308, 1)])
def test_distance_above_old_limit_is_used_for_selection_and_projection(
    inputs, distance, distinct_fluxs
):
    seed = make_cross_selection_state(inputs, min_distance=distance)
    view = project_cross_selection(inputs, seed)
    assert view.result.min_distance == distance
    assert np.unique(view.result.fluxs[view.result.point_mask]).size == distinct_fluxs
    reset = set_cross_selection_distance(inputs, seed, 0.0)
    restored = project_cross_selection(inputs, reset)
    assert restored.result.point_mask.all()
    assert restored.added_points.shape[0] == np.count_nonzero(~view.result.point_mask)


@pytest.mark.parametrize("value", [-0.01, np.inf, np.nan, True, 10**400])
def test_invalid_distance_is_atomic(inputs, value):
    state = make_cross_selection_state(inputs)
    with pytest.raises(ValueError, match="min_distance"):
        set_cross_selection_distance(inputs, state, value)
    assert analyze_cross_selection(inputs, state).point_mask.all()
    assert state.last_change is None


@pytest.mark.parametrize(
    "tool", [BrushTool(), BrushTool(-0.01), BrushTool(np.nan), BrushTool(True)]
)
def test_invalid_tool_is_atomic(inputs, tool):
    state = make_cross_selection_state(inputs)
    with pytest.raises(ValueError, match="width|tool"):
        set_cross_selection_tool(inputs, state, tool)
    assert analyze_cross_selection(inputs, state).point_mask.all()


@pytest.mark.parametrize(
    "gesture",
    [
        NormalizedBrushStroke((), 0.05, "erase"),
        NormalizedBrushStroke((BrushPoint(np.nan, 4.0),), 0.05, "erase"),
    ],
)
def test_invalid_gesture_is_atomic(inputs, gesture):
    state = make_cross_selection_state(inputs)
    with pytest.raises(ValueError, match="stroke|vertices|finite"):
        stroke_cross_selection_state(inputs, state, gesture)
    assert analyze_cross_selection(inputs, state).point_mask.all()
    assert state.last_change is None
