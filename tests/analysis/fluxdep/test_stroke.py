"""Polyline selection behavior observed through the analysis kernel facade."""

from __future__ import annotations

import numpy as np
import pytest
from zcu_tools.analysis.fluxdep import (
    BrushPoint,
    points_in_normalized_brush,
    points_in_normalized_stroke,
    toggle_near_mask,
)
from zcu_tools.analysis.fluxdep.stroke import BrushMode, BrushStroke, apply_grid_stroke


def test_grid_stroke_uses_axis_radii_not_sample_spans() -> None:
    xs = np.array([-3.0, -1.0, 0.0, 1.0, 3.0])
    ys = np.array([3.0, 4.75, 5.0, 5.25, 7.0])
    mask = np.zeros((5, 5), dtype=bool)
    apply_grid_stroke(
        xs, ys, mask, BrushStroke((BrushPoint(0, 5),), (1.0, 0.25), "select")
    )
    assert np.argwhere(mask).tolist() == [[1, 2], [2, 1], [2, 2], [2, 3], [3, 2]]


@pytest.mark.parametrize("select", [True, False])
def test_single_vertex_matches_existing_mask_brush(select: bool) -> None:
    xs = np.linspace(-5.0, 5.0, 41)
    ys = np.linspace(4.0, 5.0, 31)
    actual = np.full((xs.size, ys.size), not select, dtype=bool)
    expected = actual.copy()
    before_xs, before_ys = xs.copy(), ys.copy()
    mode: BrushMode = "select" if select else "erase"
    apply_grid_stroke(
        xs, ys, actual, BrushStroke((BrushPoint(0, 4.5),), (2.0, 0.2), mode)
    )
    toggle_near_mask(xs, ys, expected, 0, 4.5, 0.2, select=select)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(xs, before_xs)
    np.testing.assert_array_equal(ys, before_ys)


def test_single_vertex_matches_existing_point_brush_without_mutation() -> None:
    xs = np.array([-1.0, 0.0, 1.0])
    ys = np.array([4.5, 4.5, 4.5])
    before_xs, before_ys = xs.copy(), ys.copy()
    actual = points_in_normalized_stroke(
        xs,
        ys,
        stroke=[BrushPoint(0, 4.5)],
        width=0.2,
        x_bound=(-5, 5),
        y_bound=(4, 5),
    )
    expected = points_in_normalized_brush(
        xs,
        ys,
        x=0,
        y=4.5,
        width=0.2,
        x_bound=(-5, 5),
        y_bound=(4, 5),
    )
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(xs, before_xs)
    np.testing.assert_array_equal(ys, before_ys)


def test_segment_fills_middle_and_erase_removes_same_region() -> None:
    xs = np.linspace(0, 10, 101)
    ys = np.linspace(4, 5, 101)
    mask = np.zeros((101, 101), dtype=bool)
    stroke = [BrushPoint(2, 4.5), BrushPoint(8, 4.5)]
    apply_grid_stroke(xs, ys, mask, BrushStroke(tuple(stroke), (0.2, 0.02), "select"))
    assert mask[20:81, 50].all()
    assert not mask[50, 80]
    assert not mask[0, 50]
    apply_grid_stroke(xs, ys, mask, BrushStroke(tuple(stroke), (0.2, 0.02), "erase"))
    assert not mask.any()


def test_turn_and_duplicate_vertex_cover_both_segments() -> None:
    xs = np.array([2.0, 5.0, 8.0, 8.0, 5.0])
    ys = np.array([4.2, 4.2, 4.5, 4.8, 4.5])
    stroke = [
        BrushPoint(2, 4.2),
        BrushPoint(8, 4.2),
        BrushPoint(8, 4.2),
        BrushPoint(8, 4.8),
    ]
    mask = points_in_normalized_stroke(
        xs,
        ys,
        stroke=stroke,
        width=0.05,
        x_bound=(0, 10),
        y_bound=(4, 5),
    )
    np.testing.assert_array_equal(mask, [True, True, True, True, False])
    reverse = points_in_normalized_stroke(
        xs,
        ys,
        stroke=list(reversed(stroke)),
        width=0.05,
        x_bound=(10, 0),
        y_bound=(5, 4),
    )
    np.testing.assert_array_equal(reverse, mask)


def test_outside_vertices_can_cross_the_supplied_grid() -> None:
    xs = np.linspace(0, 1, 21)
    ys = np.linspace(0, 1, 21)
    mask = np.zeros((21, 21), dtype=bool)
    stroke = BrushStroke(
        (BrushPoint(-1, 0.5), BrushPoint(2, 0.5)), (0.1, 0.1), "select"
    )
    apply_grid_stroke(xs, ys, mask, stroke)
    assert mask[:, 10].all()
    assert not mask[:, 0].any()


@pytest.mark.parametrize(
    "radius", [(0.0, 0.1), (0.1, -0.1), (float("nan"), 0.1), (0.1, float("inf"))]
)
def test_invalid_radius_rejected_before_mutation(radius: tuple[float, float]) -> None:
    xs = np.linspace(0, 1, 5)
    mask = np.zeros((5, 5), dtype=bool)
    with pytest.raises(ValueError, match="radius"):
        apply_grid_stroke(
            xs, xs, mask, BrushStroke((BrushPoint(0.5, 0.5),), radius, "select")
        )
    assert not mask.any()


@pytest.mark.parametrize(
    "stroke",
    [
        [],
        [BrushPoint(0.5, 0.5), BrushPoint(float("nan"), 0.5)],
        [BrushPoint(float("inf"), 0.5)],
    ],
)
def test_invalid_stroke_rejected_before_mutation(stroke: list[BrushPoint]) -> None:
    xs = np.linspace(0, 1, 5)
    mask = np.zeros((5, 5), dtype=bool)
    with pytest.raises(ValueError, match="stroke"):
        apply_grid_stroke(
            xs, xs, mask, BrushStroke(tuple(stroke), (0.1, 0.1), "select")
        )
    assert not mask.any()


@pytest.mark.parametrize("width", [0.0, 1e-8])
def test_thin_long_stroke_covers_the_full_segment_in_grid_and_cloud(
    width: float,
) -> None:
    xs = np.array([0.0, 0.375, 0.75, 1.0])
    ys = np.array([0.0, 0.5, 1.0])
    stroke = [BrushPoint(-2, 0.5), BrushPoint(0.75, 0.5)]
    expected = np.zeros((xs.size, ys.size), dtype=bool)
    expected[:3, 1] = True
    if width > 0:
        mask = np.ones_like(expected)
        apply_grid_stroke(
            xs, ys, mask, BrushStroke(tuple(stroke), (width, width), "erase")
        )
        np.testing.assert_array_equal(mask, ~expected)

    result = points_in_normalized_stroke(
        np.repeat(xs, ys.size),
        np.tile(ys, xs.size),
        stroke=stroke,
        width=width,
        x_bound=(0, 1),
        y_bound=(0, 1),
    )
    np.testing.assert_array_equal(result, expected.ravel())


def test_clear_membership_agrees_with_dense_circular_sampling() -> None:
    # A coarse observation grid has no points on the capsule boundary.
    xs = np.linspace(0, 10, 11)
    ys = np.linspace(4, 5, 11)
    stroke = [BrushPoint(2, 4.2), BrushPoint(8, 4.6), BrushPoint(8, 4.8)]
    width = 0.087
    expected = np.zeros((xs.size, ys.size), dtype=bool)
    for start, end in zip(stroke, stroke[1:], strict=False):
        for x, y in zip(
            np.linspace(start.x, end.x, 101),
            np.linspace(start.y, end.y, 101),
            strict=True,
        ):
            toggle_near_mask(xs, ys, expected, float(x), float(y), width, select=True)
    assert expected.any() and not expected.all()
    mask = np.zeros_like(expected)
    apply_grid_stroke(xs, ys, mask, BrushStroke(tuple(stroke), (0.87, 0.087), "select"))
    np.testing.assert_array_equal(mask, expected)
    result = points_in_normalized_stroke(
        np.repeat(xs, ys.size),
        np.tile(ys, xs.size),
        stroke=stroke,
        width=width,
        x_bound=(0, 10),
        y_bound=(4, 5),
    )
    np.testing.assert_array_equal(result, expected.ravel())


def test_large_finite_radius_does_not_require_a_finite_square() -> None:
    axis = np.array([0.0, 0.5, 1.0])
    stroke = [BrushPoint(0.5, 0.5)]
    mask = np.zeros((3, 3), dtype=bool)
    apply_grid_stroke(
        axis, axis, mask, BrushStroke(tuple(stroke), (1e308, 1e308), "select")
    )
    assert mask.all()
    result = points_in_normalized_stroke(
        axis, axis, stroke=stroke, width=1e308, x_bound=(0, 1), y_bound=(0, 1)
    )
    assert result.all()


def test_invalid_axes_and_mask_shapes_rejected_before_mutation() -> None:
    xs = np.array([0.0, 1.0])
    mask = np.zeros((2, 2), dtype=bool)
    stroke = BrushStroke((BrushPoint(0, 0),), (0.1, 0.1), "select")
    for bad_axis in (np.array([]), np.array([1.0, 1.0]), np.array([0.0, float("nan")])):
        with pytest.raises(ValueError, match="axis|axes|shape|span|finite|dev_values"):
            apply_grid_stroke(bad_axis, xs, mask, stroke)
        assert not mask.any()
    with pytest.raises(ValueError, match="shape"):
        apply_grid_stroke(xs, xs, np.zeros((2, 3), dtype=bool), stroke)


def test_point_shapes_nonfinite_values_and_bounds_fail_fast() -> None:
    xs = np.array([0.0, 1.0])
    for ys in (np.array([0.0]), np.array([[0.0, 1.0]]), np.array([0.0, float("nan")])):
        with pytest.raises(ValueError, match="shape|1D|finite"):
            points_in_normalized_stroke(
                xs,
                ys,
                stroke=[BrushPoint(0, 0)],
                width=0.1,
                x_bound=(0, 1),
                y_bound=(0, 1),
            )
    for bound in ((0.0, 0.0), (0.0, float("inf"))):
        with pytest.raises(ValueError, match="x_bound"):
            points_in_normalized_stroke(
                xs,
                xs,
                stroke=[BrushPoint(0, 0)],
                width=0.1,
                x_bound=bound,
                y_bound=(0, 1),
            )


def test_nonfinite_normalized_geometry_fails_before_any_mask_mutation() -> None:
    xs = np.linspace(0, 1, 5)
    stroke = [BrushPoint(0, 0), BrushPoint(0.5, 0.5), BrushPoint(1.5e308, 1.5e308)]
    mask = np.zeros((5, 5), dtype=bool)
    with pytest.raises(ValueError, match="finite"):
        apply_grid_stroke(
            xs, xs, mask, BrushStroke(tuple(stroke), (0.1, 0.1), "select")
        )
    assert not mask.any()
    with pytest.raises(ValueError, match="finite"):
        points_in_normalized_stroke(
            xs, xs, stroke=stroke, width=0.1, x_bound=(0, 1), y_bound=(0, 1)
        )


def test_empty_point_cloud_returns_empty_membership_for_valid_request() -> None:
    xs = np.array([], dtype=np.float64)
    result = points_in_normalized_stroke(
        xs,
        xs,
        stroke=[BrushPoint(0, 0)],
        width=0.1,
        x_bound=(0, 1),
        y_bound=(0, 1),
    )
    assert result.dtype == np.bool_
    assert result.shape == (0,)
