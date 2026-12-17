"""Observable region editing and kept-point projection on the current grids."""

from dataclasses import replace

import numpy as np
import pytest
from zcu_tools.analysis.fluxdep.cross_selection import (
    CrossSelectionBackground,
    CrossSelectionInputs,
    CrossSelectionSpectrum,
    analyze_cross_selection,
    fill_cross_selection_state,
    make_cross_selection_state,
    select_points,
    stroke_cross_selection_state,
)
from zcu_tools.analysis.fluxdep.models import NativePoints
from zcu_tools.analysis.fluxdep.stroke import (
    BrushPoint,
    BrushStroke,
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
    gesture = BrushStroke(
        (BrushPoint(1.9, 5.0), BrushPoint(2.1, 5.0)), (0.001, 0.001), "erase"
    )
    erased = stroke_cross_selection_state(moved, seed, gesture, ("scan",))

    # The middle cell is at (2 Φ0, 5 GHz) only after realignment.
    # Its off-grid point is hidden, independent of the alignment used for lookup.
    (kept,) = select_points(first, erased.regions)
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


def test_calibrated_brush_edits_only_named_spectrum(inputs):
    seed = make_cross_selection_state(inputs)
    stroke = BrushStroke((BrushPoint(0.5, 4.5),), (0.1, 0.6), "erase")
    edited = stroke_cross_selection_state(inputs, seed, stroke, ("b",))

    a, b = select_points(inputs, edited.regions)
    np.testing.assert_array_equal(a, [True, True, True])
    np.testing.assert_array_equal(b, [True, False])
    np.testing.assert_array_equal(edited.regions["b"][:, 0], [True, False, True])
    with pytest.raises(ValueError, match="unknown"):
        stroke_cross_selection_state(inputs, seed, stroke, ("b", "missing"))
    assert not seed.regions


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


def test_seed_detaches_the_grid_mask_and_leaves_missing_spectra_selected(inputs):
    mask = np.ones((3, 3), dtype=np.bool_)
    mask[1, 1] = False
    seed = make_cross_selection_state(inputs, regions={"a": mask})
    mask[:] = False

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
        select_points(inputs, {"a": mask})


def test_fill_can_restore_the_full_grids(inputs):
    seed = make_cross_selection_state(inputs)
    cleared = fill_cross_selection_state(inputs, seed, ("a", "b"), select=False)
    assert not analyze_cross_selection(inputs, cleared).point_mask.any()
    restored = fill_cross_selection_state(inputs, cleared, ("a", "b"), select=True)
    assert analyze_cross_selection(inputs, restored).point_mask.all()
    assert all(region.all() for region in restored.regions.values())


def test_fill_leaves_other_spectra_unchanged(inputs):
    seed = make_cross_selection_state(inputs)
    cleared = fill_cross_selection_state(inputs, seed, ("a",), select=False)
    a, b = select_points(inputs, cleared.regions)
    assert not a.any()
    assert b.all()
    with pytest.raises(ValueError, match="unknown"):
        fill_cross_selection_state(inputs, cleared, ("a", "missing"), select=True)
    assert not cleared.regions["a"].any()


@pytest.mark.parametrize("select", [1])
def test_invalid_fill_is_atomic(inputs, select):
    seed = make_cross_selection_state(inputs)
    with pytest.raises(ValueError, match="select"):
        fill_cross_selection_state(inputs, seed, ("a",), select=select)
    assert analyze_cross_selection(inputs, seed).point_mask.all()
