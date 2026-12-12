"""Captured TwoTone data and detached numerical result contracts."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from zcu_tools.analysis.fluxdep.line_state import FluxPickInputs
from zcu_tools.analysis.fluxdep.stroke import BrushPoint, BrushStroke
from zcu_tools.analysis.fluxdep.twotone import (
    analyze_twotone_pick,
    fill_twotone_state,
    make_twotone_state,
    project_twotone_pick,
    stroke_twotone_state,
)
from zcu_tools.analysis.fluxdep.twotone_detect import (
    MergeParams,
    TwoToneDetectorParams,
    TwoToneInputs,
    detect_twotone,
)


def _make_spectrum(*centers: int) -> FluxPickInputs:
    rng = np.random.default_rng(42)
    bins = np.arange(241, dtype=np.float64)
    devs = np.linspace(0.2, -0.2, 12)
    freqs = 4.0 + 0.001 * bins
    signals = rng.normal(size=(12, 241)) + 1j * rng.normal(size=(12, 241))
    for center in centers:
        signals += (12.0 + 8.0j) * np.exp(-0.5 * ((bins - center) / 1.5) ** 2)
    return FluxPickInputs(signals, devs, freqs)


@pytest.fixture
def spectrum() -> FluxPickInputs:
    return _make_spectrum(60, 180)


def test_full_seed_returns_the_same_sorted_points_as_the_detector() -> None:
    inputs = TwoToneInputs(_make_spectrum(120))
    expected_devs, expected_freqs = detect_twotone(inputs).points

    actual = analyze_twotone_pick(inputs, make_twotone_state(inputs))

    assert expected_freqs.size > 0
    np.testing.assert_array_equal(actual.dev_values, expected_devs)
    np.testing.assert_array_equal(actual.freqs, expected_freqs)


def test_inputs_capture_readonly_finite_matching_spectrum(
    spectrum: FluxPickInputs,
) -> None:
    signals, devs, freqs = (
        spectrum.signals.copy(),
        spectrum.dev_values.copy(),
        spectrum.freqs.copy(),
    )
    inputs = TwoToneInputs(FluxPickInputs(signals, devs, freqs))
    state = make_twotone_state(inputs)
    expected = analyze_twotone_pick(inputs, state)
    signals[:] = 0
    devs[:] = 99
    freqs[:] = 99
    actual = analyze_twotone_pick(inputs, state)
    np.testing.assert_array_equal(actual.dev_values, expected.dev_values)
    np.testing.assert_array_equal(actual.freqs, expected.freqs)
    assert actual.dev_values.size > 0
    assert not inputs.spectrum.signals.flags.writeable
    assert not inputs.spectrum.dev_values.flags.writeable
    assert not inputs.spectrum.freqs.flags.writeable
    state.mask[:] = False
    assert analyze_twotone_pick(inputs, state).dev_values.size == 0
    assert make_twotone_state(inputs).mask.all()


@pytest.mark.parametrize("invalid", ["shape", "nan", "inf"])
def test_inputs_reject_invalid_raw_data(invalid: str) -> None:
    devs = np.linspace(-1.0, 1.0, 8)
    freqs = np.linspace(4.0, 6.0, 40)
    signals = np.ones((devs.size, freqs.size), dtype=np.complex128)
    if invalid == "shape":
        signals = signals[:, :-1]
    else:
        signals[0, 0] = float(invalid)
    with pytest.raises(ValueError, match="signals"):
        TwoToneInputs(FluxPickInputs(signals, devs, freqs))


def test_projection_reports_added_and_removed_positions(
    spectrum: FluxPickInputs,
) -> None:
    inputs = TwoToneInputs(spectrum)
    seed = make_twotone_state(inputs)
    before_mask = np.tile(spectrum.freqs < 4.12, (spectrum.dev_values.size, 1))
    after_mask = ~before_mask
    before, after = replace(seed, mask=before_mask), replace(seed, mask=after_mask)

    view = project_twotone_pick(inputs, after, previous=before)

    assert view.added_points.shape[0] >= spectrum.dev_values.size
    assert view.removed_points.shape[0] >= spectrum.dev_values.size
    assert np.all(view.added_points[:, 1] >= 4.12)
    assert np.all(view.removed_points[:, 1] < 4.12)
    assert view.mask_added == after_mask.sum()
    assert view.mask_removed == before_mask.sum()
    assert view.erased_cells == before_mask.sum()
    assert view.hidden_points == view.removed_points.shape[0]
    np.testing.assert_array_equal(after.mask, after_mask)


def test_explicit_previous_snapshot_projects_inverse_undo_change(
    spectrum: FluxPickInputs,
) -> None:
    inputs = TwoToneInputs(spectrum)
    restored = make_twotone_state(inputs)
    cleared = fill_twotone_state(inputs, restored, select=False)
    view = project_twotone_pick(inputs, restored, previous=cleared)
    assert view.state.last_change is None
    assert view.result.dev_values.size > 0
    assert view.added_points.shape[0] == view.result.dev_values.size
    assert view.removed_points.shape == (0, 2)
    assert view.mask_added == restored.mask.size
    assert view.mask_removed == 0
    assert view.stroke_vertices == ()


def test_erasing_a_winner_does_not_revive_a_merged_out_source2_point() -> None:
    rng = np.random.default_rng(42)
    bins = np.arange(241, dtype=np.float64)
    devs, freqs = np.arange(32, dtype=np.float64), 4 + bins / 1000
    signals = rng.normal(size=(32, 241)) + 1j * rng.normal(size=(32, 241))
    # A weak coherent line passes near a stronger line on the first eight traces.
    signals += 2.45 * (0.8 + 0.6j) * np.exp(-0.5 * ((bins - 120) / 2.0) ** 2)
    signals[:8] += (14 + 10j) * np.exp(-0.5 * ((bins - 95) / 1.5) ** 2)
    inputs = TwoToneInputs(FluxPickInputs(signals, devs, freqs))
    loose = TwoToneDetectorParams(merge=MergeParams(min_spacing_mhz=0, extent_traces=0))
    strict = replace(loose, merge=replace(loose.merge, min_spacing_mhz=35))
    initial = detect_twotone(inputs, strict)

    trace = 2
    winners = initial.source1.points
    (winner,) = winners.freq_index[
        (winners.trace == trace) & (abs(winners.freq_index - 95) <= 2)
    ]
    loose_source2 = detect_twotone(inputs, loose).source2.points
    (blocked,) = loose_source2.freq_index[
        (loose_source2.trace == trace) & (abs(loose_source2.freq_index - 120) <= 2)
    ]
    strict_source2 = initial.source2.points
    assert not np.any(
        (strict_source2.trace == trace) & (strict_source2.freq_index == blocked)
    )

    seed = make_twotone_state(inputs, strict)
    erased = stroke_twotone_state(
        inputs,
        seed,
        BrushStroke(
            (BrushPoint(float(devs[trace]), float(freqs[winner])),), 0.001, "erase"
        ),
    )
    assert not erased.mask[trace, winner] and erased.mask[trace, blocked]

    view = project_twotone_pick(inputs, erased)

    before_devs, before_freqs = initial.points
    keep = (before_devs != devs[trace]) | (before_freqs != freqs[winner])
    np.testing.assert_array_equal(view.result.dev_values, before_devs[keep])
    np.testing.assert_array_equal(view.result.freqs, before_freqs[keep])
    assert view.hidden_points == 1
