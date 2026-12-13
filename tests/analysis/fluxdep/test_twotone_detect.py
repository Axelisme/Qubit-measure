from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pytest
from numpy.typing import NDArray
from zcu_tools.analysis.fluxdep import twotone_detect
from zcu_tools.analysis.fluxdep.line_state import FluxPickInputs
from zcu_tools.analysis.fluxdep.twotone_detect import (
    MergeParams,
    PeakSourceParams,
    SignalProcessingParams,
    Source2Params,
    TwoToneDetection,
    TwoToneDetectorParams,
    TwoToneInputs,
    detect_twotone,
)


def _spectrum(*line_indices: int) -> FluxPickInputs:
    rng = np.random.default_rng(42)
    dev_values = np.linspace(0.2, -0.2, 12)
    freqs = 4.0 + 0.001 * np.arange(241, dtype=np.float64)
    signals = rng.normal(size=(12, 241)) + 1j * rng.normal(size=(12, 241))
    for index in line_indices:
        signals += (12.0 + 8.0j) * np.exp(-0.5 * ((np.arange(241) - index) / 1.5) ** 2)
    return FluxPickInputs(signals, dev_values, freqs)


def _coherent_spectrum(*centers: int, amplitude: float = 2.7) -> FluxPickInputs:
    rng = np.random.default_rng(42)
    traces = np.arange(32, dtype=np.float64)
    bins = np.arange(241, dtype=np.float64)
    signals = rng.normal(size=(32, 241)) + 1j * rng.normal(size=(32, 241))
    for center in centers:
        profile = np.exp(-0.5 * ((bins - center) / 2.0) ** 2)
        signals += amplitude * (0.8 + 0.6j) * profile
    return FluxPickInputs(signals, traces[::-1], 4.0 + bins / 1000)


@pytest.mark.parametrize(
    ("columns", "step_mhz", "explicit_windows"),
    [(241, 1.0, True), (13, 1.0, True), (25, 40.0, False)],
    ids=["ordinary", "short", "coarse-short"],
)
def test_spectrum_defaults_preserve_implicit_detection(
    columns: int, step_mhz: float, explicit_windows: bool
) -> None:
    rng = np.random.default_rng(42)
    traces = np.arange(40, dtype=float)
    bins = np.arange(columns, dtype=float)
    signals = rng.normal(size=(traces.size, columns)) + 1j * rng.normal(
        size=(traces.size, columns)
    )
    signals += (12.0 + 8.0j) * np.exp(-0.5 * ((bins - columns // 2) / 1.5) ** 2)
    inputs = TwoToneInputs(FluxPickInputs(signals, traces, 4 + bins * step_mhz / 1000))
    implicit = detect_twotone(inputs)

    params = twotone_detect.default_twotone_params(inputs)
    explicit = detect_twotone(inputs, params)

    if explicit_windows:
        assert params.signal.sg_window_mhz == pytest.approx(5 * step_mhz)
        assert params.signal.median_window_mhz is not None
    else:
        assert params.signal == SignalProcessingParams()
    assert params.source2.max_slope_mhz_per_trace is not None
    assert params.source2.smoothing_sigma_mhz == pytest.approx(2 * step_mhz)
    np.testing.assert_array_equal(explicit.source2_signal, implicit.source2_signal)
    assert params.source1.prominence is params.source2.peaks.prominence is None
    assert explicit.sg_window_points == implicit.sg_window_points
    assert explicit.median_window_points == implicit.median_window_points
    assert explicit.max_slope_points == implicit.max_slope_points
    np.testing.assert_array_equal(explicit.points, implicit.points)
    for actual, expected in (
        (explicit.source1, implicit.source1),
        (explicit.source2, implicit.source2),
    ):
        np.testing.assert_array_equal(actual.points.trace, expected.points.trace)
        np.testing.assert_array_equal(
            actual.points.freq_index, expected.points.freq_index
        )
        np.testing.assert_equal(actual.threshold, expected.threshold)
        np.testing.assert_equal(actual.prominence, expected.prominence)
        np.testing.assert_equal(actual.noise_level, expected.noise_level)


@pytest.mark.parametrize("source", [1, 2])
def test_white_noise_pick_counts_track_the_false_alarm_budget(source: int) -> None:
    rng = np.random.default_rng(42)
    rows, cols = 64, 401
    signals = rng.normal(size=(rows, cols)) + 1j * rng.normal(size=(rows, cols))
    inputs = TwoToneInputs(
        FluxPickInputs(
            signals, np.arange(rows, dtype=float), 4 + np.arange(cols) / 1000
        )
    )
    strict, relaxed = 10.0, 1000.0
    params = TwoToneDetectorParams(
        source1=PeakSourceParams(nfa=strict),
        source2=Source2Params(peaks=PeakSourceParams(nfa=strict), min_cell_amplitude=0),
    )
    baseline = detect_twotone(inputs, params)

    if source == 1:
        more = detect_twotone(
            inputs, replace(params, source1=PeakSourceParams(nfa=relaxed))
        )
        strict_count, relaxed_count = (
            baseline.source1.points.trace.size,
            more.source1.points.trace.size,
        )
    else:
        peak_params = replace(params.source2.peaks, nfa=relaxed)
        more = detect_twotone(
            inputs, replace(params, source2=replace(params.source2, peaks=peak_params))
        )
        strict_count, relaxed_count = (
            baseline.source2.points.trace.size,
            more.source2.points.trace.size,
        )

    # NFA is a pre-selection noise budget: local maxima, merging and correlated
    # source-2 windows can leave far fewer points than tests crossing the cutoff.
    assert strict_count <= 3 * strict
    assert relaxed / 10 <= relaxed_count <= 3 * relaxed
    assert relaxed_count > 10 * strict_count


def test_source2_finds_a_coherent_line_below_the_source1_threshold() -> None:
    spectrum = _coherent_spectrum(120, amplitude=2.1)
    detection = detect_twotone(TwoToneInputs(spectrum))

    points = detection.source2.points
    on_line = np.abs(points.freq_index - 120) <= 2
    below_source1 = detection.z_magnitude[points.trace, points.freq_index] < (
        detection.source1.threshold
    )
    assert np.count_nonzero(on_line & below_source1) >= 4
    assert 0 < detection.source2.noise_level < detection.source2.threshold
    assert detection.source2.prominence == pytest.approx(
        detection.source2.threshold - detection.source2.noise_level
    )
    score = detection.source2_signal
    edge = detection.edge_points
    assert np.isnan(score[:, :edge]).all() and np.isnan(score[:, -edge:]).all()
    interior = score[:, edge:-edge]
    assert np.isfinite(interior).all()
    assert np.count_nonzero(interior == detection.source2.noise_level) > 0


def test_source2_width_changes_s_and_reused_inputs_match_fresh_detection() -> None:
    spectrum = _coherent_spectrum(120)
    inputs = TwoToneInputs(spectrum)
    defaults = TwoToneDetectorParams()
    wider = replace(defaults, source2=Source2Params(smoothing_sigma_mhz=5.5))

    initial = detect_twotone(inputs, defaults)
    changed = detect_twotone(inputs, wider)
    fresh = detect_twotone(TwoToneInputs(spectrum), wider)

    assert not np.array_equal(
        initial.source2_signal, changed.source2_signal, equal_nan=True
    )
    _assert_matches_fresh(changed, fresh)
    _assert_matches_fresh(detect_twotone(inputs, defaults), initial)


@pytest.mark.parametrize("sigma", [0.0, -1.0, -np.inf, np.inf, np.nan])
def test_validate_rejects_nonpositive_or_nonfinite_source2_width(sigma: float) -> None:
    params = TwoToneDetectorParams(source2=Source2Params(smoothing_sigma_mhz=sigma))

    with pytest.raises(ValueError, match="source2 smoothing_sigma_mhz"):
        twotone_detect.validate_twotone_params(TwoToneInputs(_spectrum()), params)


def test_validate_bounds_source2_kernel_radius_on_searchable_spectrum() -> None:
    spectrum = _spectrum()
    inputs = TwoToneInputs(spectrum)
    count = spectrum.freqs.size
    step = twotone_detect.frequency_step_mhz(inputs)
    near_limit = Source2Params(smoothing_sigma_mhz=(count - 0.5) * step / 3)
    over_limit = Source2Params(smoothing_sigma_mhz=(count + 0.25) * step / 3)

    twotone_detect.validate_twotone_params(
        inputs, TwoToneDetectorParams(source2=near_limit)
    )
    with pytest.raises(
        ValueError, match=rf"smoothing_sigma_mhz.*MHz.*bins.*{count - 1} bins"
    ):
        twotone_detect.validate_twotone_params(
            inputs, TwoToneDetectorParams(source2=over_limit)
        )


def test_source2_scan_and_candidates_are_independent_of_source1_settings() -> None:
    inputs = TwoToneInputs(_coherent_spectrum(120, amplitude=14.0))
    params = TwoToneDetectorParams()
    baseline = detect_twotone(inputs, params)

    for peaks in (
        replace(params.source1, nfa=1e-20),
        replace(params.source1, prominence=100.0),
        replace(params.source1, max_fwhm_mhz=0.5),
    ):
        changed = detect_twotone(inputs, replace(params, source1=peaks))

        assert changed.source1.points.trace.size < baseline.source1.points.trace.size
        np.testing.assert_array_equal(changed.source2_signal, baseline.source2_signal)
        candidates = baseline.source2_candidates
        assert np.any(np.abs(candidates.freq_index - 120) <= 2)
        np.testing.assert_array_equal(
            changed.source2_candidates.trace, candidates.trace
        )
        np.testing.assert_array_equal(
            changed.source2_candidates.freq_index, candidates.freq_index
        )


def test_source2_returns_zero_scores_when_interior_noise_power_is_zero() -> None:
    base = _spectrum()
    spectrum = FluxPickInputs(
        np.full_like(base.signals, 2.75 - 1.3j), base.dev_values, base.freqs
    )

    result = detect_twotone(TwoToneInputs(spectrum))

    np.testing.assert_array_equal(result.source2_signal, 0.0)
    assert result.source2_candidates.trace.size == result.source2.points.trace.size == 0


def test_source2_excludes_neighboring_traces_of_a_too_wide_source1_peak() -> None:
    base = _coherent_spectrum(120)
    signals = base.signals.copy()
    profile = np.exp(-0.5 * ((np.arange(241) - 120) / 5.0) ** 2)
    signals[16] += (17.6 + 13.2j) * profile
    inputs = TwoToneInputs(FluxPickInputs(signals, base.dev_values, base.freqs))
    local = TwoToneDetectorParams(
        source1=PeakSourceParams(max_fwhm_mhz=3.0),
        merge=MergeParams(min_spacing_mhz=0, extent_traces=0),
    )
    spread = replace(local, merge=replace(local.merge, extent_traces=2))

    unexpanded = detect_twotone(inputs, local)
    expanded = detect_twotone(inputs, spread)

    wider = replace(local, source1=replace(local.source1, max_fwhm_mhz=20.0))
    points = detect_twotone(inputs, wider).source1.points
    _assert_near_line(points.freq_index[points.trace == 16], 120)
    points = unexpanded.source1.points
    assert not np.any((points.trace == 16) & (np.abs(points.freq_index - 120) <= 2))
    points = unexpanded.source2.points
    _assert_near_line(points.freq_index[points.trace == 15], 120)
    points = expanded.source2.points
    assert not np.any((points.trace == 15) & (np.abs(points.freq_index - 120) <= 2))
    np.testing.assert_array_equal(unexpanded.source2_signal, expanded.source2_signal)


def test_source2_spacing_keeps_only_the_stronger_of_close_peaks_on_a_trace() -> None:
    inputs = TwoToneInputs(_coherent_spectrum(100, 115))
    loose = TwoToneDetectorParams(
        source1=PeakSourceParams(prominence=100.0),
        merge=MergeParams(min_spacing_mhz=0),
    )
    strict = replace(loose, merge=replace(loose.merge, min_spacing_mhz=20))

    both = detect_twotone(inputs, loose).source2.points
    single = detect_twotone(inputs, strict).source2.points

    trace = 4
    on_trace = both.freq_index[both.trace == trace]
    _assert_near_line(on_trace, 100)
    _assert_near_line(on_trace, 115)
    kept = single.freq_index[single.trace == trace]
    assert not np.any(np.abs(kept - 100) <= 1)
    _assert_near_line(kept, 115)


def _assert_near_line(hits: NDArray[np.int64], expected: int) -> None:
    assert np.any(np.abs(hits - expected) <= 1)


def test_source1_finds_a_known_line_in_native_coordinates() -> None:
    spectrum = _spectrum(120)

    detection = detect_twotone(TwoToneInputs(spectrum))

    points = detection.source1.points
    for trace in range(spectrum.dev_values.size):
        _assert_near_line(points.freq_index[points.trace == trace], 120)
    np.testing.assert_array_equal(points.dev_values, spectrum.dev_values[points.trace])
    np.testing.assert_array_equal(points.freqs, spectrum.freqs[points.freq_index])
    dev_values, freqs = detection.points
    assert np.all(np.diff(dev_values) >= 0)
    expected = sorted(
        zip(
            np.concatenate((points.dev_values, detection.source2.points.dev_values)),
            np.concatenate((points.freqs, detection.source2.points.freqs)),
            strict=True,
        )
    )
    assert sorted(zip(dev_values, freqs, strict=True)) == expected


def test_source1_excludes_both_edges_using_the_actual_sg_window() -> None:
    spectrum = _spectrum(7, 120, 233)
    params = TwoToneDetectorParams(signal=SignalProcessingParams(sg_window_mhz=8.0))

    detection = detect_twotone(TwoToneInputs(spectrum), params)

    hits = detection.source1.points.freq_index
    assert detection.edge_points == detection.sg_window_points == 9
    _assert_near_line(hits, 120)
    assert np.all((hits >= 9) & (hits < 232))


@pytest.mark.parametrize(
    ("params", "message"),
    [
        (TwoToneDetectorParams(source1=PeakSourceParams(nfa=0)), "source1.*2772"),
        (TwoToneDetectorParams(source1=PeakSourceParams(nfa=2773)), "source1.*2772"),
        (
            TwoToneDetectorParams(source1=PeakSourceParams(prominence=-1)),
            "source1.*prominence",
        ),
        (
            TwoToneDetectorParams(source1=PeakSourceParams(max_fwhm_mhz=0)),
            "source1.*max_fwhm_mhz",
        ),
        (
            TwoToneDetectorParams(source2=Source2Params(peaks=PeakSourceParams(nfa=0))),
            "source2.*nfa",
        ),
        (
            TwoToneDetectorParams(
                source2=Source2Params(peaks=PeakSourceParams(prominence=-1))
            ),
            "source2.*prominence",
        ),
        (
            TwoToneDetectorParams(
                source2=Source2Params(peaks=PeakSourceParams(max_fwhm_mhz=0))
            ),
            "source2.*max_fwhm_mhz",
        ),
        (
            TwoToneDetectorParams(merge=MergeParams(min_spacing_mhz=-1)),
            "min_spacing_mhz",
        ),
        (TwoToneDetectorParams(merge=MergeParams(extent_traces=-1)), "extent_traces"),
        (TwoToneDetectorParams(source2=Source2Params(clip=0)), "clip"),
        (
            TwoToneDetectorParams(source2=Source2Params(max_slope_mhz_per_trace=0)),
            "max_slope_mhz_per_trace",
        ),
        (
            TwoToneDetectorParams(source2=Source2Params(min_cell_amplitude=-1)),
            "min_cell_amplitude",
        ),
        (
            TwoToneDetectorParams(signal=SignalProcessingParams(sg_window_mhz=1.0)),
            r"SG 1.*median 51.*at least 3",
        ),
        (
            TwoToneDetectorParams(signal=SignalProcessingParams(median_window_mhz=1.0)),
            r"SG 5.*median 1.*at least 3",
        ),
    ],
)
def test_detector_rejects_parameters_outside_their_ranges(
    params: TwoToneDetectorParams, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        detect_twotone(TwoToneInputs(_spectrum()), params)


def test_source2_nfa_is_bounded_by_distinct_search_windows() -> None:
    rng = np.random.default_rng(42)
    shape = (5, 510)
    signals = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    spectrum = FluxPickInputs(signals, np.arange(5.0), 4.0 + np.arange(510.0) / 1000)
    # Exactly one full five-cell window per center: each trace has 500
    # centers at slope zero and 496 centers at either unit slope.
    count = 5 * (500 + 2 * 496)
    source2 = Source2Params(
        peaks=PeakSourceParams(nfa=count), max_slope_mhz_per_trace=0.5
    )
    params = TwoToneDetectorParams(source2=source2)
    inputs = TwoToneInputs(spectrum)

    detection = detect_twotone(inputs, params)

    assert detection.source2.tests == count
    assert detection.source2.threshold == 0.0
    invalid = replace(source2, peaks=PeakSourceParams(nfa=count + 1))
    with pytest.raises(ValueError, match=rf"source2.*\b{count}\b"):
        detect_twotone(inputs, replace(params, source2=invalid))


def _crop(spectrum: FluxPickInputs, columns: int) -> FluxPickInputs:
    start = (spectrum.freqs.size - columns) // 2
    bins = slice(start, start + columns)
    return FluxPickInputs(
        spectrum.signals[:, bins], spectrum.dev_values, spectrum.freqs[bins]
    )


@pytest.mark.parametrize(
    ("columns", "median"),
    [(2, 1), (5, 1), (10, 5)],
    ids=["sg-and-median-do-not-fit", "median-below-three", "edges-meet"],
)
def test_short_spectrum_with_no_search_cells_has_no_tests_or_points(
    columns: int, median: int
) -> None:
    inputs = TwoToneInputs(_crop(_spectrum(120), columns))
    defaults = twotone_detect.default_twotone_params(inputs)
    twotone_detect.validate_twotone_params(inputs, defaults)
    result = detect_twotone(inputs, defaults)

    assert result.median_window_points == median
    assert result.source1.tests == result.source2.tests == 0
    assert result.points[0].size == result.points[1].size == 0
    assert result.z_magnitude.shape == result.source2_signal.shape == (12, columns)
    assert np.isnan(result.source2_signal).all()


def test_nfa_error_reports_the_exact_maximum_for_a_large_test_count() -> None:
    base = _spectrum()
    spectrum = FluxPickInputs(
        np.tile(base.signals, (4, 1)),
        np.arange(48, dtype=np.float64),
        base.freqs,
    )
    inputs = TwoToneInputs(spectrum)
    count = int(detect_twotone(inputs).source2.tests)
    assert count > 1_000_000
    invalid = Source2Params(peaks=PeakSourceParams(nfa=count + 1))

    with pytest.raises(ValueError, match=rf"source2.*\b{count}\b"):
        detect_twotone(inputs, TwoToneDetectorParams(source2=invalid))


@pytest.mark.parametrize("extent_traces", [True, 1.5])
def test_extent_requires_an_integer_number_of_traces(extent_traces: int) -> None:
    params = TwoToneDetectorParams(merge=MergeParams(extent_traces=extent_traces))
    with pytest.raises(ValueError, match="extent_traces"):
        detect_twotone(TwoToneInputs(_spectrum()), params)


def test_oversized_median_window_shrinks_to_an_odd_count_at_most_half_a_trace() -> None:
    params = TwoToneDetectorParams(
        signal=SignalProcessingParams(median_window_mhz=500.0)
    )
    result = detect_twotone(TwoToneInputs(_spectrum(120)), params)

    assert result.median_window_points == 119  # Largest odd count <= 241 // 2.
    _assert_near_line(result.source1.points.freq_index, 120)


def test_constant_trace_yields_no_points_next_to_a_strong_line() -> None:
    base = _spectrum(120)
    dev_values = np.append(base.dev_values, base.dev_values[-1] + 1.0)
    signals = np.vstack((base.signals, np.full(base.freqs.size, 2.75 - 1.3j)))
    inputs = TwoToneInputs(FluxPickInputs(signals, dev_values, base.freqs))

    result = detect_twotone(inputs)

    without_constant = detect_twotone(TwoToneInputs(base))

    # Source 1 is per trace; adding a silent trace must not change its points.
    points = result.source1.points
    np.testing.assert_array_equal(points.trace, without_constant.source1.points.trace)
    np.testing.assert_array_equal(
        points.freq_index, without_constant.source1.points.freq_index
    )
    for trace in range(base.dev_values.size):
        _assert_near_line(points.freq_index[points.trace == trace], 120)
    assert not np.any(result.source2_candidates.trace == base.dev_values.size)
    assert not np.any(result.points[0] == dev_values[-1])
    assert not result.z_magnitude[-1].any()


def test_real_only_spectrum_still_detects_a_known_line() -> None:
    base = _spectrum(120)
    inputs = TwoToneInputs(
        FluxPickInputs(
            base.signals.real.astype(np.complex128), base.dev_values, base.freqs
        )
    )

    result = detect_twotone(inputs)

    assert np.isfinite(result.z_magnitude).all()
    points = result.source1.points
    for trace in range(base.dev_values.size):
        _assert_near_line(points.freq_index[points.trace == trace], 120)


def _assert_matches_fresh(cached: TwoToneDetection, fresh: TwoToneDetection) -> None:
    assert cached.params == fresh.params
    np.testing.assert_array_equal(cached.z_magnitude, fresh.z_magnitude)
    np.testing.assert_array_equal(cached.source2_signal, fresh.source2_signal)
    for actual, expected in (
        (cached.source1, fresh.source1),
        (cached.source2, fresh.source2),
    ):
        assert actual.threshold == expected.threshold
        assert actual.prominence == expected.prominence
        assert actual.noise_level == expected.noise_level
        assert actual.tests == expected.tests
        np.testing.assert_array_equal(actual.points.trace, expected.points.trace)
        np.testing.assert_array_equal(
            actual.points.freq_index, expected.points.freq_index
        )
    np.testing.assert_array_equal(
        cached.source2_candidates.trace, fresh.source2_candidates.trace
    )
    np.testing.assert_array_equal(
        cached.source2_candidates.freq_index, fresh.source2_candidates.freq_index
    )
    np.testing.assert_array_equal(cached.points, fresh.points)


def test_recalculation_matches_fresh_across_source_and_scan_parameter_changes() -> None:
    spectrum = _coherent_spectrum(100, 115)
    inputs = TwoToneInputs(spectrum)
    base = TwoToneDetectorParams()
    settings = (
        base,
        replace(base, source2=replace(base.source2, peaks=PeakSourceParams(nfa=10))),
        replace(base, merge=MergeParams(min_spacing_mhz=25, extent_traces=4)),
        replace(base, source2=replace(base.source2, min_cell_amplitude=2.0)),
        replace(base, source1=PeakSourceParams(prominence=100)),
        replace(base, signal=SignalProcessingParams(sg_window_mhz=8.0)),
        replace(base, source2=replace(base.source2, max_slope_mhz_per_trace=4)),
        replace(base, source2=replace(base.source2, clip=2.0)),
        base,
    )
    for params in settings:
        _assert_matches_fresh(
            detect_twotone(inputs, params),
            detect_twotone(TwoToneInputs(spectrum), params),
        )


def test_concurrent_parameter_changes_match_fresh_detections() -> None:
    spectrum = _spectrum(120)
    inputs = TwoToneInputs(spectrum)
    params = TwoToneDetectorParams()
    stringent = replace(params, source1=PeakSourceParams(prominence=100.0))
    requested = [params, stringent, params, stringent]
    expected = [
        detect_twotone(TwoToneInputs(spectrum), setting) for setting in requested
    ]

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [
            pool.submit(detect_twotone, inputs, setting) for setting in requested
        ]
        actual = [future.result() for future in futures]

    assert expected[0].source1.points.trace.size > 0
    assert expected[1].source1.points.trace.size == 0
    for run, fresh in zip(actual, expected, strict=True):
        _assert_matches_fresh(run, fresh)
