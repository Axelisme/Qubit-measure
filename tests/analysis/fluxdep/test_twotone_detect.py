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
    [(241, 1.0, True), (13, 1.0, True), (60, 20.0, False)],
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


def test_small_spectrum_keeps_source1_points_with_sparse_background() -> None:
    base = _spectrum(120)
    spectrum = FluxPickInputs(
        base.signals[:5, 114:127], base.dev_values[:5], base.freqs[114:127]
    )

    result = detect_twotone(TwoToneInputs(spectrum))

    assert result.source1.tests == result.source2.tests == 15
    points = result.source1.points
    _assert_near_line(points.freq_index, 6)
    assert np.all((points.freq_index >= 5) & (points.freq_index < 8))
    assert np.isnan(result.source2.noise_level)
    assert result.source2.points.trace.size == 0


def test_source2_can_estimate_noise_from_fewer_than_400_background_windows() -> None:
    base = _spectrum()
    spectrum = FluxPickInputs(base.signals[:5], base.dev_values[:5], base.freqs)

    result = detect_twotone(TwoToneInputs(spectrum))

    assert 0.0 < result.source2.noise_level < result.source2.threshold
    edge = result.edge_points
    assert np.isfinite(result.source2_signal[:, edge:-edge]).all()


def test_source2_still_estimates_noise_without_any_background_windows() -> None:
    rng = np.random.default_rng(0)
    bins = np.arange(13.0)
    signals = rng.normal(size=(5, 13)) + 1j * rng.normal(size=(5, 13))
    # The line masks the only center trace that can supply a full background window.
    signals[2] += (35.0 + 24j) * np.exp(-0.5 * (bins - 6) ** 2)
    inputs = TwoToneInputs(FluxPickInputs(signals, np.arange(5.0), 4.0 + bins / 1000))
    params = TwoToneDetectorParams(source1=PeakSourceParams(prominence=2.0))

    result = detect_twotone(inputs, params)

    points = result.source1.points
    _assert_near_line(points.freq_index[points.trace == 2], 6)
    assert result.source2.tests == 15
    assert 0 < result.source2.noise_level < result.source2.threshold


@pytest.mark.parametrize("columns", [13, 241])
def test_source2_rejects_a_median_window_too_short_for_the_gaussian_scale(
    columns: int,
) -> None:
    params = TwoToneDetectorParams(
        signal=SignalProcessingParams(sg_window_mhz=8.0, median_window_mhz=3.0)
    )
    inputs = TwoToneInputs(_crop(_spectrum(), columns))
    with pytest.raises(ValueError, match=r"gauss2.*SG 9.*median 3"):
        detect_twotone(inputs, params)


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
    result = detect_twotone(TwoToneInputs(_crop(_spectrum(120), columns)))

    assert result.median_window_points == median
    assert result.source1.tests == result.source2.tests == 0
    assert result.points[0].size == result.points[1].size == 0
    assert result.z_magnitude.shape == result.source2_signal.shape == (12, columns)
    assert np.isnan(result.source2_signal).all()


def test_shrunken_median_without_gauss2_scale_keeps_source1_points() -> None:
    inputs = TwoToneInputs(_crop(_spectrum(120), 9))
    params = TwoToneDetectorParams(signal=SignalProcessingParams(sg_window_mhz=3.0))

    result = detect_twotone(inputs, params)

    assert result.median_window_points == 3
    _assert_near_line(result.source1.points.freq_index, 4)
    assert result.source2.points.trace.size == 0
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

    points = result.source1.points
    for trace in range(base.dev_values.size):
        _assert_near_line(points.freq_index[points.trace == trace], 120)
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
