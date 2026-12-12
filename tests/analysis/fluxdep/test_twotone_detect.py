from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pytest
from numpy.typing import NDArray
from zcu_tools.analysis.fluxdep.line_state import FluxPickInputs
from zcu_tools.analysis.fluxdep.twotone_detect import (
    MergeParams,
    PeakSourceParams,
    SignalProcessingParams,
    Source2Params,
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
    assert len(freqs) == len(points.freqs)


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
            "SG.*at least 3",
        ),
        (
            TwoToneDetectorParams(signal=SignalProcessingParams(median_window_mhz=1.0)),
            "median.*at least 3",
        ),
    ],
)
def test_detector_rejects_parameters_outside_their_ranges(
    params: TwoToneDetectorParams, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        detect_twotone(TwoToneInputs(_spectrum()), params)


def test_source2_nfa_is_bounded_by_distinct_search_windows() -> None:
    spectrum = _spectrum()
    crop = FluxPickInputs(
        spectrum.signals[:5, :13], spectrum.dev_values[:5], spectrum.freqs[:13]
    )
    # Three interior columns. Each has exactly one five-cell window at every
    # trace on the zero slope, and none on either nonzero slope.
    source2 = Source2Params(peaks=PeakSourceParams(nfa=15), max_slope_mhz_per_trace=0.5)
    inputs = TwoToneInputs(crop)

    detection = detect_twotone(inputs, TwoToneDetectorParams(source2=source2))

    assert detection.source2.tests == 15
    assert detection.source2.threshold == 0.0
    invalid = Source2Params(peaks=PeakSourceParams(nfa=16), max_slope_mhz_per_trace=0.5)
    with pytest.raises(ValueError, match="source2.*15"):
        detect_twotone(inputs, TwoToneDetectorParams(source2=invalid))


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


def test_detector_names_the_constant_trace_and_degenerate_iq_axes() -> None:
    base = _spectrum()
    signals = base.signals.copy()
    signals[3] = 0.0
    inputs = TwoToneInputs(FluxPickInputs(signals, base.dev_values, base.freqs))

    with pytest.raises(ValueError, match=r"IQ.*minor.*\[3\].*major.*\[3\]"):
        detect_twotone(inputs)


def test_detector_identifies_real_only_spectra_as_missing_an_iq_noise_axis() -> None:
    base = _spectrum()
    inputs = TwoToneInputs(
        FluxPickInputs(
            base.signals.real.astype(np.complex128), base.dev_values, base.freqs
        )
    )

    with pytest.raises(
        ValueError, match=r"IQ.*minor.*\[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11\]"
    ):
        detect_twotone(inputs)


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
        assert run.params == fresh.params
        assert run.source1.threshold == fresh.source1.threshold
        assert run.source1.prominence == fresh.source1.prominence
        np.testing.assert_array_equal(run.z_magnitude, fresh.z_magnitude)
        np.testing.assert_array_equal(
            run.source1.points.trace, fresh.source1.points.trace
        )
        np.testing.assert_array_equal(
            run.source1.points.freq_index, fresh.source1.points.freq_index
        )
