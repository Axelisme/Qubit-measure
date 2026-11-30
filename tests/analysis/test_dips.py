"""Public magnitude dip selection contracts on synthetic spectra."""

from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest
from zcu_tools.analysis import dips as dip_analysis
from zcu_tools.analysis.dips import DipFinderOptions, find_spectrum_dips


def test_narrow_dip_keeps_full_depth_and_outranks_deeper_ripple() -> None:
    freqs = np.arange(201, dtype=np.float64)
    magnitude = np.full_like(freqs, 20.0)
    magnitude[20:81] -= 8 * (1 - np.abs(freqs[20:81] - 50) / 30)
    magnitude[150] -= 4
    dips = find_spectrum_dips(freqs, magnitude, DipFinderOptions(max_fwhm=100))
    assert [dip.freq for dip in dips] == [150.0, 50.0]
    assert dips[0].depth == pytest.approx(4.0)
    assert dips[0].fwhm == pytest.approx(1.0)
    assert dips[0].score == pytest.approx(4.0)
    assert dips[1].fwhm == pytest.approx(30.0)
    assert dips[1].score == pytest.approx(8 / 30)


def test_fwhm_limit_excludes_wide_dips_and_can_be_relaxed() -> None:
    freqs = np.arange(201, dtype=np.float64)
    magnitude = 20 - 8 * np.maximum(0, 1 - np.abs(freqs - 100) / 30)
    assert find_spectrum_dips(freqs, magnitude) == ()
    dips = find_spectrum_dips(freqs, magnitude, DipFinderOptions(max_fwhm=30))
    assert [dip.freq for dip in dips] == [100.0]
    assert dips[0].fwhm == pytest.approx(30.0)


def test_count_and_spacing_select_by_score_in_actual_mhz() -> None:
    freqs = np.arange(101, dtype=np.float64) * 2
    magnitude = np.full_like(freqs, 20.0)
    magnitude[[20, 23, 60]] -= [3, 4, 2]
    count_limited = find_spectrum_dips(freqs, magnitude, DipFinderOptions(max_dips=2))
    assert [dip.freq for dip in count_limited] == [46.0, 40.0]
    spaced = find_spectrum_dips(
        freqs, magnitude, DipFinderOptions(min_separation=7, max_dips=2)
    )
    assert [dip.freq for dip in spaced] == [46.0, 120.0]
    at_boundary = find_spectrum_dips(
        freqs, magnitude, DipFinderOptions(min_separation=6)
    )
    assert [dip.freq for dip in at_boundary] == [46.0, 40.0, 120.0]


def test_two_sample_dip_survives_broad_oscillating_background() -> None:
    freqs = np.arange(201, dtype=np.float64)
    magnitude = 20 - np.cos((freqs - 70.5) * np.pi / 50)
    magnitude[70:72] -= 4
    dips = find_spectrum_dips(freqs, magnitude)
    assert len(dips) == 1
    assert dips[0].freq in (70, 71)
    assert dips[0].depth >= 4
    assert 2 <= dips[0].fwhm < 4


def test_prominence_factor_controls_noise_rejection() -> None:
    freqs = np.arange(101, dtype=np.float64)
    magnitude = 20 + np.sin(freqs * np.pi / 2)
    magnitude[50] -= 4
    permissive = find_spectrum_dips(
        freqs, magnitude, DipFinderOptions(prominence_factor=0)
    )
    strict = find_spectrum_dips(freqs, magnitude, DipFinderOptions(prominence_factor=5))
    assert len(permissive) > 1
    assert strict == ()


@pytest.mark.parametrize(
    "build_options",
    [
        lambda: DipFinderOptions(prominence_factor=float("nan")),
        lambda: DipFinderOptions(max_fwhm=0.0),
        lambda: DipFinderOptions(min_separation=float("inf")),
        lambda: DipFinderOptions(min_separation=True),
        lambda: DipFinderOptions(max_dips=0),
        lambda: replace(DipFinderOptions(), max_dips=1.5),
        lambda: DipFinderOptions(max_dips=True),
    ],
)
def test_invalid_controls_raise_value_error(
    build_options: Callable[[], DipFinderOptions],
) -> None:
    with pytest.raises(ValueError, match="must be"):
        build_options()


@pytest.mark.parametrize("defect", ["short", "shape", "nan", "duplicate", "negative"])
def test_invalid_spectra_raise_value_error(defect: str) -> None:
    freqs = np.arange(101, dtype=np.float64)
    magnitude = np.ones_like(freqs)
    if defect == "short":
        freqs, magnitude = freqs[:10], magnitude[:10]
    elif defect == "shape":
        magnitude = magnitude[:, None]
    elif defect == "nan":
        magnitude[50] = np.nan
    elif defect == "duplicate":
        freqs[50] = freqs[51]
    else:
        magnitude[50] = -1
    with pytest.raises(ValueError, match="needs|nonnegative"):
        find_spectrum_dips(freqs, magnitude)


def test_sorted_scan_invariance_and_local_step_floor() -> None:
    freqs = np.arange(101, dtype=np.float64) * 2
    freqs[51:] += 2
    magnitude = 30 + 0.1 * freqs
    magnitude[50] -= 4
    before = magnitude.copy()
    forward = find_spectrum_dips(freqs, magnitude)
    backward = find_spectrum_dips(freqs[::-1], magnitude[::-1])
    assert forward == backward
    assert forward[0].freq == 100
    assert forward[0].depth == pytest.approx(4)
    assert forward[0].fwhm == pytest.approx(3)
    np.testing.assert_array_equal(magnitude, before)


def test_survey_ranks_by_snr_per_mhz_with_low_frequency_ties_and_no_count_cap() -> None:
    freqs = np.arange(401, dtype=np.float64)
    magnitude = 20 - 10 * np.maximum(0, 1 - np.abs(freqs - 100) / 10)
    narrow = list(range(140, 260, 10))
    magnitude[narrow] -= 4

    result = dip_analysis.survey_spectrum_dips(
        freqs[::-1], magnitude[::-1], min_snr=3, max_fwhm=10, min_separation=10
    )

    # The wide dip is deeper, but its prominence per MHz is lower than the narrow dips'.
    assert [dip.freq for dip in result.candidates] == [*narrow, 100]
    assert result.rejected == ()
    assert result.edges == ()


@pytest.mark.parametrize("depth, expected_snr", [(4.0, 1e6), (1e-17, 0.0450359963)])
def test_survey_zero_noise_uses_floor_and_keeps_local_step_width(
    depth: float, expected_snr: float
) -> None:
    freqs = np.arange(101, dtype=np.float64) * 2
    freqs[51:] += 2
    magnitude = np.full_like(freqs, 2 * depth)
    magnitude[50] -= depth

    result = dip_analysis.survey_spectrum_dips(
        freqs, magnitude, min_snr=0.01, max_fwhm=3, min_separation=1
    )

    assert result.noise == 0
    (dip,) = result.candidates
    assert dip.freq == 100
    assert dip.snr == pytest.approx(expected_snr)
    assert dip.fwhm == pytest.approx(3)


def test_survey_reports_first_failed_gate_and_caps_each_gate_by_snr() -> None:
    freqs = np.arange(2001, dtype=np.float64)
    magnitude = np.full_like(freqs, 20.0)
    # Most adjacent differences are +/-2, while both outer medians stay at 20.
    magnitude[500:1700] += np.tile([-1, 1], 600)
    magnitude[[0, -1]] -= [7, 6]
    magnitude[[35, 58, 80, 115, 381, 388, 394, 400, 430]] -= [
        3,
        3.5,
        4,
        11,
        7,
        8,
        9,
        12,
        8,
    ]
    for center, depth, half_width in [
        (100, 4.5, 8),
        (130, 10, 9),
        (260, 7, 6),
        (290, 8, 7),
        (320, 9, 8),
        (410, 13, 2),
    ]:
        magnitude -= depth * np.maximum(0, 1 - np.abs(freqs - center) / half_width)

    result = dip_analysis.survey_spectrum_dips(
        freqs, magnitude, min_snr=3, max_fwhm=5, min_separation=20
    )

    assert result.noise == pytest.approx(2.0967161650)
    assert result.edges == ("low",)
    assert [dip.freq for dip in result.candidates] == [400, 115, 430]
    by_gate = {
        gate: [dip for dip in result.rejected if dip.gate == gate]
        for gate in ("snr", "fwhm", "separation")
    }
    assert len(result.rejected) == 9
    assert [dip.freq for dip in by_gate["snr"]] == [100, 80, 58]
    assert [dip.freq for dip in by_gate["fwhm"]] == [130, 320, 290]
    assert [dip.freq for dip in by_gate["separation"]] == [410, 394, 388]
    # 100 fails all three gates, and 130 fails width and spacing.
    weak, wide, nearby = (by_gate[gate][0] for gate in by_gate)
    assert (weak.value, weak.limit, weak.neighbor) == (weak.snr, 3, None)
    assert (wide.value, wide.limit, wide.neighbor) == (wide.fwhm, 5, None)
    assert (nearby.value, nearby.limit, nearby.neighbor) == (10, 20, 400)


@pytest.mark.parametrize("edge", ["low", "high"])
def test_survey_flags_only_deficits_past_threshold_in_outer_three_points(
    edge: str,
) -> None:
    freqs = np.arange(101, dtype=np.float64)
    magnitude = np.full_like(freqs, 20.0)
    # The opposite edge has an equal-to-threshold third point and a deeper fourth point.
    magnitude[[2, -3, -4]] -= [2, 1, 2]
    if edge == "high":
        magnitude = magnitude[::-1]

    result = dip_analysis.survey_spectrum_dips(
        freqs, magnitude, min_snr=500_000, max_fwhm=10, min_separation=1
    )

    assert result.edges == (edge,)


@pytest.mark.parametrize("field", ["min_snr", "max_fwhm", "min_separation"])
@pytest.mark.parametrize("invalid", [0, -1, np.nan, np.inf, True, np.bool_(True)])
def test_survey_rejects_invalid_thresholds(field: str, invalid: float) -> None:
    freqs = np.arange(11, dtype=np.float64)
    thresholds = {"min_snr": 3.0, "max_fwhm": 5.0, "min_separation": 1.0}
    thresholds[field] = invalid

    with pytest.raises(ValueError, match=field):
        dip_analysis.survey_spectrum_dips(freqs, np.ones_like(freqs), **thresholds)


@pytest.mark.parametrize(
    "defect", ["short", "axis", "shape", "nan", "inf", "duplicate", "negative"]
)
def test_survey_rejects_invalid_spectra(defect: str) -> None:
    freqs = np.arange(11, dtype=np.float64)
    magnitude = np.ones_like(freqs)
    if defect == "short":
        freqs, magnitude = freqs[:10], magnitude[:10]
    elif defect == "axis":
        freqs, magnitude = freqs[:, None], magnitude[:, None]
    elif defect == "shape":
        magnitude = magnitude[:-1]
    elif defect == "nan":
        magnitude[5] = np.nan
    elif defect == "inf":
        freqs[5] = np.inf
    elif defect == "duplicate":
        freqs[5] = freqs[6]
    else:
        magnitude[5] = -1

    with pytest.raises(ValueError, match="matching|finite|distinct|nonnegative"):
        dip_analysis.survey_spectrum_dips(
            freqs, magnitude, min_snr=3, max_fwhm=5, min_separation=1
        )
