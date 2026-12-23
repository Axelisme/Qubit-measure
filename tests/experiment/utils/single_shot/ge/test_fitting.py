"""Paired histogram calibration through the shared fitting interface."""

import numpy as np
import pytest
from matplotlib.figure import Figure
from numpy.typing import NDArray
from pydantic import ValidationError
from scipy.special import ndtr, ndtri
from zcu_tools.analysis.fitting.singleshot import calc_population_pdf
from zcu_tools.experiment.utils.single_shot import ge
from zcu_tools.experiment.utils.single_shot.ge import (
    base as ge_owner,
)
from zcu_tools.experiment.utils.single_shot.ge import (
    singleshot_ge_analysis,
)
from zcu_tools.experiment.utils.single_shot.ge.base import (
    GEFitOptions,
    calc_fidelity,
    fit_ge,
    hist,
)


@pytest.mark.parametrize(
    "kwargs",
    [{"numbins": None}, {"length_ratio": "invalid"}, {"align_t1": []}],
)
def test_fit_options_reject_invalid_types_at_construction(kwargs):
    with pytest.raises(ValidationError):
        GEFitOptions(**kwargs)


@pytest.mark.parametrize("relative_error", [0.0, -1.0, np.inf, -np.inf, np.nan])
def test_fit_options_reject_nonpositive_or_nonfinite_length_ratio_error(
    relative_error,
):
    with pytest.raises(ValidationError):
        GEFitOptions(length_ratio_max_relative_error=relative_error)


@pytest.mark.parametrize("swap_rows", [False, True])
@pytest.mark.parametrize("reflect_axis", [False, True])
def test_assignment_fidelity_scores_the_selected_histogram_edge(
    swap_rows, reflect_axis
):
    ground = np.array([0.8, 0.1, 0.1])
    excited = np.array([0.1, 0.1, 0.8])
    if swap_rows:
        ground, excited = excited, ground
    if reflect_axis:
        ground, excited = ground[::-1], excited[::-1]
    fidelity, threshold = calc_fidelity(ground, excited, np.array([0.0, 1.0, 2.0, 3.0]))
    # Either interior edge separates 80% of one preparation from 90% of the other.
    assert fidelity == pytest.approx(0.85)
    assert threshold in (1.0, 2.0)


def test_hist_normalizes_each_preparation_by_its_own_shot_count() -> None:
    ground = np.array([-2.0, -2.0, -1.0, 0.0])
    excited = np.array([0.0, 1.0, 2.0, 2.0, 2.0])

    ng, ne, bins = hist(ground, excited, numbins=4)

    np.testing.assert_allclose(bins, [-2.0, -1.0, 0.0, 1.0, 2.0])
    np.testing.assert_allclose(ng, [0.5, 0.25, 0.25, 0.0])
    np.testing.assert_allclose(ne, [0.0, 0.0, 0.2, 0.8])


@pytest.mark.parametrize(
    ("length_ratio", "align_t1"), [(0.0, True), (0.0, False), (0.4, True), (0.4, False)]
)
def test_histogram_calibration_recovers_centers_populations_and_model(
    length_ratio, align_t1
):
    xs = np.linspace(-3.0, 3.0, 10001)
    quantiles = (np.arange(2000) + 0.5) / 2000
    ground_pdf = calc_population_pdf(xs, -1.0, 1.0, 0.25, 1.0, 0.0, 0.5, length_ratio)
    excited_pdf = calc_population_pdf(xs, -1.0, 1.0, 0.25, 0.0, 1.0, 0.5, length_ratio)
    ground = np.interp(quantiles, np.cumsum(ground_pdf) / ground_pdf.sum(), xs)
    excited = np.interp(quantiles, np.cumsum(excited_pdf) / excited_pdf.sum(), xs)
    quadratures = 0.1 * np.sin(np.arange(2000))
    signals = np.asarray([ground + 1j * quadratures, excited + 1j * quadratures])

    fit = fit_ge(
        signals,
        lambda *_: {"theta": 0.0},
        options=GEFitOptions(
            numbins=80,
            length_ratio=length_ratio,
            init_p0_g=1.0,
            init_p0_e=0.0,
            avg_p=0.5,
            align_t1=align_t1,
        ),
    )

    assert 0.7 < fit.fidelity <= 1.0
    np.testing.assert_allclose(fit.populations, [[1.0, 0.0], [0.0, 1.0]], atol=0.03)
    assert fit.g_center.real == pytest.approx(-1.0, abs=0.03)
    assert fit.e_center.real == pytest.approx(1.0, abs=0.03)
    assert fit.width == pytest.approx(0.25, abs=0.03)
    assert fit.joint_length_ratio.fixed
    assert fit.joint_length_ratio.value == length_ratio
    if align_t1:
        assert fit.preparation_length_ratios is None
    else:
        assert fit.preparation_length_ratios is not None
        for ratio in fit.preparation_length_ratios:
            # Zero decay leaves nothing to refine, so it stays fixed here as well.
            assert ratio.fixed == (length_ratio == 0.0)
            assert ratio.value == pytest.approx(length_ratio, abs=0.05)
    assert set(fit.fit_quality) == {"joint", "ground", "excited"}

    assert fit.histogram.bins.shape == (81,)
    for data in (fit.histogram.ground, fit.histogram.excited):
        assert data.observed.sum() == pytest.approx(1.0)
        np.testing.assert_allclose(data.fitted, data.observed, atol=0.02)
        # Decay during readout is the only difference from the two Gaussians.
        ideal = data.ground_component + data.excited_component
        assert np.allclose(ideal, data.fitted) == (length_ratio == 0.0)


@pytest.mark.parametrize(
    "selection", [{"backend": "pca"}, {"backend": "center"}, {"angle": 0.0}]
)
@pytest.mark.parametrize("length_ratio", [None, 0.0])
def test_ge_analysis_without_decay_tail_reports_only_fixed_length_ratio(
    selection, length_ratio
):
    noise = 0.25 * ndtri((np.arange(1000) + 0.5) / 1000)
    quadrature = 0.1j * np.sin(np.arange(1000))
    signals = np.asarray([-1 + noise + quadrature, 1 + noise + quadrature])
    fit = singleshot_ge_analysis(
        signals,
        options=GEFitOptions(
            numbins=80,
            length_ratio=length_ratio,
            init_p0_g=1.0,
            init_p0_e=0.0,
            avg_p=0.5,
        ),
        **selection,
    )

    assert fit.length_ratio == length_ratio
    if length_ratio is None:
        # The estimate and its error stay available when they are too uncertain to report.
        assert not fit.joint_length_ratio.fixed
        assert fit.joint_length_ratio.standard_error is not None
    else:
        assert fit.joint_length_ratio == ge.RatioEstimate(0.0, None, fixed=True)
    assert 0.9 < fit.fidelity <= 1.0
    np.testing.assert_allclose(fit.populations, [[1.0, 0.0], [0.0, 1.0]], atol=0.03)
    assert fit.g_center == pytest.approx(-1.0, abs=0.03)
    assert fit.e_center == pytest.approx(1.0, abs=0.03)
    assert fit.width == pytest.approx(0.25, abs=0.03)


@pytest.mark.parametrize("align_t1", [False, True])
@pytest.mark.parametrize("max_relative_error", [1.0, 1e-12])
def test_visible_decay_tail_identifies_joint_length_ratio(align_t1, max_relative_error):
    xs = np.linspace(-3.0, 3.0, 10001)
    quantiles = (np.arange(2000) + 0.5) / 2000
    ground_pdf = calc_population_pdf(xs, -1.0, 1.0, 0.25, 1.0, 0.0, 0.5, 0.4)
    excited_pdf = calc_population_pdf(xs, -1.0, 1.0, 0.25, 0.0, 1.0, 0.5, 0.4)
    ground = np.interp(quantiles, np.cumsum(ground_pdf) / ground_pdf.sum(), xs)
    excited = np.interp(quantiles, np.cumsum(excited_pdf) / excited_pdf.sum(), xs)
    quadratures = 0.1 * np.sin(np.arange(2000))
    signals = np.asarray([ground + 1j * quadratures, excited + 1j * quadratures])
    fit = fit_ge(
        signals,
        lambda *_: {"theta": 0.0},
        options=GEFitOptions(
            numbins=80,
            init_p0_g=1.0,
            init_p0_e=0.0,
            avg_p=0.5,
            align_t1=align_t1,
            length_ratio_max_relative_error=max_relative_error,
        ),
    )

    if max_relative_error == 1e-12:
        assert fit.length_ratio is None
    else:
        assert fit.length_ratio == pytest.approx(0.4, abs=0.05)
    assert 0.7 < fit.fidelity <= 1.0
    np.testing.assert_allclose(fit.populations, [[1.0, 0.0], [0.0, 1.0]], atol=0.03)
    assert fit.g_center.real == pytest.approx(-1.0, abs=0.03)
    assert fit.e_center.real == pytest.approx(1.0, abs=0.03)
    assert fit.width == pytest.approx(0.25, abs=0.03)
    ratios = [fit.joint_length_ratio]
    if align_t1:
        assert fit.preparation_length_ratios is None
    else:
        assert fit.preparation_length_ratios is not None
        ratios += fit.preparation_length_ratios
    for ratio in ratios:
        assert not ratio.fixed
        assert ratio.value == pytest.approx(0.4, abs=0.05)
        assert ratio.standard_error is not None and ratio.standard_error > 0


@pytest.mark.parametrize(
    "selection", [{"backend": "pca"}, {"backend": "center"}, {"angle": 0.0}]
)
def test_ge_analysis_weighs_preparations_equally_when_shot_counts_differ(selection):
    # Both clouds keep 10% of their shots at the other state's center.
    def cloud(center: float, shots: int) -> NDArray[np.complex128]:
        flipped = shots // 10
        centers = np.repeat([center, -center], [shots - flipped, flipped])
        noise = np.concatenate(
            [
                ndtri((np.arange(size) + 0.5) / size)
                for size in (shots - flipped, flipped)
            ]
        )
        return centers + 0.25 * noise + 0.1j * np.sin(np.arange(shots))

    fit = singleshot_ge_analysis(
        (cloud(-1.0, 6000), cloud(1.0, 1500)),
        options=GEFitOptions(numbins=80, length_ratio=0.0),
        **selection,
    )

    assert fit.fidelity == pytest.approx(0.9, abs=0.01)
    np.testing.assert_allclose(fit.populations, [[0.9, 0.1], [0.1, 0.9]], atol=0.02)
    assert fit.g_center == pytest.approx(-1.0, abs=0.03)
    assert fit.e_center == pytest.approx(1.0, abs=0.03)
    assert fit.width == pytest.approx(0.25, abs=0.03)


@pytest.mark.parametrize(
    "selection", [{"backend": "pca"}, {"backend": "center"}, {"angle": 0.0}]
)
def test_ge_analysis_degenerate_iq_has_named_numerical_error_with_cause(selection):
    # Finite but indistinguishable preparations cannot supply a GE calibration.
    signals = np.ones((2, 32), dtype=np.complex128)
    with pytest.raises(ge.GENumericalError) as raised:
        singleshot_ge_analysis(
            signals, options=GEFitOptions(length_ratio=0.0), **selection
        )
    assert isinstance(
        raised.value.__cause__,
        (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError),
    )
    assert raised.value.__cause__ is not raised.value


def _known_joint_fit(
    monkeypatch: pytest.MonkeyPatch,
    covariance_block: NDArray[np.float64],
) -> NDArray[np.complex128]:
    covariance = np.zeros((7, 7))
    covariance[:3, :3] = covariance_block
    sg, se = 1.0, 6.0
    # singleshot_ge_analysis accepts no covariance. Supply a deterministic joint
    # solver result in physical coordinates to verify the SNR error projection.
    monkeypatch.setattr(
        ge_owner,
        "fit_singleshot",
        lambda *args, **kwargs: ((sg, se, 1.0, 1.0, 0.0, 0.5, 0.0), covariance),
    )
    noise = ndtri((np.arange(1000) + 0.5) / 1000)
    return np.asarray([sg + noise + 0.1j, se + noise - 0.1j])


def test_ge_iq_density_sharpens_binned_preparation_colors() -> None:
    noise = ndtri((np.arange(1000) + 0.5) / 1000)
    clouds = np.asarray([1 + noise + 0.1j, 6 + noise - 0.1j]) * np.exp(-0.7j)
    ground_wins, excited_wins, tied = 2 + 5j, 4 - 10j, 3 + 2j
    ground_only, excited_only = 1 - 5j, 5 + 5j
    shots = np.array(
        [
            [ground_wins] * 6 + [excited_wins] * 4 + [tied, tied, ground_only],
            [ground_wins] * 4 + [excited_wins] * 6 + [tied, tied, excited_only],
        ]
    )
    ax = Figure().subplots()
    image = ge.plot_ge_iq_density(ax, *np.concatenate((clouds, shots), axis=1))
    rgba = np.asarray(image.get_array())
    i0, i1, q0, q1 = image.get_extent()

    def color_at(point: complex) -> NDArray[np.float64]:
        column = min(
            int((point.real - i0) / (i1 - i0) * rgba.shape[1]), rgba.shape[1] - 1
        )
        row = min(int((point.imag - q0) / (q1 - q0) * rgba.shape[0]), rgba.shape[0] - 1)
        return rgba[row, column]

    g_color, e_color, tie_color, pure_g, pure_e = map(
        color_at, (ground_wins, excited_wins, tied, ground_only, excited_only)
    )
    # With 6 and 4 shots, the red/blue weight ratio is 64:729.
    np.testing.assert_allclose(g_color[:3], (0.080706, 0, 0.919294), atol=1e-6)
    np.testing.assert_allclose(e_color[:3], (0.919294, 0, 0.080706), atol=1e-6)
    np.testing.assert_array_equal(tie_color[:3], (0.5, 0, 0.5))
    np.testing.assert_array_equal(pure_g[:3], (0, 0, 1))
    np.testing.assert_array_equal(pure_e[:3], (1, 0, 0))
    assert g_color[3] == e_color[3] > tie_color[3] > pure_g[3] == pure_e[3] > 0
    # Relative spacing of log1p counts 1, 4 and 10, independent of peak count.
    assert (tie_color[3] - pure_g[3]) / (g_color[3] - pure_g[3]) == pytest.approx(
        0.537493, abs=1e-6
    )
    assert color_at(1 - 9j)[3] == 0
    assert ax.get_aspect() == 1.0


def test_ge_iq_density_refreshes_the_blank_image_and_rescales_to_current_shots():
    ax = Figure().subplots()
    ax.set_title("Live GE")
    missing = np.array([complex(np.nan)])
    image = ge.plot_ge_iq_density(ax, missing, missing)
    assert not np.asarray(image.get_array())[..., 3].any()

    ground = np.array([-5 + 3j, -3 + 2j])
    excited = np.array([4 - 4j, 5 - 3j])
    updated = ge.plot_ge_iq_density(ax, ground, excited, image=image)
    assert list(ax.get_images()) == [image] and updated is image
    rgba = np.asarray(image.get_array())
    np.testing.assert_array_equal(rgba[-1, 0], (0, 0, 1, 1))
    i0, i1 = ax.get_xlim()
    q0, q1 = ax.get_ylim()
    assert i0 <= -5 and i1 >= 5 and q0 <= -4 and q1 >= 3

    # A later, tighter frame replaces the old data limits, not just the pixels.
    smaller_ground = np.array([-2.5 + 1.5j, -1.5 + 1j])
    smaller_excited = np.array([2 - 2j, 2.5 - 1.5j])
    updated = ge.plot_ge_iq_density(ax, smaller_ground, smaller_excited, image=image)
    assert list(ax.get_images()) == [image] and updated is image
    i0, i1 = ax.get_xlim()
    q0, q1 = ax.get_ylim()
    assert -5 < i0 <= -2.5 and 2.5 <= i1 < 5
    assert -4 < q0 <= -2 and 1.5 <= q1 < 3
    assert ax.get_aspect() == 1.0
    assert ax.get_title() == "Live GE"


def test_ge_iq_density_blends_three_classes_with_sharpened_weights() -> None:
    ax = Figure().subplots()
    ground = np.array([-6 - 6j, 0j, 0j, 0j])
    excited = np.array([6 + 6j, 0j, 0j, 0j])
    other = np.array([5 - 5j, 0j])
    image = ge.plot_ge_iq_density(ax, ground, excited, other=other)
    rgba = np.asarray(image.get_array())

    np.testing.assert_array_equal(rgba[0, 0, :3], (0, 0, 1))
    np.testing.assert_array_equal(rgba[-1, -1, :3], (1, 0, 0))
    np.testing.assert_array_equal(rgba[7, 82, :3], (0.5, 0.5, 0.5))
    # Three g, three e and one Other: the green channel comes only from Other.
    np.testing.assert_allclose(rgba[45, 45], (0.5, 0.5 / (2 * 3**6 + 1), 0.5, 1))
    assert rgba[44, 44, 3] == 0


def test_fitted_snr_error_uses_the_full_joint_covariance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    signals = _known_joint_fit(
        monkeypatch,
        np.array([[0.25, 0.06, 0.02], [0.06, 0.16, -0.01], [0.02, -0.01, 0.04]]),
    )
    fit = singleshot_ge_analysis(signals, angle=0.0)

    assert fit.snr == pytest.approx(5.0)
    # J C J^T = 1.59. A diagonal-only estimate would give 1.19.
    assert fit.snr_standard_error == pytest.approx(np.sqrt(1.59))
    # Equal Gaussians five widths apart overlap by the tail beyond 2.5 widths.
    assert fit.ideal_fidelity == pytest.approx(ndtr(2.5))


@pytest.mark.parametrize(
    "covariance",
    [
        pytest.param(
            [[1.0, np.nan, 0.0], [np.nan, 1.0, 0.0], [0.0, 0.0, 1.0]],
            id="nonfinite-cross-term",
        ),
        pytest.param(np.diag([-0.1, 1.0, 1.0]), id="negative-diagonal"),
        pytest.param(np.zeros((3, 3)), id="zero-variance"),
        pytest.param(
            [[1.0, 2.0, 0.0], [2.0, 1.0, 0.0], [0.0, 0.0, 0.01]],
            id="negative-projection",
        ),
        pytest.param(np.diag([1.0, 1.0, 1e308]), id="overflowing-projection"),
    ],
)
def test_fitted_snr_remains_when_its_standard_error_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
    covariance: NDArray[np.float64] | list[list[float]],
) -> None:
    signals = _known_joint_fit(monkeypatch, np.asarray(covariance))
    fit = singleshot_ge_analysis(signals, angle=0.0)

    assert fit.snr == pytest.approx(5.0)
    assert fit.snr_standard_error is None
    assert fit.joint_length_ratio.standard_error is None
