import numpy as np
import pytest
from zcu_tools.analysis import fitting
from zcu_tools.analysis.failure import AnalysisFailed
from zcu_tools.analysis.fitting import compute_fit_quality, decay_time_bounds
from zcu_tools.analysis.fitting.base import decaycos, dual_expfunc, expfunc
from zcu_tools.analysis.fitting.decay import (
    fit_decay,
    fit_decay_fringe,
    fit_dual_decay,
    fit_ge_decay,
)

from tests.analysis.fitting._fit_contract import assert_frozen_fields


@pytest.mark.parametrize("fixed_offset", [None, 0.2])
def test_decay_named_result_preserves_unpacking_and_quality(
    fixed_offset: float | None,
) -> None:
    xs = np.linspace(0.0, 20.0, 100)
    ys = 0.2 + 0.8 * np.exp(-xs / 5.0)
    ys += np.random.default_rng(42).normal(0.0, 0.001, xs.size)
    result = fit_decay(xs, ys, fixedparams=(fixed_offset, None, None))
    time, error, curve, (params, cov) = result

    assert isinstance(result, tuple)
    assert result.decay_time == time == pytest.approx(5.0, rel=0.01)
    assert result.decay_time_err == error
    assert result.curve is curve
    assert result.params is params
    assert result.cov is cov
    expected = compute_fit_quality(
        ys,
        curve,
        dict(zip(("y0", "yscale", "decay_time"), params, strict=True)),
        cov,
        decay_bounds=decay_time_bounds(xs),
        fixed_parameters=() if fixed_offset is None else ("y0",),
    )
    assert result.quality == expected
    assert result.quality.invalid == ()
    assert result.quality.r2 is not None and result.quality.r2 > 0.999
    assert error > 0.0
    assert_frozen_fields(result, ("decay_time", "params", "cov", "curve", "quality"))


@pytest.mark.parametrize("fixed", ("free", "center", "sigma"))
def test_gaussian_named_result_preserves_sigma_conversion_and_quality(
    fixed: str,
) -> None:
    xs = np.linspace(0.0, 20.0, 160)
    center = 0.0 if fixed == "center" else 2.0
    ys = 0.2 + 0.8 * np.exp(-0.5 * ((xs - center) / 3.0) ** 2)
    ys += np.random.default_rng(42).normal(0.0, 0.001, xs.size)
    result = fitting.fit_gauss_decay(
        xs,
        ys,
        fit_params=(0.2, 0.8, center, 3.0),
        fixedparams=(
            None,
            None,
            center if fixed == "center" else None,
            3.0 if fixed == "sigma" else None,
        ),
    )
    time, error, curve, (params, cov) = result

    assert result.decay_time == time == pytest.approx(4.242640687, rel=0.01)
    assert isinstance(result, fitting.GaussDecayFit)
    assert result.decay_time_err == error == pytest.approx(np.sqrt(2 * cov[3, 3]))
    assert result.curve is curve
    assert result.params is params
    assert result.cov is cov
    np.testing.assert_allclose(params, (0.2, 0.8, center, 3.0), atol=0.02)
    expected = compute_fit_quality(
        ys,
        curve,
        dict(zip(("y0", "yscale", "center", "sigma"), params, strict=True)),
        cov,
        fixed_parameters=() if fixed == "free" else (fixed,),
    )
    assert result.quality == expected
    assert result.quality.invalid == ()
    assert result.quality.r2 is not None and result.quality.r2 > 0.999
    assert (error == 0.0) if fixed == "sigma" else (error > 0.0)
    assert_frozen_fields(
        result, ("decay_time", "decay_time_err", "params", "cov", "curve", "quality")
    )


@pytest.mark.parametrize("sign", [1.0, -1.0])
@pytest.mark.parametrize("initial_amplitude", [None, 0.01])
def test_fit_decay_recovers_noisy_sparse_decay(
    sign: float,
    initial_amplitude: float | None,
) -> None:
    depths = np.array([0, 1, 2, 4, 8, 16, 32, 64, 128], dtype=np.float64)
    truth = 0.2 + sign * 0.8 * 0.99**depths
    # Four independent traces reduce sigma=.001 to .0005 after averaging.
    noise = np.random.default_rng(506).normal(0.0, 0.001, (4, 2, depths.size))
    observations = truth + noise[:, 0].mean(axis=0)
    initial = (
        None
        if initial_amplitude is None
        else (0.2, sign * initial_amplitude, -1 / np.log(0.99))
    )

    result = fit_decay(depths, observations, fit_params=initial)

    # 1% in time is about .0001 in p at p=.99. Curve errors must stay within
    # three standard deviations of the averaged observations, not percent-level bias.
    assert result.decay_time == pytest.approx(-1 / np.log(0.99), rel=0.01)
    assert np.exp(-1 / result.decay_time) == pytest.approx(0.99, abs=0.0001)
    np.testing.assert_allclose(result.curve, truth, rtol=0.0, atol=0.0015)
    np.testing.assert_allclose(result.curve, observations, rtol=0.0, atol=0.0015)
    assert result.quality.invalid == ()


@pytest.mark.parametrize("sign", [1.0, -1.0])
@pytest.mark.parametrize("fixed_index", [None, 1, 2])
def test_fit_decay_accepts_large_initial_amplitude_and_preserves_fixed_values(
    sign: float,
    fixed_index: int | None,
) -> None:
    depths = np.array([0, 1, 2, 4, 8, 16], dtype=np.float64)
    truth = (0.2, sign * 0.8, -1 / np.log(0.99))
    observations = truth[0] + truth[1] * 0.99**depths
    fixed: list[float | None] = [None, None, None]
    if fixed_index is not None:
        fixed[fixed_index] = truth[fixed_index]

    result = fit_decay(depths, observations, fit_params=truth, fixedparams=fixed)

    np.testing.assert_allclose(result.params, truth, rtol=1e-6)
    np.testing.assert_allclose(result.curve, observations, rtol=0.0, atol=1e-8)
    if fixed_index is not None:
        assert result.params[fixed_index] == truth[fixed_index]
        np.testing.assert_array_equal(result.cov[fixed_index, :], 0.0)
        np.testing.assert_array_equal(result.cov[:, fixed_index], 0.0)


@pytest.mark.parametrize("sign", [1.0, -1.0])
@pytest.mark.parametrize("initial_amplitude", [0.1, 0.6])
def test_fit_decay_keeps_finite_amplitude_bounds(
    sign: float,
    initial_amplitude: float,
) -> None:
    depths = np.array([0, 1, 2, 4, 8, 16], dtype=np.float64)
    observations = 0.2 + sign * 0.8 * 0.99**depths
    bound = max(2 * np.ptp(observations), initial_amplitude)

    result = fit_decay(
        depths,
        observations,
        fit_params=(0.2, sign * initial_amplitude, -1 / np.log(0.99)),
    )

    # This shorter window cannot reach A=.8 inside the declared feasible domain.
    assert result.params[1] == pytest.approx(sign * bound, rel=1e-5)


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_fit_decay_does_not_clip_fixed_amplitude_to_observed_range(sign: float) -> None:
    depths = np.array([0, 1, 2, 4, 8, 16], dtype=np.float64)
    observations = 0.2 + sign * 0.8 * 0.99**depths

    result = fit_decay(depths, observations, fixedparams=(None, sign * 0.8, None))

    assert result.params[1] == sign * 0.8
    assert result.decay_time == pytest.approx(-1 / np.log(0.99), rel=1e-5)
    np.testing.assert_allclose(result.curve, observations, rtol=0.0, atol=1e-8)
    np.testing.assert_array_equal(result.cov[1, :], 0.0)
    np.testing.assert_array_equal(result.cov[:, 1], 0.0)


@pytest.mark.parametrize("level", [0.5, 0.1])
def test_flat_decay_has_no_automatic_free_amplitude_estimate(level: float) -> None:
    delays = np.arange(8.0)
    with pytest.raises(AnalysisFailed, match="no contrast"):
        fit_decay(delays, np.full_like(delays, level))


@pytest.mark.parametrize(
    "invalid", ["shape", "nonfinite-y", "negative-x", "initial", "fixed"]
)
def test_flat_decay_does_not_mask_invalid_inputs(invalid: str) -> None:
    delays = np.arange(8.0)
    observations = np.full_like(delays, 0.5)
    initial = None
    fixed = None
    if invalid == "shape":
        observations = observations[:-1]
    elif invalid == "nonfinite-y":
        observations[0] = np.nan
    elif invalid == "negative-x":
        delays[0] = -1
    elif invalid == "initial":
        initial = (np.nan, 0.0, 1.0)
    else:
        fixed = (None, None, np.inf)

    with pytest.raises(ValueError, match="shape|finite|nonnegative"):
        fit_decay(delays, observations, fit_params=initial, fixedparams=fixed)


@pytest.mark.parametrize("fixed_amplitude", [None, 0.0])
def test_flat_decay_accepts_supplied_amplitude_configuration(
    fixed_amplitude: float | None,
) -> None:
    delays = np.arange(8.0)
    observations = np.full_like(delays, 0.5)
    result = fit_decay(
        delays,
        observations,
        fit_params=(0.5, 0.1, 2.0),
        fixedparams=(None, fixed_amplitude, 2.0),
    )
    np.testing.assert_allclose(result.curve, observations, atol=1e-7)
    assert result.params[2] == 2.0
    if fixed_amplitude is not None:
        assert result.params[1] == fixed_amplitude


def test_fit_decay_recovers_T1():
    xs = np.linspace(0, 20, 300)
    true = (0.1, 1.0, 5.0)
    ys = expfunc(xs, *true)
    t1, _, _, (_pOpt, _) = fit_decay(xs, ys)
    assert abs(t1 - 5.0) / 5.0 < 1e-3


@pytest.mark.parametrize("initial_fixed", [None, (0.1, None, None)])
def test_fit_decay_reuses_parameters_for_followup_fit(initial_fixed):
    xs = np.linspace(0.0, 20.0, 300)
    ys = expfunc(xs, 0.1, 1.0, 5.0)
    *_, (initial_params, _) = fit_decay(xs, ys, fixedparams=initial_fixed)
    saved_params = np.asarray(initial_params).copy()

    t1, t1_error, fit_signals, (params, covariance) = fit_decay(
        xs, ys, fit_params=initial_params, fixedparams=(0.1, None, None)
    )

    assert t1 == pytest.approx(5.0, rel=1e-3)
    assert np.isfinite(t1_error)
    assert isinstance(params, list)
    np.testing.assert_allclose(params, [0.1, 1.0, 5.0], rtol=1e-3)
    np.testing.assert_allclose(fit_signals, ys, atol=1e-8)
    np.testing.assert_array_equal(initial_params, saved_params)
    assert covariance.shape == (3, 3)
    np.testing.assert_array_equal(covariance[0, :], 0.0)
    np.testing.assert_array_equal(covariance[:, 0], 0.0)


def test_unresolved_fast_decay_stays_at_sampling_lower_bound() -> None:
    xs = np.linspace(0.5, 5.0, 40)
    ys = expfunc(xs, 0.2, 1.0, 0.02)
    t1, _, fitted, (params, covariance) = fit_decay(xs, ys, fit_params=(0.2, 1.0, 0.02))
    assert t1 == pytest.approx(xs[1] - xs[0], rel=1e-5)
    quality = compute_fit_quality(
        ys,
        fitted,
        dict(zip(("y0", "yscale", "decay_time"), params, strict=True)),
        covariance,
        decay_bounds=decay_time_bounds(xs),
    )
    assert any("窗口內無法解析衰減時間" in issue.reason for issue in quality.invalid)


@pytest.mark.parametrize("fringe", [False, True])
def test_decay_time_is_bounded_by_the_observation_window(*, fringe: bool) -> None:
    xs = np.linspace(0.5, 5.0, 100)
    if fringe:
        ys = decaycos(xs, 0.2, 1.0, 0.5, 0.0, 1e6)
        time, *_ = fit_decay_fringe(xs, ys)
    else:
        ys = expfunc(xs, 0.2, 1.0, 1e6)
        time, *_ = fit_decay(xs, ys)
    assert time <= 10 * (xs[-1] - xs[0])


@pytest.mark.parametrize("phase", [None, 0.0])
@pytest.mark.parametrize("decay_time", [110.0, 1e6], ids=["just beyond", "far beyond"])
def test_fringe_frequency_error_matches_the_scatter_beyond_the_decay_limit(
    phase: float | None, decay_time: float
) -> None:
    xs = np.linspace(0.0, 10.0, 101)
    signal = decaycos(xs, 0.5, 0.49, 0.5, 20.0 if phase is None else phase, decay_time)
    noises = np.random.default_rng(11).normal(0.0, 0.01, (100, xs.size))
    fits = [
        fit_decay_fringe(
            xs, signal + noise, fixedparams=(None, None, None, phase, None)
        )
        for noise in noises
    ]
    scatter = np.std([fit.freq for fit in fits], ddof=1)
    # The scatter of 100 fits is itself known to 7%.
    assert np.mean([fit.freq_err for fit in fits]) == pytest.approx(scatter, rel=0.2)
    assert np.mean([fit.freq for fit in fits]) == pytest.approx(0.5, abs=1e-4)
    # The time stays at the limit and is still reported as unresolved.
    at_limit = [fit for fit in fits if fit.decay_time >= 100.0 * (1 - 1e-6)]
    assert len(at_limit) > 50
    assert all(
        any(issue.path == "decay_time" for issue in fit.quality.invalid)
        for fit in at_limit
    )


def test_fringe_frequency_error_does_not_depend_on_the_amplitude_guess() -> None:
    xs = np.linspace(0.0, 10.0, 101)
    noise = np.random.default_rng(11).normal(0.0, 0.01, xs.size)
    signal = decaycos(xs, 0.5, 0.49, 0.5, 20.0, 1e6) + noise
    automatic = fit_decay_fringe(xs, signal)
    guessed = fit_decay_fringe(xs, signal, fit_params=(0.5, 0.2, 0.5, 20.0, 50.0))
    assert guessed.freq == pytest.approx(automatic.freq, rel=1e-6)
    assert guessed.freq_err == pytest.approx(automatic.freq_err, rel=1e-3)


@pytest.mark.parametrize(
    "signal",
    [
        [0.503, 0.387, 0.702, 0.262, 0.828, 0.122],
        [0.465, 0.395, 0.8, 0.114, 0.968, 0.089],
        [0.487, 0.398, 0.744, 0.149, 0.922, 0.042],
    ],
)
def test_sparse_fringe_at_the_decay_limit_still_reports_its_time(
    signal: list[float],
) -> None:
    # A cosine without decay does not converge from the FFT guess on these traces.
    fit = fit_decay_fringe(np.linspace(0.0, 10.0, 6), np.array(signal))
    assert fit.decay_time == pytest.approx(100.0, rel=1e-5)
    assert np.isfinite(fit.freq)


@pytest.mark.parametrize("fixed_slow_time", [None, 12.0])
def test_dual_decay_named_result_keeps_longer_time_and_fixed_quality(
    fixed_slow_time: float | None,
) -> None:
    xs = np.linspace(0.0, 60.0, 160)
    ys = 0.2 + 0.3 * np.exp(-xs / 2.0) + 0.6 * np.exp(-xs / 12.0)
    ys += np.random.default_rng(42).normal(0.0, 0.001, xs.size)
    result = fit_dual_decay(
        xs,
        ys,
        fit_params=(0.2, 0.3, 2.0, 0.6, 12.0),
        fixedparams=(0.2, None, None, None, fixed_slow_time),
    )
    slow, slow_err, fast, fast_err, curve, (params, cov) = result

    assert isinstance(result, tuple)
    assert result.decay_time1 == slow == pytest.approx(12.0, rel=0.03)
    assert result.decay_time2 == fast == pytest.approx(2.0, rel=0.03)
    assert result.decay_time1_err == slow_err
    assert result.decay_time2_err == fast_err
    assert result.curve is curve
    assert result.params is params
    assert result.cov is cov
    expected = compute_fit_quality(
        ys,
        curve,
        dict(
            zip(
                ("y0", "yscale1", "decay_time1", "yscale2", "decay_time2"),
                params,
                strict=True,
            )
        ),
        cov,
        decay_bounds=decay_time_bounds(xs),
        fixed_parameters=("y0",) if fixed_slow_time is None else ("y0", "decay_time1"),
    )
    assert result.quality == expected
    assert result.quality.invalid == ()
    assert fast_err > 0.0
    assert (slow_err > 0.0) if fixed_slow_time is None else (slow_err == 0.0)
    assert_frozen_fields(
        result, ("decay_time1", "decay_time2", "params", "cov", "curve", "quality")
    )


def test_fit_dual_decay_recovers_two_times():
    xs = np.linspace(0, 60, 600)
    true = (0.0, 0.5, 2.0, 0.5, 12.0)
    ys = dual_expfunc(xs, *true)
    t1, _, t1b, _, _, _ = fit_dual_decay(xs, ys)
    shorter = min(t1, t1b)
    longer = max(t1, t1b)
    assert abs(longer - 12.0) / 12.0 < 5e-2
    assert abs(shorter - 2.0) / 2.0 < 5e-2


def test_fit_ge_decay_shared_t1():
    rng = np.random.default_rng(20260901)
    times = np.linspace(0, 20, 300)
    g_true = (0.1, 0.8, 6.0)
    e_true = (0.9, -0.8, 6.0)
    g_pops = expfunc(times, *g_true) + rng.normal(0.0, 2e-3, times.size)
    e_pops = expfunc(times, *e_true) + rng.normal(0.0, 2e-3, times.size)
    (g_t1, g_t1err, _, _), (e_t1, e_t1err, _, _) = fit_ge_decay(
        times, g_pops, e_pops, share_t1=True
    )
    assert abs(g_t1 - 6.0) / 6.0 < 1e-2
    assert g_t1 == e_t1
    assert np.isfinite(g_t1err)
    assert g_t1err > 0.0
    assert g_t1err == e_t1err


def test_fit_ge_decay_non_shared_t1_remains_independent():
    times = np.linspace(0, 20, 300)
    g_pops = expfunc(times, 0.1, 0.8, 5.0)
    e_pops = expfunc(times, 0.9, -0.8, 7.0)

    (g_t1, _, _, _), (e_t1, _, _, _) = fit_ge_decay(
        times, g_pops, e_pops, share_t1=False
    )

    assert g_t1 == pytest.approx(5.0, rel=1e-3)
    assert e_t1 == pytest.approx(7.0, rel=1e-3)


@pytest.mark.parametrize("phase", [0.0, 180.0])
def test_fixed_fringe_phase_does_not_invalidate_a_resolved_decay(phase: float) -> None:
    xs = np.linspace(0.0, 20.0, 300)
    rng = np.random.default_rng(42)
    ys = decaycos(xs, 0.2, 1.0, 0.5, phase, 5.0)
    ys += rng.normal(0.0, 0.001, xs.size)
    *_, fitted, (params, covariance) = fit_decay_fringe(
        xs, ys, fixedparams=(None, None, None, phase, None)
    )
    assert covariance[3, 3] == 0.0
    quality = compute_fit_quality(
        ys,
        fitted,
        dict(zip(("y0", "yscale", "freq", "phase", "decay_time"), params, strict=True)),
        covariance,
        decay_bounds=decay_time_bounds(xs),
        fixed_parameters=("phase",),
    )
    assert quality.invalid == ()
    assert quality.relative_parameter_errors["phase"] == (None if phase == 0 else 0.0)
    assert quality.r2 is not None and quality.r2 > 0.999


@pytest.mark.parametrize("fixed_phase", [None, 0.0, 180.0])
def test_fringe_named_result_preserves_frequency_and_quality(
    fixed_phase: float | None,
) -> None:
    xs = np.linspace(0.0, 20.0, 160)
    phase = 30.0 if fixed_phase is None else fixed_phase
    ys = 0.2 + 0.8 * np.exp(-xs / 5.0) * np.cos(2 * np.pi * (0.5 * xs + phase / 360))
    ys += np.random.default_rng(42).normal(0.0, 0.001, xs.size)
    result = fit_decay_fringe(
        xs,
        ys,
        fit_params=(0.2, 0.8, 0.5, phase, 5.0),
        fixedparams=(None, None, None, fixed_phase, None),
    )
    time, time_err, freq, freq_err, curve, (params, cov) = result

    assert isinstance(result, tuple)
    assert result.decay_time == time == pytest.approx(5.0, rel=0.01)
    assert result.decay_time_err == time_err
    assert result.freq == freq == pytest.approx(0.5, rel=0.01)
    assert result.freq_err == freq_err
    assert result.curve is curve
    assert result.params is params
    assert result.cov is cov
    expected = compute_fit_quality(
        ys,
        curve,
        dict(zip(("y0", "yscale", "freq", "phase", "decay_time"), params, strict=True)),
        cov,
        decay_bounds=decay_time_bounds(xs),
        fixed_parameters=() if fixed_phase is None else ("phase",),
    )
    assert result.quality == expected
    assert result.quality.invalid == ()
    assert time_err > 0.0 and freq_err > 0.0
    assert_frozen_fields(
        result, ("decay_time", "freq", "params", "cov", "curve", "quality")
    )


@pytest.mark.parametrize("descending", [False, True])
def test_short_ramsey_with_repeated_first_wait_reports_insufficient_observations(
    *,
    descending: bool,
) -> None:
    delays = np.array([0.0, 0.0, 3.0])
    observations = np.array([0.7, 0.6, 0.3])
    order = slice(None, None, -1 if descending else 1)
    with pytest.raises(AnalysisFailed, match="Insufficient observations"):
        fit_decay_fringe(delays[order], observations[order])


@pytest.mark.parametrize("decay", [False, True])
def test_rabi_still_requires_a_positive_first_step_when_short(*, decay: bool) -> None:
    with pytest.raises(ValueError, match="first step"):
        fitting.fit_rabi(
            np.array([0.0, 0.0, 3.0]), np.array([0.7, 0.6, 0.3]), decay=decay
        )


def test_gaussian_fringe_still_requires_a_positive_first_step_when_short() -> None:
    with pytest.raises(ValueError, match="first step"):
        fitting.fit_gauss_decay_fringe(
            np.array([0.0, 0.0, 3.0]), np.array([0.7, 0.6, 0.3])
        )


def test_ramsey_still_requires_a_positive_first_step_with_enough_observations() -> None:
    with pytest.raises(ValueError, match="first step"):
        fit_decay_fringe(np.array([0.0, 0.0, 1.0, 2.0, 3.0]), np.linspace(0.2, 0.7, 5))


def test_ramsey_with_explicit_initial_values_does_not_require_fft_first_step() -> None:
    delays = np.array([0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    parameters = (0.2, 0.8, 0.3, 15.0, 3.0)
    observations = decaycos(delays, *parameters)
    result = fit_decay_fringe(delays, observations, fit_params=parameters)
    np.testing.assert_allclose(result.curve, observations)


def test_fit_decay_fringe_recovers_T2_and_detune():
    xs = np.linspace(0, 10, 400)
    true = (0.0, 1.0, 0.5, 0.0, 4.0)
    ys = decaycos(xs, *true)
    t2f, _, detune, _, _, _ = fit_decay_fringe(xs, ys)
    assert abs(detune - 0.5) < 1e-3
    assert abs(t2f - 4.0) / 4.0 < 5e-2
