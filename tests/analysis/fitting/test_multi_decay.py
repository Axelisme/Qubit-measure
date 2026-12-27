import logging

import numpy as np
import pytest
from zcu_tools.analysis import fitting
from zcu_tools.analysis.fitting.multi_decay import (
    TransitionRates,
    excited_population_decay_times,
    fit_transition_rates,
    model_func,
)


def test_fit_transition_rates_recovers_rates():
    times = np.linspace(0, 20, 200)
    T_ge, T_eg, T_eo, T_oe, T_go, T_og = 0.1, 0.05, 0.08, 0.04, 0.02, 0.01
    pg0, pe0 = 1.0, 0.0

    pops = model_func(times, T_ge, T_eg, T_eo, T_oe, T_go, T_og, pg0, pe0)

    rates, _, _, _ = fit_transition_rates(times, pops)
    true_rates = np.array([T_ge, T_eg, T_eo, T_oe, T_go, T_og])
    assert np.allclose(rates, true_rates, atol=2e-2)


def test_fit_dual_transition_rates_returns_named_global_result():
    rng = np.random.default_rng(20260901)
    times = np.linspace(0, 20, 160)
    true_rates = TransitionRates(0.1, 0.05, 0.08, 0.04, 0.02, 0.01)
    populations1 = model_func(times, *true_rates.as_tuple(), 0.96, 0.03)
    populations2 = model_func(times, *true_rates.as_tuple(), 0.04, 0.95)
    populations1 += rng.normal(0.0, 2e-4, populations1.shape)
    populations2 += rng.normal(0.0, 2e-4, populations2.shape)

    result = fitting.fit_dual_transition_rates(times, populations1, populations2)

    assert result.diagnostics.valid
    assert result.diagnostics.covariance_accurate
    np.testing.assert_allclose(
        result.rates.as_array(), true_rates.as_array(), atol=3e-3
    )
    assert np.all(np.isfinite(result.rate_errors.as_array()))
    assert np.all(result.rate_errors.as_array() > 0.0)
    np.testing.assert_allclose(result.initial_populations1, (0.96, 0.03), atol=2e-3)
    np.testing.assert_allclose(result.initial_populations2, (0.04, 0.95), atol=2e-3)
    assert result.fitted_populations1.shape == populations1.shape
    assert result.fitted_populations2.shape == populations2.shape
    assert result.covariance.shape == (10, 10)
    assert result.shared_fit.parameter_names[:6] == TransitionRates.NAMES


@pytest.mark.parametrize(
    ("rates", "expected"),
    [
        # Symmetric rates: e->e weights are 1/2 at 1/6 µs and 1/6 at 1/12 µs.
        (TransitionRates(1, 1, 4, 4, 4, 4), (1 / 6, 1 / 12)),
        # Increase g<->e and reduce other links to exchange the mode lifetimes.
        (TransitionRates(5, 5, 2, 2, 2, 2), (1 / 12, 1 / 6)),
    ],
    ids=["slow-dominant", "fast-dominant"],
)
def test_excited_population_decay_times_order_by_amplitude(rates, expected):
    times = excited_population_decay_times(rates)

    assert (times.t1, times.t1_b) == pytest.approx(expected)


def test_equal_excited_population_amplitudes_choose_longer_and_log(caplog):
    # e<->other with other->g: P(e | e) is the sum of two exponentials with
    # coefficients 1/2 and rates 2 ± sqrt(2).
    rates = TransitionRates(0, 0, 2, 1, 0, 1)
    with caplog.at_level(logging.INFO, logger="zcu_tools.analysis.fitting.multi_decay"):
        times = excited_population_decay_times(rates)

    assert (times.t1, times.t1_b) == pytest.approx(
        (1 / (2 - np.sqrt(2)), 1 / (2 + np.sqrt(2)))
    )
    (message,) = caplog.messages
    assert "equal" in message.lower() and "longer" in message.lower()


@pytest.mark.parametrize(
    "rates",
    [
        TransitionRates(0, 0, 0, 0, 0, 0),
        TransitionRates(1, 2, 0, 0, 0, 0),
        TransitionRates(1, 0, 1, 0, 0, 0),  # Equal-rate one-way chain (Jordan block).
    ],
    ids=["no-transitions", "disconnected-other-state", "defective-chain"],
)
def test_excited_population_decay_times_requires_two_decaying_modes(
    rates: TransitionRates,
) -> None:
    with pytest.raises(ValueError, match="two finite decaying modes"):
        excited_population_decay_times(rates)


def test_excited_population_decay_times_preserves_complex_mode_envelopes() -> None:
    # g -> e -> other -> g at the same rate gives a complex-conjugate pair.
    times = excited_population_decay_times(TransitionRates(1, 0, 1, 0, 0, 1))
    assert (times.t1, times.t1_b) == pytest.approx((2 / 3, 2 / 3))


def test_excited_population_decay_times_preserves_two_equal_real_modes() -> None:
    times = excited_population_decay_times(TransitionRates(1, 1, 1, 1, 1, 1))
    assert (times.t1, times.t1_b) == pytest.approx((1 / 3, 1 / 3))


def two_level_populations(times, excited_at_start, *, t1, excited_at_end):
    """Fractions of g and e relaxing together towards excited_at_end."""
    excited = excited_at_end + (excited_at_start - excited_at_end) * np.exp(-times / t1)
    return np.stack([1 - excited, excited], axis=-1)


def test_two_level_fit_recovers_one_decay_time_from_both_preparations() -> None:
    rng = np.random.default_rng(20261227)
    # The first delay is not zero: curves use the caller's times, not elapsed ones.
    times = np.linspace(2.0, 150.0, 41)
    shape = {"t1": 33.0, "excited_at_end": 0.12}
    prepared_g = two_level_populations(times, 0.04, **shape)
    prepared_e = two_level_populations(times, 0.93, **shape)
    noise = rng.normal(0.0, 5e-3, (2, len(times), 1)) * np.array([-1.0, 1.0])

    fit = fitting.fit_two_level_decay(
        times, prepared_g + noise[0], prepared_e + noise[1]
    )

    assert fit.decay_times == pytest.approx((33.0,), rel=0.02)
    curve = fit.curve(times)
    np.testing.assert_allclose(
        curve, np.stack([prepared_g, prepared_e], axis=1), atol=6e-3
    )
    np.testing.assert_allclose(fit.curve(times[5:6]), curve[5:6], rtol=1e-12)
    assert fit.diagnostics.valid


def test_two_level_fit_rejects_populations_that_never_change() -> None:
    times = np.linspace(0.0, 10.0, 11)
    flat = np.tile([0.5, 0.5], (len(times), 1))
    with pytest.raises(ValueError, match="do not decay"):
        fitting.fit_two_level_decay(times, flat, flat)


def test_three_level_fit_lists_the_dominant_decay_time_first() -> None:
    times = np.linspace(1.0, 21.0, 120)
    rates = TransitionRates(0.1, 0.05, 0.08, 0.04, 0.02, 0.01)
    prepared = [
        model_func(times - times[0], *rates.as_tuple(), *start)
        for start in ((0.96, 0.03), (0.04, 0.95))
    ]
    fit = fitting.fit_dual_transition_rates(times, *prepared)
    named = excited_population_decay_times(fit.rates)
    assert fit.decay_times == (named.t1, named.t1_b)
    np.testing.assert_allclose(fit.curve(times), np.stack(prepared, axis=1), atol=1e-3)


def test_population_decay_helper_picks_the_model_from_the_number_of_classes() -> None:
    times = np.linspace(0.0, 100.0, 40)
    two = [
        two_level_populations(times, start, t1=20.0, excited_at_end=0.1)
        for start in (0.05, 0.9)
    ]
    rates = TransitionRates(0.01, 0.05, 0.01, 0.02, 0.005, 0.01)
    three = [
        model_func(times, *rates.as_tuple(), *start)
        for start in ((0.96, 0.03), (0.04, 0.95))
    ]
    assert len(fitting.fit_population_decay(times, *two).decay_times) == 1
    chosen = fitting.fit_population_decay(times, *three)
    assert (
        chosen.decay_times
        == fitting.fit_dual_transition_rates(times, *three).decay_times
    )
    four = np.full((len(times), 4), 0.25)
    with pytest.raises(ValueError, match="2 or 3 classes.*4"):
        fitting.fit_population_decay(times, four, four)
