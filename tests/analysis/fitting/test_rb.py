"""Public RB projection, seed statistics and decay fit contracts."""

from importlib import import_module

import numpy as np
import pytest

owner = import_module("zcu_tools.analysis.fitting")


def test_seed_statistics_keep_equal_seed_weights_and_supplied_errors() -> None:
    survival = np.array(
        [
            [[0.0, 1.02], [1.0, 0.0]],
            [[0.25, 0.25], [0.75, 0.75]],
            [[0.99, 0.99], [0.01, np.nan]],
        ]
    )
    errors = np.broadcast_to(np.array([0.05, 0.1, 0.2])[:, None, None], survival.shape)
    statistics = owner.seed_statistics(survival, errors)
    # Readout correction can put a survival above one; keep it as given.
    np.testing.assert_array_equal(statistics.seed_means[:2], survival[:2])
    np.testing.assert_allclose(statistics.seed_variances[0], 0.0025)
    np.testing.assert_allclose(statistics.seed_variances[1], 0.01)
    assert np.isnan(statistics.seed_means[2]).all()
    assert np.isnan(statistics.seed_variances[2]).all()
    np.testing.assert_allclose(statistics.means, [[0.125, 0.635], [0.875, 0.375]])
    np.testing.assert_allclose(statistics.errors, np.sqrt(0.0125) / 2)


@pytest.mark.parametrize("error", [0.0, -1.0, np.nan, np.inf, -np.inf])
def test_statistics_reject_invalid_contributing_errors_but_ignore_missing_seeds(
    error: float,
) -> None:
    survival = np.full((4, 2, 2), 0.5)
    errors = np.full_like(survival, 0.05)
    errors[0, 0, 0] = error
    with pytest.raises(ValueError, match="errors"):
        owner.seed_statistics(survival, errors)

    survival[0, 1, 1] = np.nan
    survival[3] = np.nan
    errors[3] = error
    result = owner.seed_statistics(survival, errors)
    np.testing.assert_array_equal(result.means, np.full((2, 2), 0.5))
    np.testing.assert_allclose(result.errors, np.sqrt(0.005) / 2)
    assert np.isnan(result.seed_means[[0, 3]]).all()


@pytest.mark.parametrize("case", ["extra-arm", "broadcast-errors"])
def test_statistics_reject_shapes_that_would_silently_change_statistics(
    case: str,
) -> None:
    survival = np.full((2, 3 if case == "extra-arm" else 2, 2), 0.5)
    errors = np.full_like(survival, 0.05)
    if case == "broadcast-errors":
        errors = errors[..., :1]
    with pytest.raises(ValueError, match="shape"):
        owner.seed_statistics(survival, errors)


def test_repeated_seed_draws_retain_multiplicity_without_shot_weighting() -> None:
    survival = np.broadcast_to(
        np.array([0.2, 0.4, 0.8])[:, None, None], (3, 2, 2)
    ).copy()
    errors = np.sqrt(survival * (1 - survival) / 10)
    draw = np.array([2, 2, 0])
    result = owner.seed_statistics(survival[draw], errors[draw])
    np.testing.assert_allclose(result.means, 0.6)
    np.testing.assert_allclose(result.errors, np.sqrt(0.048) / 3)
    with pytest.raises(ValueError, match="at least two seeds"):
        owner.seed_statistics(survival[:1], errors[:1])


_STATE_AMPLITUDES = np.array([0.40, 0.25, 0.50, 0.45])
_STATE_OFFSETS = np.array([0.30, 0.20, 0.38, 0.21])


def _state_curves(depths: np.ndarray, p: float) -> np.ndarray:
    return _STATE_AMPLITUDES[:, None] * p**depths + _STATE_OFFSETS[:, None]


@pytest.mark.parametrize("case", ["both-arms", "extra-error-state", "wrong-depth"])
def test_state_decay_rejects_shapes_that_would_leave_data_unused(case: str) -> None:
    depths = np.array([1, 4, 9, 16, 25, 40, 60, 80], dtype=np.int64)
    means = _state_curves(depths, 0.98)
    errors = np.full_like(means, 0.01)
    if case == "both-arms":
        means, errors = np.stack([means, means], 1), np.stack([errors, errors], 1)
    elif case == "extra-error-state":
        errors = np.concatenate([errors, errors[:1]])
    else:
        depths = depths[:-1]
    with pytest.raises(ValueError, match="shape"):
        owner.fit_state_decay(depths, means, errors)


def test_state_decay_rejects_curves_without_contrast() -> None:
    depths = np.array([0, 5, 20, 80], dtype=np.int64)
    flat = np.full((2, 4), 0.5)
    with pytest.raises(ValueError, match="contrast"):
        owner.fit_state_decay(depths, flat, np.full_like(flat, 0.01))


@pytest.mark.parametrize("p", [0.97, 0.95])
def test_state_decay_accepts_corrected_survival_outside_zero_to_one(p: float) -> None:
    # Readout correction scatters the first return above one and the last below zero.
    depths = np.array([0, 2, 5, 10, 20, 40, 80, 160], dtype=np.int64)
    curve = 0.97 * p**depths + 0.02
    curve[0], curve[-1] = 1.01, -0.005
    means = np.stack([curve, curve])
    result = owner.fit_state_decay(depths, means, np.full_like(means, 0.01))
    assert result.p == pytest.approx(p, abs=3e-3)


def test_state_decay_recovers_each_state_and_the_decay_time_variance() -> None:
    depths = np.array([1, 4, 9, 16, 25, 40, 60, 80], dtype=np.int64)
    p = 0.98
    exact = _state_curves(depths, p)
    means = exact + 0.0001 * np.sin(np.arange(exact.size).reshape(exact.shape))
    result = owner.fit_state_decay(depths, means, np.full_like(means, 0.01))
    assert result.p == pytest.approx(p, abs=3e-5)
    np.testing.assert_allclose(result.amplitudes, _STATE_AMPLITUDES, atol=0.0002)
    np.testing.assert_allclose(result.offsets, _STATE_OFFSETS, atol=0.0002)
    np.testing.assert_allclose(result.curves, exact, atol=0.00015)
    assert result.decay_time == pytest.approx(-1 / np.log(p), rel=2e-3)
    # Independent linear error propagation for A*p**depth+B, scaled by the reduced
    # chi-square of these residuals: 32 points, 9 parameters.
    states = len(exact)
    jacobian = np.zeros((exact.size, 1 + 2 * states))
    for state in range(states):
        rows = slice(state * depths.size, (state + 1) * depths.size)
        jacobian[rows, 0] = _STATE_AMPLITUDES[state] * depths * p ** (depths - 1)
        jacobian[rows, 1 + 2 * state] = p**depths
        jacobian[rows, 2 + 2 * state] = 1
    scale = np.sum((means - result.curves) ** 2) / (exact.size - 1 - 2 * states)
    p_variance = np.linalg.inv(jacobian.T @ jacobian)[0, 0] * scale
    tau = result.decay_time
    assert result.decay_time_variance == pytest.approx(
        (tau**2 / p) ** 2 * p_variance, rel=0.02
    )


@pytest.mark.parametrize("p", [0.984, 0.9774])
def test_state_decay_accepts_every_well_sampled_draw(p: float) -> None:
    # A bootstrap repeats this fit; a rejected good draw would bias its interval.
    depths = np.array([0, 2, 5, 10, 20, 40, 80], dtype=np.int64)
    exact = _state_curves(depths, p)
    errors = 0.004 * np.sqrt(exact * (1 - exact))
    rng = np.random.default_rng(1)
    for _ in range(25):
        means = exact + errors * rng.standard_normal(exact.shape)
        assert owner.fit_state_decay(depths, means, errors).p == pytest.approx(
            p, abs=0.002
        )


def test_recovers_two_decays_on_one_iq_axis_and_discards_incomplete_pairs() -> None:
    depths = np.array([1, 4, 9, 16, 25, 40], dtype=np.int64)
    expected = np.array([0.98, 0.96])
    curves = np.array([0.4 * p**depths + 0.3 for p in expected])
    signals = (
        np.broadcast_to(curves * (0.6 + 0.8j) + (2 - 1j), (4, 2, 6))
        .copy()
        .astype(np.complex128)
    )
    signals[1] += 0.1 * (0.6 + 0.8j)
    signals[2] -= 0.1 * (0.6 + 0.8j)
    signals[0, 1, 2] = np.nan
    signals[3] = np.nan
    # A rejected pair cannot distort either arm or the common IQ direction.
    signals[0, 0] = 1e6 + 3e6j
    fit = owner.analyze_irb(depths, signals, bootstrap_samples=100, bootstrap_seed=17)
    assert fit.summary.p_reference == pytest.approx(0.98, abs=2e-7)
    assert fit.summary.p_interleaved == pytest.approx(0.96, abs=2e-7)
    assert fit.summary.n_paired_seeds == 2
    assert fit.summary.bootstrap_successes == 100
    # Unit IQ direction gives a baseline projection of 0.4, not abs(IQ).
    np.testing.assert_allclose(fit.mean_signals, curves + 0.4, atol=1e-14)
    np.testing.assert_allclose(fit.seed_std, np.full_like(curves, np.sqrt(2) * 0.1))
    np.testing.assert_allclose(fit.fit_signals, curves + 0.4, atol=1e-7)
    fidelity = (1 + 0.96 / 0.98) / 2
    assert fit.summary.gate_fidelity == pytest.approx(fidelity, abs=2e-7)
    assert fit.summary.fidelity_ci_low == pytest.approx(fidelity, abs=2e-7)
    assert fit.summary.fidelity_ci_high == pytest.approx(fidelity, abs=2e-7)


def test_reference_decay_weights_complete_seeds_equally_and_bootstraps_epc() -> None:
    depths = np.array([1, 4, 9, 16, 25, 40], dtype=np.int64)
    slow = 0.4 * 0.98**depths + 0.3
    fast = 0.4 * 0.94**depths + 0.3
    signals = np.full((3, 1, len(depths)), np.nan, dtype=np.complex128)
    direction = 0.6 + 0.8j
    signals[0, 0] = slow * direction
    signals[1, 0] = fast * direction
    signals[2, 0, 0] = 100j  # Incomplete seed must not distort the projection.

    fit = owner.analyze_reference_rb(depths, signals, bootstrap_samples=100)

    np.testing.assert_allclose(fit.mean_signals, [(slow + fast) / 2], atol=1e-14)
    projected = np.stack([slow, fast])[:, None, :]
    np.testing.assert_allclose(fit.seed_std, projected.std(axis=0, ddof=1))
    assert fit.fit_signals.shape == (1, len(depths))
    assert 0.94 < fit.summary.p_reference < 0.98
    assert fit.summary.reference_epc == pytest.approx((1 - fit.summary.p_reference) / 2)
    # With two seeds, each homogeneous resample has 25% probability. The 95%
    # interval reaches the per-seed EPCs; resampling depths would differ.
    assert fit.summary.epc_ci_low == pytest.approx(0.01, abs=2e-7)
    assert fit.summary.epc_ci_high == pytest.approx(0.03, abs=2e-7)
    assert fit.summary.n_seeds == 2
    assert fit.summary.bootstrap_successes == 100


def test_seed_bootstrap_is_reproducible_and_retains_negative_error_ci() -> None:
    depths = np.array([1, 4, 9, 16, 25, 40], dtype=np.int64)
    rng = np.random.default_rng(307)
    curves = np.array([0.4 * p**depths + 0.3 for p in (0.96, 0.98)])
    signals = np.asarray(
        curves[None] + rng.normal(0, 0.0008, (5, 2, 6)),
        dtype=np.complex128,
    )
    first = owner.analyze_irb(depths, signals, bootstrap_samples=100, bootstrap_seed=31)
    second = owner.analyze_irb(
        depths, signals, bootstrap_samples=100, bootstrap_seed=31
    )
    assert first.summary == second.summary
    assert first.summary.bootstrap_successes == 100
    assert first.summary.gate_error < 0
    assert first.summary.gate_fidelity > 1
    assert 1 < first.summary.fidelity_ci_low < first.summary.fidelity_ci_high
    assert first.summary.fidelity_ci_high - first.summary.fidelity_ci_low < 0.002
    assert (
        first.summary.fidelity_ci_low
        < (1 + 0.98 / 0.96) / 2
        < first.summary.fidelity_ci_high
    )
    assert "negative error estimate retained" in first.summary.warning


@pytest.mark.parametrize(
    "problem", ["shape", "depths", "bootstrap", "seeds", "contrast"]
)
def test_unidentifiable_or_incomplete_inputs_fail_explicitly(problem: str) -> None:
    depths = np.array([1, 4, 9, 16], dtype=np.int64)
    signals = np.broadcast_to(np.array([0.8, 0.7, 0.6, 0.5]), (2, 2, 4)).astype(
        np.complex128
    )
    samples = 100
    if problem == "shape":
        signals = signals[None]
    elif problem == "depths":
        depths[:] = 1
    elif problem == "bootstrap":
        samples = 99
    elif problem == "seeds":
        signals[1] = np.nan
    else:
        signals[:] = 0.5
    with pytest.raises(
        ValueError, match="Expected IQ shape|Need at least|no measurable contrast"
    ):
        owner.analyze_irb(depths, signals, bootstrap_samples=samples)


def test_live_projection_reports_sample_std_on_the_common_iq_axis() -> None:
    direction = -0.6 - 0.8j
    perpendicular = direction * 1j
    depths = np.array([[8.0, 6.0, 4.0], [7.0, 5.0, 3.0]])
    variation = np.array([[0.2, 0.4, 0.8], [0.1, 0.3, 0.5]])
    projected = depths + np.array([-1.0, 0.0, 1.0])[:, None, None] * variation
    signals = projected * direction
    signals[0] += 10 * perpendicular
    signals[2] -= 10 * perpendicular

    projection = owner.project_arm_means(signals)

    np.testing.assert_allclose(projection.mean_signals, depths)
    np.testing.assert_allclose(projection.seed_std, projected.std(axis=0, ddof=1))


def test_live_projection_preserves_a_single_reference_arm() -> None:
    signals = np.full((2, 1, 4), np.nan, dtype=np.complex128)
    signals[0, 0, :2] = [-3 - 4j, -1.8 - 2.4j]
    signals[1, 0, [0, 3]] = [-4.2 - 5.6j, -0.6 - 0.8j]

    projection = owner.project_arm_means(signals)

    np.testing.assert_allclose(projection.mean_signals, [[6, 3, np.nan, 1]], atol=1e-14)
    np.testing.assert_allclose(
        projection.seed_std, [[np.sqrt(2), np.nan, np.nan, np.nan]]
    )


def test_live_projection_uses_available_samples_one_direction_and_nan_slots() -> None:
    signals = np.full((2, 2, 3), np.nan, dtype=np.complex128)
    # Negative I direction makes a magnitude or independent-arm projection wrong.
    signals[0, 0] = [-3 - 4j, -1.8 - 2.4j, -0.6 - 0.8j]
    signals[1, 1, :2] = [-2.4 - 3.2j, -1.2 - 1.6j]
    result = owner.project_arm_means(signals).mean_signals
    np.testing.assert_allclose(result[0], [5, 3, 1], atol=1e-14)
    np.testing.assert_allclose(result[1, :2], [4, 2], atol=1e-14)
    assert np.isnan(result[1, 2])
    empty = owner.project_arm_means(
        np.full((1, 2, 2), np.nan, dtype=np.complex128)
    ).mean_signals
    assert empty.shape == (2, 2)
    assert np.isnan(empty).all()
