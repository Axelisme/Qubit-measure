"""Physical estimates and input checks at the readout-chain T1 entry point."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from zcu_tools.analysis._readout_chain_model import (
    ReadoutParameters,
    ReadoutSchedule,
    finite_sums,
)
from zcu_tools.analysis.failure import AnalysisFailed
from zcu_tools.analysis.readout_chain import (
    ReadoutChainStatus,
    readout_chain_correlation,
)
from zcu_tools.analysis.readout_chain_stats import ReadoutChainSums
from zcu_tools.analysis.readout_chain_t1 import fit_readout_chain_t1

_DATA = Path(__file__).with_name("readout_chain_t1_data")


def _exact(
    name: str, file: str = "exact.json"
) -> tuple[NDArray[np.float64], ReadoutChainSums]:
    case = json.loads((_DATA / file).read_text(encoding="utf-8"))[name]
    waits = np.array(case["waits"], dtype=np.float64)
    return (
        waits,
        ReadoutChainSums(
            np.array(case["sums"], dtype=np.float64),
            np.full(waits.size, case["blocks"], dtype=np.int64),
            np.full(waits.size, case["pairs"], dtype=np.int64),
        ),
    )


def _sampled(name: str) -> tuple[NDArray[np.float64], ReadoutChainSums]:
    with np.load(_DATA / f"{name}.npz") as data:
        return (
            data["waits"],
            ReadoutChainSums(data["sums"], data["blocks"], data["pairs"]),
        )


def test_exact_two_state_sums_recover_thermal_relaxation_and_plot() -> None:
    waits, sums = _exact("ordinary")
    fit = fit_readout_chain_t1(waits, sums)

    assert fit.status == ReadoutChainStatus.TWO_STATE
    assert fit.converged
    assert fit.f_detection.j < fit.f_detection.line
    assert fit.t1_us.estimate == pytest.approx(1 / 0.06, rel=1e-5)
    assert fit.thermal_populations["e"].estimate == pytest.approx(0.28, abs=1e-6)
    assert fit.readout.centers_iq["g"] == pytest.approx((0.31, 0.24), abs=1e-6)

    plot = fit.plot
    curve_at_waits = [
        np.interp(waits, plot.line_waits_us, line)
        for line in (
            plot.transition_curve[:, 0, 1],
            plot.transition_curve[:, 1, 0],
            plot.line,
        )
    ]
    np.testing.assert_allclose(
        plot.transition_probabilities[:, 0, 1], curve_at_waits[0], atol=1e-6
    )
    np.testing.assert_allclose(
        plot.transition_probabilities[:, 1, 0], curve_at_waits[1], atol=1e-6
    )
    np.testing.assert_allclose(plot.dots, curve_at_waits[2], atol=1e-6)
    assert plot.errors is not None and np.all(
        np.isfinite(plot.errors) & (plot.errors > 0)
    )


def test_unsorted_repeated_positive_waits_recover_relaxation_in_acquisition_order() -> (
    None
):
    waits, sums = _exact("irregular")
    fit = fit_readout_chain_t1(waits, sums)

    assert fit.status == ReadoutChainStatus.TWO_STATE
    assert fit.t1_us.estimate == pytest.approx(1 / 0.06, rel=1e-5)
    assert fit.thermal_populations["e"].estimate == pytest.approx(0.28, abs=1e-6)
    assert fit.plot.line_waits_us[[0, -1]] == pytest.approx([2.0, 72.0])
    np.testing.assert_array_equal(fit.plot.waits_us, waits)
    # At 72 µs (second measured point) more g population has moved to e
    # than at 2 µs (third); the output rows are not sorted by wait.
    assert (
        fit.plot.transition_probabilities[1, 0, 1]
        > fit.plot.transition_probabilities[2, 0, 1]
    )
    assert fit.plot.transition_probabilities[0] == pytest.approx(
        fit.plot.transition_probabilities[3], abs=1e-6
    )


def test_exact_three_state_sums_recover_thermal_labels_and_plot() -> None:
    waits, sums = _exact("ordinary", "exact_three.json")
    fit = fit_readout_chain_t1(waits, sums)

    assert fit.status == ReadoutChainStatus.THREE_STATE
    assert fit.f_detection.j > fit.f_detection.line
    assert fit.converged
    # Source state order is f, g, e, not descending thermal population.
    assert {k: v.estimate for k, v in fit.thermal_populations.items()} == pytest.approx(
        {"g": 0.57, "e": 0.26, "f": 0.17}, abs=1e-6
    )
    assert fit.readout.centers_iq["g"] == pytest.approx((0.62, -0.45), abs=1e-6)
    assert fit.readout.centers_iq["e"] == pytest.approx((1.0, 1.3), abs=1e-6)
    assert fit.readout.centers_iq["f"] == pytest.approx((-0.8, 0.4), abs=1e-6)
    assert fit.t1_us.estimate == pytest.approx(31.584990537054086, rel=1e-5)
    assert fit.t1b_us is not None
    assert fit.t1b_us.estimate == pytest.approx(14.85014890070525, rel=1e-5)
    assert fit.t1b_share == pytest.approx(0.3888907050, abs=1e-6)
    # The projection lies inside the segment. Its perpendicular distance is
    # the parallelogram area divided by the segment length, in noise widths.
    assert fit.f_visibility == pytest.approx(
        (1.42 * 1.75 + 0.85 * 0.38) / (0.2 * np.hypot(0.38, 1.75)), rel=1e-6
    )

    plot = fit.plot
    assert plot.single_decay is not None and plot.single_decay[0] == "T1"
    # This fixture measures every twentieth point of the 241-point grid.
    np.testing.assert_allclose(
        plot.transition_probabilities, plot.transition_curve[::20], atol=1e-6
    )
    np.testing.assert_allclose(plot.dots, plot.line[::20], atol=1e-6)


@pytest.mark.parametrize("states", [2, 3])
def test_rounds_starting_away_from_equilibrium_leave_estimates_and_plot_on_curve(
    states: int,
) -> None:
    waits = np.linspace(0, 60, 13)
    # Neither the IQ order nor the starting state follows the thermal order.
    population = np.array([0.28, 0.72] if states == 2 else [0.26, 0.17, 0.57])
    decay = np.exp(-0.06 * waits)[:, None, None]
    transitions = population + decay * (np.eye(states) - population)
    read_rates = 0.02 * (np.ones((states, states)) - states * np.eye(states))
    readout = ReadoutParameters(
        np.array([-1, 1, 1.5j][:states]), read_rates, np.eye(states), 0.125
    )
    # Ten blocks per round keep the start visible in the first wait's sums.
    blocks, pairs = np.full(13, 200_000), np.full(13, 180_000)
    start = np.eye(states)[0]
    sums = finite_sums(readout, ReadoutSchedule(transitions, start, blocks, pairs))

    fit = fit_readout_chain_t1(waits, ReadoutChainSums(sums, blocks, pairs))

    assert fit.status == (
        ReadoutChainStatus.TWO_STATE if states == 2 else ReadoutChainStatus.THREE_STATE
    )
    assert fit.thermal_populations["g"].estimate == pytest.approx(
        population.max(), abs=1e-5
    )
    # The sweep measures every twentieth point of the 241-point grid.
    np.testing.assert_allclose(fit.plot.dots, fit.plot.line[::20], atol=1e-5)
    assert fit.readout.noise_sigma == pytest.approx(0.25, rel=1e-6)


def test_irregular_three_state_waits_keep_acquisition_order_and_draw_slower_mode() -> (
    None
):
    waits, sums = _exact("irregular", "exact_three.json")
    fit = fit_readout_chain_t1(waits, sums)

    assert fit.status == ReadoutChainStatus.THREE_STATE
    assert fit.t1_us.estimate == pytest.approx(11.203018813, rel=1e-5)
    assert fit.t1b_us is not None
    assert fit.t1b_us.estimate == pytest.approx(17.687111275, rel=1e-5)
    assert fit.plot.single_decay is not None and fit.plot.single_decay[0] == "T1b"
    np.testing.assert_array_equal(fit.plot.waits_us, waits)
    assert fit.plot.line_waits_us[[0, -1]] == pytest.approx([2, 60])
    probabilities = fit.plot.transition_probabilities
    assert probabilities[1, 0, 1] > probabilities[2, 0, 1]
    np.testing.assert_allclose(probabilities[0], probabilities[3], atol=1e-6)


def test_seeded_estimates_and_standard_errors_match_prototype() -> None:
    fit = fit_readout_chain_t1(*_sampled("sampled"))
    expected = json.loads((_DATA / "reference.json").read_text(encoding="utf-8"))
    quantities = {
        "t1_us": fit.t1_us,
        **{f"p_{k}": v for k, v in fit.thermal_populations.items()},
    }
    assert fit.status == ReadoutChainStatus.TWO_STATE
    assert fit.converged
    for name, value in quantities.items():
        estimate, stderr = expected[name]
        # A 1e-4 squared Newton decrement permits a 0.01 displacement in
        # local information units. Compare two solves (up to 0.02 sigma).
        assert value.estimate == pytest.approx(estimate, abs=0.02 * stderr)
        # In this sweep 0.02 sigma changes the lifetime by ~3e-4 relative
        # and p_e by ~3.3e-4 relative. Allow 2e-3 for the squared inverse-rate
        # conversion and the change in the information evaluated on the curve.
        assert value.stderr == pytest.approx(stderr, rel=0.002)


def test_seeded_three_state_quantities_and_standard_errors_match_prototype() -> None:
    fit = fit_readout_chain_t1(*_sampled("sampled_three"))
    expected = json.loads((_DATA / "reference_three.json").read_text(encoding="utf-8"))

    assert fit.status == ReadoutChainStatus.THREE_STATE
    assert fit.converged
    assert fit.t1b_us is not None
    quantities = {
        "t1_us": fit.t1_us,
        "t1b_us": fit.t1b_us,
        **{f"p_{k}": v for k, v in fit.thermal_populations.items()},
    }
    for name, value in quantities.items():
        estimate, stderr = expected[name]
        # The 1e-4 decrement bounds each solve's local displacement to 0.01
        # information units; comparison of two stopped solutions allows 0.02.
        assert value.estimate == pytest.approx(estimate, abs=0.02 * stderr)
        # The largest 0.02-sigma lifetime shift here is ~0.4% relative. Allow
        # twice that for inverse-rate error propagation and margin for the
        # re-evaluated information matrix.
        assert value.stderr == pytest.approx(stderr, rel=0.02)


def test_curve_misfit_returns_quantities_and_large_residual() -> None:
    fit = fit_readout_chain_t1(*_sampled("misfit"))
    assert fit.j_per_dof > 3
    assert np.isfinite(fit.j_per_dof)
    assert 0 < fit.t1_us.estimate < 100
    assert 0 < fit.thermal_populations["e"].estimate < 0.5


def test_waits_far_beyond_t1_show_the_measured_correlation() -> None:
    waits = np.linspace(0, 72, 13)
    population = np.array([0.72, 0.28])
    # A 1.5% slow part keeps the correlation near 0.01 after 35 fitted lifetimes,
    # where the fitted curve is far below every error bar.
    survival = 0.985 * np.exp(-waits / 1.83) + 0.015 * np.exp(-waits / 200)
    transitions = population + survival[:, None, None] * (np.eye(2) - population)
    readout = ReadoutParameters(
        np.array([-1 + 0j, 1 + 0j]),
        0.02 * (np.ones((2, 2)) - 2 * np.eye(2)),
        np.eye(2),
        0.5,
    )
    blocks, pairs = np.full(13, 800_000), np.full(13, 720_000)
    sums = ReadoutChainSums(
        finite_sums(readout, ReadoutSchedule(transitions, population, blocks, pairs)),
        blocks,
        pairs,
    )

    fit = fit_readout_chain_t1(waits, sums)

    assert waits[-4] > 25 * fit.t1_us.estimate
    measured = readout_chain_correlation(sums).r
    np.testing.assert_allclose(fit.plot.dots[-4:], measured[-4:], atol=1e-6)
    # The standard error of a near-zero correlation is 1 / sqrt(independent pairs).
    # Consecutive blocks share a state for part of this sweep, hence the 10% margin.
    assert fit.plot.errors is not None
    np.testing.assert_allclose(fit.plot.errors[-4:], 1 / np.sqrt(800_000), rtol=0.1)


def test_unresolved_lifetime_has_finite_stderr_larger_than_estimate() -> None:
    fit = fit_readout_chain_t1(*_sampled("weak0"))
    assert 0 < fit.t1_us.estimate < fit.t1_us.stderr < np.inf


def test_nonconvergence_preserves_estimates_and_standard_errors() -> None:
    fit = fit_readout_chain_t1(*_sampled("nonconverged"))
    assert not fit.converged
    assert 0 < fit.t1_us.estimate < np.inf
    assert 0 < fit.t1_us.stderr < np.inf
    assert np.isfinite(fit.thermal_populations["e"].estimate)


def test_nonconverged_fit_plots_dots_near_the_measured_correlation() -> None:
    waits, sums = _sampled("nonconverged")
    plot = fit_readout_chain_t1(waits, sums).plot

    # The fitted correlation stays below 0.02, so the start correction is as small.
    correction = 2 * np.abs(plot.line).max()
    assert correction < 0.04
    measured = readout_chain_correlation(sums).r
    np.testing.assert_allclose(plot.dots, measured, rtol=0, atol=correction)
    # 48 blocks per wait and correlations near zero give 1 / sqrt(48).
    assert plot.errors is not None
    np.testing.assert_allclose(plot.errors, 1 / np.sqrt(48), rtol=0.1)


def test_rank_deficient_three_state_start_fails_without_two_state_fallback() -> None:
    waits = np.array([0.0, 5.0, 20.0])
    population = np.array([0.75, 0.25])
    decay = np.array([1.0, 0.5, 0.125])[:, None, None]
    transitions = population + decay * (np.eye(2) - population)
    blocks, pairs = np.full(3, 4096), np.full(3, 2048)
    readout = ReadoutParameters(
        np.array([-1.0, 1.0], dtype=np.complex128), np.zeros((2, 2)), np.eye(2), 0.125
    )
    rows = finite_sums(readout, ReadoutSchedule(transitions, population, blocks, pairs))
    # Shift Re(m² conj(m′)) at one wait. It raises the two-state residual
    # above detection without changing the rank-two three-state start equations.
    rows[1, 12] += 0.05 * pairs[1]
    sums = ReadoutChainSums(rows, blocks, pairs)

    with pytest.raises(
        AnalysisFailed, match="Three-state readout-chain T1 stage one:.*Prony"
    ):
        fit_readout_chain_t1(waits, sums)


def test_three_state_start_row_that_rounds_above_one_still_returns_estimates() -> None:
    waits = np.array([0.0, 10.0, 30.0])
    population = np.array([0.75, 0.25])
    decay = np.exp(-waits / 20)[:, None, None]
    transitions = population + decay * (np.eye(2) - population)
    blocks, pairs = np.full(3, 4096), np.full(3, 2048)
    readout = ReadoutParameters(
        np.array([-1.0, 1.0], dtype=np.complex128),
        np.array([[-0.02, 0.02], [0.1, -0.1]]),
        np.array([[0.99, 0.01], [0.02, 0.98]]),
        0.125,
    )
    rows = finite_sums(readout, ReadoutSchedule(transitions, population, blocks, pairs))
    # With this noise the two-state fit is rejected. One three-state starting row
    # has no probability to stay, and its two exits add up to one plus roundoff.
    rows += np.random.default_rng(126).normal(0, 30, rows.shape)

    fit = fit_readout_chain_t1(waits, ReadoutChainSums(rows, blocks, pairs))

    assert fit.status == ReadoutChainStatus.THREE_STATE
    assert np.isfinite([fit.t1_us.estimate, fit.t1_us.stderr, fit.j_per_dof]).all()


@pytest.mark.parametrize("defect", ["different_rounds", "partial_round"])
def test_counts_must_describe_equal_rounds_of_whole_blocks(defect: str) -> None:
    waits, sums = _exact("ordinary")
    blocks, pairs = sums.block_counts.copy(), sums.pair_counts.copy()
    pairs[0] += 1
    if defect == "partial_round":
        blocks[0] += 1
    with pytest.raises(ValueError, match="whole blocks per round and the same rounds"):
        fit_readout_chain_t1(
            waits, replace(sums, block_counts=blocks, pair_counts=pairs)
        )


@pytest.mark.parametrize(
    ("waits", "reason"),
    [
        ([-1.0, 2.0, 2.0], "nonnegative"),
        ([0.0, np.inf, 2.0], "finite waits"),
        ([0.0, 1.0, 0.0], "at least two positive waits"),
    ],
)
def test_invalid_waits_report_the_reason(waits: list[float], reason: str) -> None:
    sums = ReadoutChainSums(np.zeros((3, 49)), np.full(3, 8), np.full(3, 7))
    with pytest.raises(ValueError, match=reason):
        fit_readout_chain_t1(np.asarray(waits, dtype=np.float64), sums)
