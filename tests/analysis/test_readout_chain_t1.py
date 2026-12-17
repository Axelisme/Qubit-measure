"""Physical estimates and input checks at the readout-chain T1 entry point."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from zcu_tools.analysis.readout_chain_stats import ReadoutChainSums
from zcu_tools.analysis.readout_chain_t1 import (
    ReadoutChainT1Status,
    ReadoutChainT1Sweep,
    fit_readout_chain_t1,
)

_DATA = Path(__file__).with_name("readout_chain_t1_data")


def _exact(name: str) -> ReadoutChainT1Sweep:
    case = json.loads((_DATA / "exact.json").read_text(encoding="utf-8"))[name]
    waits = np.array(case["waits"], dtype=np.float64)
    return ReadoutChainT1Sweep(
        waits,
        ReadoutChainSums(
            np.array(case["sums"], dtype=np.float64),
            np.full(waits.size, case["blocks"], dtype=np.int64),
            np.full(waits.size, case["pairs"], dtype=np.int64),
        ),
    )


def _sampled(name: str) -> ReadoutChainT1Sweep:
    with np.load(_DATA / f"{name}.npz") as data:
        return ReadoutChainT1Sweep(
            data["waits"], ReadoutChainSums(data["sums"], data["blocks"], data["pairs"])
        )


def test_exact_two_state_sums_recover_thermal_relaxation_and_plot() -> None:
    sweep = _exact("ordinary")
    fit = fit_readout_chain_t1(sweep)

    assert fit.status == ReadoutChainT1Status.TWO_STATE
    assert fit.converged
    assert fit.f_detection.j < fit.f_detection.line
    assert fit.t1_us.estimate == pytest.approx(1 / 0.06, rel=1e-5)
    assert fit.thermal_populations["e"].estimate == pytest.approx(0.28, abs=1e-6)
    assert fit.readout.centers_iq["g"] == pytest.approx((0.31, 0.24), abs=1e-6)

    plot = fit.plot
    curve_at_waits = [
        np.interp(sweep.waits_us, plot.line_waits_us, line)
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
    sweep = _exact("irregular")
    fit = fit_readout_chain_t1(sweep)

    assert fit.status == ReadoutChainT1Status.TWO_STATE
    assert fit.t1_us.estimate == pytest.approx(1 / 0.06, rel=1e-5)
    assert fit.thermal_populations["e"].estimate == pytest.approx(0.28, abs=1e-6)
    assert fit.plot.line_waits_us[[0, -1]] == pytest.approx([2.0, 72.0])
    np.testing.assert_array_equal(fit.plot.waits_us, sweep.waits_us)
    # At 72 µs (second measured point) more g population has moved to e
    # than at 2 µs (third); the output rows are not sorted by wait.
    assert (
        fit.plot.transition_probabilities[1, 0, 1]
        > fit.plot.transition_probabilities[2, 0, 1]
    )
    assert fit.plot.transition_probabilities[0] == pytest.approx(
        fit.plot.transition_probabilities[3], abs=1e-6
    )


def test_seeded_estimates_and_standard_errors_match_prototype() -> None:
    fit = fit_readout_chain_t1(_sampled("sampled"))
    expected = json.loads((_DATA / "reference.json").read_text(encoding="utf-8"))
    quantities = {
        "t1_us": fit.t1_us,
        **{f"p_{k}": v for k, v in fit.thermal_populations.items()},
    }
    assert fit.status == ReadoutChainT1Status.TWO_STATE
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


def test_curve_misfit_returns_quantities_and_large_residual() -> None:
    fit = fit_readout_chain_t1(_sampled("misfit"))
    assert fit.j_per_dof > 3
    assert np.isfinite(fit.j_per_dof)
    assert 0 < fit.t1_us.estimate < 100
    assert 0 < fit.thermal_populations["e"].estimate < 0.5


def test_unresolved_lifetime_has_finite_stderr_larger_than_estimate() -> None:
    fit = fit_readout_chain_t1(_sampled("weak0"))
    assert 0 < fit.t1_us.estimate < fit.t1_us.stderr < np.inf


def test_nonconvergence_preserves_estimates_and_standard_errors() -> None:
    fit = fit_readout_chain_t1(_sampled("nonconverged"))
    assert not fit.converged
    assert 0 < fit.t1_us.estimate < np.inf
    assert 0 < fit.t1_us.stderr < np.inf
    assert np.isfinite(fit.thermal_populations["e"].estimate)


@pytest.mark.parametrize("defect", ["different_rounds", "partial_round"])
def test_counts_must_describe_equal_rounds_of_whole_blocks(defect: str) -> None:
    sweep = _exact("ordinary")
    blocks, pairs = sweep.sums.block_counts.copy(), sweep.sums.pair_counts.copy()
    pairs[0] += 1
    if defect == "partial_round":
        blocks[0] += 1
    with pytest.raises(ValueError, match="whole blocks per round and the same rounds"):
        fit_readout_chain_t1(
            replace(
                sweep, sums=replace(sweep.sums, block_counts=blocks, pair_counts=pairs)
            )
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
    sweep = ReadoutChainT1Sweep(
        np.array(waits, dtype=np.float64),
        ReadoutChainSums(np.zeros((3, 49)), np.full(3, 8), np.full(3, 7)),
    )
    with pytest.raises(ValueError, match=reason):
        fit_readout_chain_t1(sweep)
