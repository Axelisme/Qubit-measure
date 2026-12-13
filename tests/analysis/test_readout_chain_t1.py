"""Fit physically generated sweeps through the public analysis entry point."""

import json
from dataclasses import replace
from pathlib import Path
from typing import TypedDict

import numpy as np
import pytest
from zcu_tools.analysis import readout_chain_t1
from zcu_tools.analysis._readout_chain_gmm import Real
from zcu_tools.analysis._readout_chain_t1_model import fit_states
from zcu_tools.analysis._readout_chain_t1_profiles import fit_intervals
from zcu_tools.analysis.failure import AnalysisFailed
from zcu_tools.analysis.readout_chain_stats import ReadoutChainSums
from zcu_tools.analysis.readout_chain_t1 import (
    IntervalBound,
    IntervalEstimate,
    ReadoutChainT1Fit,
    ReadoutChainT1Status,
    ReadoutChainT1Sweep,
    fit_readout_chain_t1,
)

_DATA = Path(__file__).with_name("readout_chain_t1_data")


def _exact(name: str, *, file: str = "exact.json") -> ReadoutChainT1Sweep:
    case = json.loads((_DATA / file).read_text(encoding="utf-8"))[name]
    waits = np.array(case["waits"], dtype=np.float64)
    return ReadoutChainT1Sweep(
        waits,
        ReadoutChainSums(
            np.array(case["sums"], dtype=np.float64),
            np.full(len(waits), case["blocks"], dtype=np.int64),
            np.full(len(waits), case["pairs"], dtype=np.int64),
        ),
    )


def _sampled(name: str, take: slice = slice(None)) -> ReadoutChainT1Sweep:
    with np.load(_DATA / f"{name}.npz") as data:
        return ReadoutChainT1Sweep(
            data["waits"][take],
            ReadoutChainSums(
                data["sums"][take], data["blocks"][take], data["pairs"][take]
            ),
        )


def test_converged_zero_wait_fit_matches_pre_retry_reference() -> None:
    fit = fit_readout_chain_t1(_sampled("two_state_false_crossing"))

    assert fit.status == ReadoutChainT1Status.TWO_STATE
    assert fit.states == 2 and fit.converged
    assert fit.j == pytest.approx(1494.432283206388, rel=1e-9)
    assert fit.dof == 1478
    assert fit.j_line == pytest.approx(1651.728, abs=0.001)
    assert fit.j < fit.j_line
    t1, p_e = fit.t1_us, fit.thermal_populations["e"]
    assert t1.bound == p_e.bound == IntervalBound.TWO_SIDED_68
    assert (t1.estimate, t1.low, t1.high) == pytest.approx(
        (49.93650559230329, 49.30325282350128, 50.58774353728186), rel=1e-9
    )
    assert (p_e.estimate, p_e.low, p_e.high) == pytest.approx(
        (0.05030993850358073, 0.04943649045866836, 0.05102857204970421), rel=1e-9
    )


@pytest.mark.parametrize("jitter_us", [0.0, 2e-10], ids=["regular", "roundoff"])
def test_zero_wait_retry_can_prevent_false_three_state_detection(
    jitter_us: float,
) -> None:
    sweep = _sampled("two_state_retry_204")
    # The full axis passes the spacing tolerance even though the two steps
    # adjacent to the perturbed point differ by twice this offset.
    sweep.waits_us[2] += jitter_us
    fit = fit_readout_chain_t1(sweep)

    assert fit.status == ReadoutChainT1Status.TWO_STATE
    assert fit.states == 2 and fit.converged
    assert fit.j == pytest.approx(1482.92, abs=0.02)
    assert fit.j < fit.j_line


def test_positive_waits_keep_stationary_weights_and_profile_interval() -> None:
    fit = fit_readout_chain_t1(_sampled("two_state_false_crossing", slice(1, None)))

    assert fit.status == ReadoutChainT1Status.TWO_STATE
    assert fit.j == pytest.approx(1441.091, abs=0.01)
    assert fit.t1_us.bound == IntervalBound.TWO_SIDED_68
    assert (fit.t1_us.estimate, fit.t1_us.low, fit.t1_us.high) == pytest.approx(
        (49.9638, 49.3090, 50.6316), abs=0.005
    )


@pytest.mark.parametrize(("name", "rate"), [("ordinary", 0.06), ("fast", 9.8)])
def test_exact_two_state_sweep_recovers_physical_parameters(
    name: str, rate: float
) -> None:
    fit = fit_readout_chain_t1(_exact(name))
    assert fit.states == 2
    assert fit.status == ReadoutChainT1Status.TWO_STATE
    assert fit.converged
    assert fit.two_state_converged is None
    assert fit.j < fit.j_line
    assert fit.dof == 48 * 13 - 10
    assert fit.t1_us.estimate == pytest.approx(1 / rate, rel=1e-6)
    assert fit.thermal_populations["e"].estimate == pytest.approx(0.28, rel=1e-6)
    assert fit.thermal_populations["g"].estimate == pytest.approx(0.72, rel=1e-6)
    assert fit.wait_rates_per_us == pytest.approx(
        {"ge": 0.28 * rate, "eg": 0.72 * rate}, rel=1e-6
    )
    assert fit.readout.centers_iq["g"] == pytest.approx((0.31, 0.24), rel=1e-6)
    assert fit.readout.centers_iq["e"] == pytest.approx((1.17, -0.63), rel=1e-6)
    assert fit.readout.during_readout == pytest.approx(
        {"ge": 0.16, "eg": 0.08}, rel=1e-6
    )
    assert fit.readout.after_readout == pytest.approx(
        {"ge": 0.07, "eg": 0.06}, rel=1e-6
    )
    assert fit.readout.noise_sigma == pytest.approx(np.sqrt(0.37 / 2), rel=1e-6)
    assert fit.t1b_us is None and fit.t1b_share is None
    assert not fit.t1_order_uncertain and not fit.ef_not_separable


def test_exact_three_state_sweep_recovers_parameters_with_thermal_labels() -> None:
    fit = fit_readout_chain_t1(_exact("ordinary", file="exact_three.json"))
    assert fit.states == 3
    assert fit.status == ReadoutChainT1Status.THREE_STATE
    assert fit.converged and fit.j < fit.j_line
    assert fit.dof == 48 * 13 - 23
    # Source ordering is f, g, e. The large-amplitude mode is also the longer one.
    assert {k: v.estimate for k, v in fit.thermal_populations.items()} == pytest.approx(
        {"g": 0.57, "e": 0.26, "f": 0.17}, rel=1e-6
    )
    assert fit.t1_us.estimate == pytest.approx(31.584990537054086, rel=1e-6)
    assert fit.t1b_us is not None
    assert fit.t1b_us.estimate == pytest.approx(14.85014890070525, rel=1e-6)
    assert fit.t1b_share == pytest.approx(0.3888907050, rel=1e-6)
    assert fit.wait_rates_per_us == pytest.approx(
        {
            "ge": 0.022 * 0.26 / 0.83,
            "eg": 0.022 * 0.57 / 0.83,
            "gf": 0.031 * 0.17 / 0.74,
            "fg": 0.031 * 0.57 / 0.74,
            "ef": 0.046 * 0.17 / 0.43,
            "fe": 0.046 * 0.26 / 0.43,
        },
        rel=1e-6,
    )
    for label, center in {
        "g": (0.62, -0.45),
        "e": (1.0, 1.3),
        "f": (-0.8, 0.4),
    }.items():
        assert fit.readout.centers_iq[label] == pytest.approx(center, rel=1e-6)
    assert fit.readout.during_readout == pytest.approx(
        {"ge": 0.05, "eg": 0.06, "gf": 0.04, "fg": 0.03, "ef": 0.02, "fe": 0.04},
        rel=1e-6,
    )
    assert fit.readout.after_readout == pytest.approx(
        {"ge": 0.03, "eg": 0.01, "gf": 0.015, "fg": 0.02, "ef": 0.025, "fe": 0.01},
        rel=1e-6,
    )
    assert fit.readout.noise_sigma == pytest.approx(0.2, rel=1e-6)
    assert fit.plot.single_decay is not None
    assert fit.plot.single_decay[0] == "T1"


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("spacing", "evenly spaced"),
        ("few", "three positive"),
        ("rounds", "same rounds"),
        ("remainder", "whole blocks"),
        ("nonfinite", "finite means"),
        ("no_pairs", "at least one adjacent pair"),
        ("variance", "positive, finite IQ variance"),
    ],
)
def test_invalid_sweep_is_rejected_before_fitting(defect: str, message: str) -> None:
    sweep = _exact("ordinary")
    take = slice(0, 3) if defect == "few" else slice(None)
    counts = sweep.sums.pair_counts[take].copy()
    values = sweep.sums.sums[take].copy()
    waits = sweep.waits_us[take].copy()
    if defect == "spacing":
        waits[-1] += 1
    elif defect == "rounds":
        counts[-1] -= 1
    elif defect == "remainder":
        counts[:] -= 1
    elif defect == "nonfinite":
        values[0, 0] = np.nan
    elif defect == "no_pairs":
        counts[:] = 0
    elif defect == "variance":
        values[-1] = 0

    invalid = ReadoutChainT1Sweep(
        waits, ReadoutChainSums(values, sweep.sums.block_counts[take], counts)
    )
    with pytest.raises(ValueError, match=message):
        fit_readout_chain_t1(invalid)


def test_internal_wait_derivative_overflow_is_a_failed_fit() -> None:
    sweep = _exact("ordinary")
    # The input is finite and evenly spaced, but the derivative's rate-times-wait
    # factor overflows at sufficiently large waits.
    sweep = ReadoutChainT1Sweep(sweep.waits_us * 1e306, sweep.sums)
    with (
        np.errstate(over="ignore", invalid="ignore"),
        pytest.raises(AnalysisFailed, match="two-state fit failed"),
    ):
        fit_readout_chain_t1(sweep)


def test_unusable_three_state_wait_probabilities_preserve_the_two_state_fit() -> None:
    sweep = _exact("ordinary", file="exact_three.json")
    # At these finite waits the matrix exponential for the three-state model
    # loses stochasticity; the closed-form two-state transitions still work.
    sweep = ReadoutChainT1Sweep(sweep.waits_us * 1e50, sweep.sums)
    with np.errstate(over="ignore", invalid="ignore"):
        fit = fit_readout_chain_t1(sweep)
    assert fit.status == ReadoutChainT1Status.THREE_STATE_FAILED
    assert fit.states == 2
    assert fit.j > fit.j_line


def test_exact_sweep_returns_two_sided_intervals_and_complementary_populations() -> (
    None
):
    fit = fit_readout_chain_t1(_exact("ordinary"))
    excited = fit.thermal_populations["e"]
    ground = fit.thermal_populations["g"]
    reference = json.loads((_DATA / "reference.json").read_text(encoding="utf-8"))
    _assert_profile(fit.t1_us, reference["t1_us"])
    e_low, e_high = _assert_profile(excited, reference["p_e"])
    assert ground.bound == IntervalBound.TWO_SIDED_68
    assert ground.low == pytest.approx(1 - e_high)
    assert ground.high == pytest.approx(1 - e_low)


class _ReferenceEndpoint(TypedDict):
    reference: float
    band: list[float]


def _assert_profile(
    interval: IntervalEstimate, reference: list[_ReferenceEndpoint]
) -> tuple[float, float]:
    assert interval.bound == IntervalBound.TWO_SIDED_68
    assert interval.low is not None and interval.high is not None
    assert interval.low < interval.estimate < interval.high
    for endpoint, target in zip((interval.low, interval.high), reference, strict=True):
        ref = target["reference"]
        band = target["band"]
        # The band brackets endpoints with independently profiled ΔJ in [0.999, 1.001].
        assert band[0] <= endpoint <= band[1]
        assert abs(endpoint - ref) <= 0.01 * abs(ref - interval.estimate)
    return interval.low, interval.high


def test_three_state_profiles_match_independent_criterion_endpoints() -> None:
    fit = fit_readout_chain_t1(_exact("ordinary", file="exact_three.json"))
    assert fit.t1_us.bound == IntervalBound.TWO_SIDED_68
    assert fit.t1b_us is not None
    reference = json.loads((_DATA / "reference_three.json").read_text(encoding="utf-8"))
    _assert_profile(fit.t1_us, reference["t1_us"])
    _assert_profile(fit.t1b_us, reference["t1b_us"])
    for label, interval in fit.thermal_populations.items():
        _assert_profile(interval, reference[label])
    assert not fit.t1_order_uncertain


def test_three_state_fit_reprofiles_after_finding_a_lower_criterion() -> None:
    with np.load(_DATA / "off_x0.1_06.npz") as data:
        sums = ReadoutChainSums(data["sums"], data["blocks"], data["pairs"])
    waits = np.arange(0.0, 77.5, 2.5, dtype=np.float64)
    fit = fit_readout_chain_t1(ReadoutChainT1Sweep(waits, sums))

    assert fit.status == ReadoutChainT1Status.THREE_STATE
    excited = fit.thermal_populations["e"]
    assert (fit.j, excited.low) == (
        pytest.approx(1365.722, abs=0.01),
        pytest.approx(0.248371, abs=0.0001),
    )
    assert excited.bound == IntervalBound.TWO_SIDED_68
    assert fit.converged


def test_profile_keeps_trials_from_the_other_side_of_a_failed_interval() -> None:
    sweep = _exact("ordinary", file="exact_three.json")
    fit = fit_states(sweep.waits_us, sweep.sums, 3, lambda: None)
    start = fit.x.copy()
    start[-3:] = [0.1, 0.2, 0.3]
    rate = start.size - 3
    width = np.full(start.size, 1e-6)
    width[rate] = 0.05

    # Only one relaxation coordinate can move appreciably. Increasing it
    # shortens the lifetime but fails numerically. Decreasing it can find
    # J below 0.1 even though that endpoint cannot be reported.
    def residual(x: Real) -> Real:
        u = (x[rate] - start[rate]) / width[rate]
        if u > 0.01:
            raise ArithmeticError("criterion unavailable at shorter lifetimes")
        r = x - start
        r[rate] = 0.2 * u
        return np.r_[r, 1 - u**2]

    def jacobian(x: Real) -> Real:
        jac = np.vstack((np.eye(start.size), np.zeros(start.size)))
        jac[rate, rate] = 0.2 / width[rate]
        jac[-1, rate] = -2 * (x[rate] - start[rate]) / width[rate] ** 2
        return jac

    criterion = replace(
        fit,
        x=start,
        bounds=(start - width, start + width),
        j=1.0,
        residual=residual,
        jacobian=jacobian,
    )
    labels = dict(zip("gef", np.argsort(-fit.schedule.initial), strict=True))
    intervals = fit_intervals(criterion, labels, primary=0, max_wait=60.0)

    assert intervals.t1.bound == IntervalBound.NOT_DETERMINED
    assert intervals.lowest_trial is not None and intervals.lowest_trial.j < 0.1


def test_lifetime_profiles_keep_the_branch_when_amplitude_order_changes() -> None:
    fit = fit_readout_chain_t1(_exact("swapped", file="exact_three.json"))
    assert fit.status == ReadoutChainT1Status.THREE_STATE
    assert fit.t1_order_uncertain and fit.t1b_us is not None
    assert fit.t1_us.bound == fit.t1b_us.bound == IntervalBound.TWO_SIDED_68
    assert fit.t1_us.high is not None and fit.t1b_us.low is not None
    assert fit.t1_us.high < fit.t1b_us.low
    assert fit.plot.single_decay is not None and fit.plot.single_decay[0] == "T1b"


def test_unpopulated_f_and_long_second_mode_report_one_sided_bounds() -> None:
    fit = fit_readout_chain_t1(_exact("weak", file="exact_three.json"))
    assert fit.status == ReadoutChainT1Status.THREE_STATE
    assert fit.converged is True
    assert fit.two_state_converged is True
    f = fit.thermal_populations["f"]
    assert f.bound == IntervalBound.UPPER_95
    assert f.low is None and f.high is not None and f.estimate < f.high
    assert fit.t1b_us is not None
    assert fit.t1b_us.bound in (IntervalBound.LOWER_95, IntervalBound.NOT_DETERMINED)
    assert fit.t1b_us.high is None
    if fit.t1b_us.bound == IntervalBound.LOWER_95:
        assert fit.t1b_us.low is not None and 0 < fit.t1b_us.low < fit.t1b_us.estimate
    else:
        assert fit.t1b_us.low is None


@pytest.mark.parametrize(("name", "uncertain"), [("tied", True), ("ordinary", False)])
def test_ef_labels_warn_when_thermal_populations_cannot_be_separated(
    name: str, uncertain: bool
) -> None:
    fit = fit_readout_chain_t1(_exact(name, file="exact_three.json"))
    assert fit.status == ReadoutChainT1Status.THREE_STATE
    assert fit.ef_not_separable is uncertain


@pytest.mark.parametrize(
    ("name", "bound"),
    [("long", IntervalBound.LOWER_95), ("fast", IntervalBound.UPPER_95)],
)
def test_open_profiles_report_only_the_available_limit(
    name: str, bound: IntervalBound
) -> None:
    interval = fit_readout_chain_t1(_exact(name)).t1_us
    assert interval.bound == bound
    if bound == IntervalBound.LOWER_95:
        assert interval.low is not None and 0 < interval.low < interval.estimate
        assert interval.high is None
    else:
        assert interval.low is None
        assert interval.high is not None and interval.estimate < interval.high < 1


def test_plot_rescales_points_and_propagates_sampling_error() -> None:
    sweep = _exact("ordinary")
    plot = fit_readout_chain_t1(sweep).plot
    reference = json.loads((_DATA / "reference.json").read_text(encoding="utf-8"))[
        "plot"
    ]
    np.testing.assert_array_equal(plot.waits_us, sweep.waits_us)
    assert plot.line_waits_us.shape == (241,)
    np.testing.assert_allclose(plot.line_waits_us[[0, -1]], sweep.waits_us[[0, -1]])
    amplitude = reference["amplitude"]
    np.testing.assert_allclose(
        plot.line, amplitude * np.exp(-0.06 * plot.line_waits_us), rtol=1e-6
    )
    np.testing.assert_allclose(
        plot.dots, amplitude * np.exp(-0.06 * sweep.waits_us), rtol=1e-6
    )
    assert plot.errors is not None
    assert plot.errors.shape == sweep.waits_us.shape
    np.testing.assert_allclose(
        plot.errors[reference["samples"]], reference["errors"], rtol=1e-6
    )
    assert plot.single_decay is None


def test_two_state_fit_observes_thread_cpu_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The synchronous API takes a budget, not a clock; replace the external time source.
    ticks = iter((9.0, 9.5))
    monkeypatch.setattr(readout_chain_t1, "thread_time", lambda: next(ticks, 11.0))
    with pytest.raises(AnalysisFailed, match="thread CPU time limit"):
        fit_readout_chain_t1(_exact("ordinary"), cpu_time_limit_s=1.0)


def _fits_with_full_and_minimum_cpu_budget(
    sweep: ReadoutChainT1Sweep, monkeypatch: pytest.MonkeyPatch
) -> tuple[ReadoutChainT1Fit, ReadoutChainT1Fit]:
    ticks = 0
    budget = None

    def clock() -> float:
        nonlocal ticks
        ticks += 1
        return float(budget is not None and ticks > budget)

    # Find the boundary by observable outcomes, without freezing optimizer iterations.
    monkeypatch.setattr(readout_chain_t1, "thread_time", clock)
    fit = fit_readout_chain_t1(sweep, cpu_time_limit_s=1.0)
    fitting_ticks = ticks
    low, high = 1, fitting_ticks
    while low < high:
        budget = (low + high) // 2
        ticks = 0
        try:
            fit_readout_chain_t1(sweep, cpu_time_limit_s=1.0)
        except AnalysisFailed:
            low = budget + 1
        else:
            high = budget

    budget, ticks = low, 0
    return fit, fit_readout_chain_t1(sweep, cpu_time_limit_s=1.0)


@pytest.mark.parametrize("during_retry", [False, True])
def test_cpu_budget_after_two_state_fit_returns_that_fit(
    monkeypatch: pytest.MonkeyPatch, during_retry: bool
) -> None:
    sweep = (
        _sampled("two_state_retry_204")
        if during_retry
        else _exact("ordinary", file="exact_three.json")
    )
    full, fit = _fits_with_full_and_minimum_cpu_budget(sweep, monkeypatch)
    assert full.states == (2 if during_retry else 3) and full.converged
    assert fit.status == ReadoutChainT1Status.THREE_STATE_FAILED
    assert fit.two_state_converged is None
    assert fit.states == 2 and fit.dof == 48 * len(sweep.waits_us) - 10
    assert fit.j > fit.j_line
    assert fit.t1_us.estimate > 0 and set(fit.thermal_populations) == {"g", "e"}
    assert fit.t1b_us is None and fit.plot.single_decay is None
    assert not fit.t1_order_uncertain and not fit.ef_not_separable


def test_nonconverged_retry_preserves_the_original_two_state_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    full, original = _fits_with_full_and_minimum_cpu_budget(
        _sampled("two_state_retry_294"), monkeypatch
    )

    assert full.status == original.status == ReadoutChainT1Status.TWO_STATE
    assert full.converged is original.converged is False
    assert full.j == original.j
    assert full.t1_us == original.t1_us
    assert full.thermal_populations == original.thermal_populations
    assert full.wait_rates_per_us == original.wait_rates_per_us
    assert full.readout == original.readout


def test_unavailable_plot_covariance_preserves_fit_and_wall_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wall = 10.0

    def covariance_unavailable(*_args: object) -> None:
        nonlocal wall
        wall += 5.0
        raise np.linalg.LinAlgError("Unresolved stationary covariance")

    # No public injection for a plotting-only covariance fault or the wall clock.
    monkeypatch.setattr(
        readout_chain_t1, "long_run_covariances", covariance_unavailable
    )
    monkeypatch.setattr(readout_chain_t1, "perf_counter", lambda: wall)
    fit = fit_readout_chain_t1(_exact("ordinary"))
    assert fit.t1_us.bound == IntervalBound.TWO_SIDED_68
    assert fit.plot.errors is None
    assert np.isfinite(fit.plot.dots).all() and np.isfinite(fit.plot.line).all()
    assert fit.elapsed_s == 5.0
