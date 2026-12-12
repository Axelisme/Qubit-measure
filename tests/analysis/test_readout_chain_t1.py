"""Fit physically generated sweeps through the public analysis entry point."""

import json
from pathlib import Path
from typing import TypedDict

import numpy as np
import pytest
from zcu_tools.analysis import readout_chain_t1
from zcu_tools.analysis.failure import AnalysisFailed
from zcu_tools.analysis.readout_chain_stats import ReadoutChainSums
from zcu_tools.analysis.readout_chain_t1 import (
    IntervalBound,
    IntervalEstimate,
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
            np.full(len(waits), case["blocks"], dtype=np.int64),
            np.full(len(waits), case["pairs"], dtype=np.int64),
        ),
    )


@pytest.mark.parametrize(("name", "rate"), [("ordinary", 0.06), ("fast", 9.8)])
def test_exact_two_state_sweep_recovers_physical_parameters(
    name: str, rate: float
) -> None:
    fit = fit_readout_chain_t1(_exact(name))
    assert fit.states == 2
    assert fit.status == ReadoutChainT1Status.TWO_STATE
    assert fit.converged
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
