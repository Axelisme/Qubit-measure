import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest
from zcu_tools.analysis._readout_chain_objective import SweepObjective
from zcu_tools.analysis._readout_chain_parameters import parameter_vector
from zcu_tools.analysis.readout_chain_fit import (
    ReadoutChainBounds,
    ReadoutChainSweep,
    fisher_errors,
    fit_readout_chain,
    whiten_n90,
)
from zcu_tools.analysis.readout_chain_model import (
    ReadoutChainParams,
    WaitRates,
    expected_n90,
)


def _parameters(p: list[float]) -> ReadoutChainParams:
    return ReadoutChainParams(
        g_iq=(p[0], p[1]),
        e_iq=(p[2], p[3]),
        f_iq=(p[4], p[5]),
        ge_sigma=p[6],
        f_sigma=p[7],
        during_readout=(p[8], p[9], p[10], p[11], p[12], p[13]),
        after_readout=(p[14], p[15], p[16], p[17], p[18], p[19]),
        wait_rates=WaitRates(p[20], p[21], p[22], p[23]),
    )


@dataclass(frozen=True)
class _Sample:
    sweep: ReadoutChainSweep
    bounds: ReadoutChainBounds
    weight_at: ReadoutChainParams
    solution: ReadoutChainParams
    estimates: list[float]
    se: list[float]
    up_rate_profile_information: float
    cost: float


@pytest.fixture
def sample() -> _Sample:
    reference = json.loads(
        Path(__file__).with_name("readout_chain_fit_reference.json").read_text()
    )
    return _Sample(
        sweep=ReadoutChainSweep(
            np.array(reference["waits_us"]),
            np.array(reference["n90"]),
            np.array(reference["cycle_counts"]),
        ),
        bounds=ReadoutChainBounds(
            _parameters(reference["lower"]), _parameters(reference["upper"])
        ),
        weight_at=_parameters(reference["weight_at"]),
        solution=_parameters(reference["solution"]),
        estimates=reference["estimates"],
        se=reference["se"],
        up_rate_profile_information=reference["up_rate_profile_information"],
        cost=reference["cost"],
    )


@pytest.mark.parametrize("point", ["two-state", "three-state", "zero-up-rate"])
def test_analytic_residual_jacobian_matches_complex_step(
    sample: _Sample, point: str
) -> None:
    vector = parameter_vector(sample.weight_at)
    free = np.ones_like(vector, dtype=bool)
    if point == "two-state":
        free[[4, 5, 7, 9, 11, 12, 13, 15, 17, 18, 19, 22, 23]] = False
        vector[~free] = 0.0
    elif point == "zero-up-rate":
        vector[20] = 0.0
    objective = SweepObjective(
        sample.sweep.waits_us,
        sample.sweep.n90_means,
        whiten_n90(sample.sweep, sample.weight_at),
        vector,
        free,
    )
    u = vector[free]
    analytic = objective.analytic_jacobian(u)
    h = 1e-30
    complex_step = np.column_stack(
        [
            objective.complex_step_residual(u + 1j * h * axis).imag / h
            for axis in np.eye(u.size)
        ]
    )

    relative = np.linalg.norm(analytic - complex_step, axis=0) / np.linalg.norm(
        complex_step, axis=0
    )
    assert relative.max() < 1e-6


def test_whitening_matches_research_long_run_metric(sample: _Sample) -> None:
    whitener = whiten_n90(sample.sweep, sample.weight_at)
    observed = sample.sweep.n90_means - expected_n90(
        sample.sweep.waits_us, sample.solution
    )
    weighted = whitener @ observed[..., None]

    # A whitened norm, not a particular eigenbasis, defines the metric.
    assert float(np.sum(weighted**2)) == pytest.approx(sample.cost, rel=1e-8)


@pytest.mark.parametrize("states", [2, 3])
def test_whitening_keeps_serial_variance_for_nearly_isolated_states(
    states: int,
) -> None:
    switch = 1e-22
    f_switch = switch if states == 3 else 0.0
    params = ReadoutChainParams(
        g_iq=(-1.0, 0.0),
        e_iq=(1.0, 0.0),
        f_iq=(0.0, 1.0),
        ge_sigma=0.5,
        f_sigma=0.5,
        during_readout=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        after_readout=(switch, f_switch, switch, f_switch, f_switch, f_switch),
        wait_rates=WaitRates(0.0, 0.0, 0.0, 0.0),
    )
    sweep = ReadoutChainSweep(np.zeros(1), np.zeros((1, 90)), np.ones(1, dtype=int))

    weights = whiten_n90(sweep, params)[0]

    # The first I sample has state-signal variance 2/states. Each cycle
    # has 16 transitions, so lag-one correlation is (1 - states*switch)**16.
    # Use the leading term of the two-sided geometric sum at this tiny rate.
    variance = np.sum(np.linalg.inv(weights)[0] ** 2)
    assert variance == pytest.approx(4 / (states**2 * 16 * switch), rel=1e-6)


@pytest.mark.parametrize("offset_in_se", [0.0, 4.0])
def test_lm_reaches_the_research_solution(sample: _Sample, offset_in_se: float) -> None:
    start = replace(
        sample.solution,
        wait_rates=replace(
            sample.solution.wait_rates,
            ge=sample.solution.wait_rates.ge + offset_in_se * sample.se[2],
        ),
    )
    whitener = whiten_n90(sample.sweep, sample.weight_at)

    fit = fit_readout_chain(sample.sweep, start, sample.bounds, whitener=whitener)

    assert fit.newton_decrement < 0.01
    assert abs(fit.estimates.t1_us - sample.estimates[0]) < 0.1 * sample.se[0]
    assert (
        abs(fit.estimates.thermal_e_population - sample.estimates[1])
        < 0.1 * sample.se[1]
    )


def test_lm_reaches_a_nearby_bound_before_declaring_convergence(
    sample: _Sample,
) -> None:
    start = sample.solution
    limit = start.wait_rates.ge + 1e-9
    upper = replace(start, wait_rates=replace(start.wait_rates, ge=limit))
    truth = replace(
        start, wait_rates=replace(start.wait_rates, ge=start.wait_rates.ge * 2)
    )
    sweep = replace(sample.sweep, n90_means=expected_n90(sample.sweep.waits_us, truth))

    # The unconstrained update is large, but the feasible step is tiny.
    # Stopping on the clipped update would report the interior start.
    fit = fit_readout_chain(sweep, start, ReadoutChainBounds(start, upper))

    assert fit.parameters.wait_rates.ge == pytest.approx(limit, rel=0.0, abs=1e-12)
    assert fit.newton_decrement < 0.01


def test_fisher_matches_research_errors_and_profile_information(
    sample: _Sample,
) -> None:
    whitener = whiten_n90(sample.sweep, sample.weight_at)

    fisher = fisher_errors(
        sample.sweep, sample.solution, sample.bounds, whitener=whitener
    )

    errors = fisher.standard_errors
    np.testing.assert_allclose(
        [errors.t1_us, errors.thermal_e_population, errors.up_rate, errors.down_rate],
        sample.se,
        rtol=1e-7,
    )
    assert fisher.parameter_standard_errors.wait_rates.ge == pytest.approx(
        sample.se[2], rel=1e-7
    )
    assert fisher.up_rate_profile_information == pytest.approx(
        sample.up_rate_profile_information, rel=1e-7
    )


def test_fisher_does_not_report_precision_on_undefined_relaxation(
    sample: _Sample,
) -> None:
    params = replace(
        sample.solution, wait_rates=replace(sample.solution.wait_rates, ge=0, eg=0)
    )
    fisher = fisher_errors(sample.sweep, params, ReadoutChainBounds(params, params))

    assert np.isnan(fisher.standard_errors.t1_us)
    assert np.isnan(fisher.standard_errors.thermal_e_population)
    assert fisher.parameter_standard_errors.wait_rates.ge == 0.0
    assert fisher.up_rate_profile_information is None
