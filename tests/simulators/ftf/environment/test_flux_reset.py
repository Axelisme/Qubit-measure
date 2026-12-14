"""Reset physics through synthetic program templates and the public FTF/Engine seam.

These two-state checks validate flux reset and park relaxation, not basis
convergence or nonadiabatic accuracy for a physical device.
"""

import numpy as np
import pytest
from numpy.typing import NDArray
from zcu_tools.simulate import routing
from zcu_tools.simulate.baths import H_OVER_K
from zcu_tools.simulate.boundary import (
    PointTimeline,
    PulseEnvelope,
    PulseEvent,
    ReadoutWindow,
    TimelineTemplate,
)
from zcu_tools.simulate.evolution import Engine
from zcu_tools.simulators.ftf.config import FTFSettings, parse_ftf
from zcu_tools.simulators.ftf.environment import (
    FTFModelFacts,
    FTFTemplatePlan,
    plan_template,
)

from tests.core._simulation import TIME_BASE, single_point_template, ticks
from tests.program._profiles import profile_soccfg
from tests.simulators.ftf.config._data import ftf_document
from tests.simulators.ftf.environment._templates import snapshot

pytestmark = pytest.mark.sim


def reset_settings(*, delay_ns: float = 0.0) -> FTFSettings:
    """Isolate F1's two-state reset, with quasiparticle loss away from half flux."""
    base = parse_ftf(ftf_document()).model_dump(mode="json")
    return parse_ftf(
        {
            **base,
            "chip": {
                **base["chip"],
                "f1": {
                    "ej_ghz": 3.0,
                    "ec_ghz": 0.8,
                    "el_ghz": 0.6,
                    "q_cap": 1e6,
                    "xqp": 1e-3,
                },
                "g_f1_coupler_ghz": 0.0,
                "g_f2_coupler_ghz": 0.0,
                "g_f1_f2_ghz": 0.0,
                "temperature_k": 0.05,
            },
            "drift": None,
            "dc_bias": {
                **base["dc_bias"],
                "offset_phi0": {"f1": 0.5, "coupler": 0.2, "f2": 0.4},
            },
            "flux_lines": {
                "f1": {
                    "name": "reset",
                    "gen_ch": 4,
                    "flux_phi0_per_gain": 1.0,
                    "delay_ns": delay_ns,
                }
            },
            "numerics": {
                **base["numerics"],
                "truncation": {
                    "f1": {"levels": 2, "native_cutoff": 24},
                    "coupler": {"levels": 1, "charge_cutoff": 3},
                    "f2": {"levels": 1, "native_cutoff": 8},
                    "retained_levels": 2,
                },
            },
        }
    )


def reset_template(
    hold_ns: float,
    *,
    sudden: bool = False,
    settling_ns: float = 0.0,
    observe_park: bool = False,
) -> TimelineTemplate:
    """Ramp for 8 ns, park at f1=0.4, then return to 0.5.

    Put the observation just before the return when measuring the park state.
    Otherwise observe after return and settling. The sudden control jumps to
    park at t=0 and back after the corresponding ramp-and-hold interval.
    """
    ramp_ns = 8.0
    end_ns = 2 * ramp_ns + hold_ns
    times = np.arange(0, end_ns + 1, 2)
    ramp_fraction = np.minimum(np.minimum(times, end_ns - times) / ramp_ns, 1)
    values = (1 - np.cos(np.pi * ramp_fraction)) / 2
    envelope = None if sudden else PulseEnvelope(2688, tuple(values.astype(complex)))
    end_us = end_ns / 1000
    flux = PulseEvent(4, ticks(0.0), ticks(end_us), 0.0, 0.0, -0.1, envelope)
    readout_ns = ramp_ns + hold_ns if observe_park else end_ns + settling_ns
    readout_ticks = ticks(readout_ns / 1000)
    readout = PulseEvent(0, readout_ticks, ticks(0.008), 6000.0, 0.0, 0.1)
    window = ReadoutWindow(
        0, 0, 4, TIME_BASE.period_ticks(1000.0), (readout_ticks,), (6000.0,), (0.0,)
    )
    return single_point_template(
        PointTimeline(
            (),
            (flux, readout),
            (window,),
            max(ticks(end_us), readout_ticks + ticks(0.008)),
            time_base=TIME_BASE,
        )
    )


def plan_reset(
    settings: FTFSettings, facts: FTFModelFacts, template: TimelineTemplate
) -> FTFTemplatePlan:
    return plan_template(
        settings,
        snapshot(),
        template,
        soccfg=profile_soccfg("ftf"),
        facts=facts,
        time_base=TIME_BASE,
    )


def evolve_reset(
    settings: FTFSettings,
    facts: FTFModelFacts,
    hold_ns: float,
    *,
    sudden: bool = False,
    observe_park: bool = False,
) -> NDArray[np.complex128]:
    """Return the observation density in the snapshot's DC energy basis."""
    plan = plan_reset(
        settings,
        facts,
        reset_template(hold_ns, sudden=sudden, observe_park=observe_park),
    )
    engine = Engine(1)
    try:
        return routing.evolve(engine, plan.source, (plan.batch,)).densities[0]
    finally:
        engine.close()


def park_reference(facts: FTFModelFacts) -> tuple[NDArray[np.float64], float]:
    """Independent two-state Gibbs weights and population-relaxation time in ns."""
    park = facts.source.model((-100, 0, 0))
    energies = park.energies_ghz
    weights = np.exp(-H_OVER_K * (energies - energies[0]) / facts.joint.temperature_k)
    weights /= weights.sum()
    rates = park.rates_per_ns
    return weights, float(1 / (rates[0, 1] + rates[1, 0]))


def park_ground_population(rho: NDArray[np.complex128], facts: FTFModelFacts) -> float:
    """Project a DC-basis density onto the physical park ground state."""
    dc = facts.source.model((0, 0, 0)).eigenvectors
    park_ground = dc.conj().T @ facts.source.model((-100, 0, 0)).eigenvectors[:, 0]
    return float(np.vdot(park_ground, rho @ park_ground).real)


def test_cosine_reset_long_hold_approaches_park_gibbs_above_dc_equilibrium() -> None:
    settings = reset_settings()
    facts = FTFModelFacts(settings, snapshot())
    weights, park_t1_ns = park_reference(facts)
    dc_rates = facts.source.model((0, 0, 0)).rates_per_ns
    dc_t1_ns = 1 / (dc_rates[0, 1] + dc_rates[1, 0])
    assert park_t1_ns < dc_t1_ns / 100
    dc_ground = facts.joint.initial_state().density[0, 0].real
    # Round every hold to the public 2-ns flux grid, not an internal solver step.
    holds = 2 * np.rint(np.array([0.0, 1.0, 12.0]) * park_t1_ns / 2)
    densities = [
        evolve_reset(settings, facts, float(hold), observe_park=True) for hold in holds
    ]
    ground = np.array([park_ground_population(rho, facts) for rho in densities])
    # Use the arrival state at park, since relaxation on the outbound ramp
    # can change it. Do not infer park Gibbs weights through the return ramp.
    expected = weights[0] + (ground[0] - weights[0]) * np.exp(-holds[1:] / park_t1_ns)
    np.testing.assert_allclose(ground[1:], expected, atol=5e-3, rtol=0)
    assert np.all(np.diff(ground) > 0.05)
    assert ground[-1] > dc_ground + 0.2
    for rho in densities:
        np.testing.assert_allclose(np.trace(rho), 1.0, atol=1e-10, rtol=0)
        np.testing.assert_allclose(rho, rho.conj().T, atol=1e-10, rtol=0)
        assert np.linalg.eigvalsh(rho).min() >= -1e-10


@pytest.mark.parametrize("delay_ns", [0.0, 1.0, 0.5, 2.0])
def test_delayed_cosine_reset_retains_constant_park_relaxation(delay_ns: float) -> None:
    settings = reset_settings(delay_ns=delay_ns)
    facts = FTFModelFacts(settings, snapshot())
    weights, park_t1_ns = park_reference(facts)
    hold_ns = float(2 * np.rint(12 * park_t1_ns / 2))
    returned = plan_reset(settings, facts, reset_template(hold_ns, settling_ns=8.0))
    # The delayed return must finish before the DC readout observation.
    waveform = returned.batch.flux_waveform
    assert waveform is not None
    np.testing.assert_array_equal(waveform.flux[-1], facts.joint.dc_flux)
    assert waveform.time_ns[-1] < returned.batch.end_ns[0]
    parked = plan_reset(settings, facts, reset_template(hold_ns, observe_park=True))
    engine = Engine(1)
    try:
        result = routing.evolve(engine, parked.source, (parked.batch,))
    finally:
        engine.close()
    # A long constant park thermalizes even when its ramp ends between samples.
    assert park_ground_population(result.densities[0], facts) == pytest.approx(
        weights[0], abs=5e-3
    )
    assert result.paths.segments_by_kernel["t4"] > 0


def test_sudden_reset_returns_rotated_park_gibbs_not_adiabatic_populations() -> None:
    settings = reset_settings()
    facts = FTFModelFacts(settings, snapshot())
    weights, park_t1_ns = park_reference(facts)
    hold_ns = float(2 * np.rint(12 * park_t1_ns / 2))
    ramped = evolve_reset(settings, facts, hold_ns)
    sudden = evolve_reset(settings, facts, hold_ns, sudden=True)
    flux = facts.joint.dc_flux.copy()
    flux[0] = 0.4
    _, vectors = facts.joint.eigensystem(flux)
    # Long sudden holds thermalize in the park basis. The instantaneous return
    # projects that density onto DC instead of following the energy labels.
    sudden_prediction = (vectors * weights) @ vectors.conj().T
    np.testing.assert_allclose(sudden, sudden_prediction, atol=2e-3, rtol=0)
    # The adiabatic return follows the energy labels but can relax their
    # populations; the park Gibbs check belongs before the return.
    assert ramped[0, 0].real > sudden[0, 0].real + 0.2
