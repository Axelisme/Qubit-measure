"""Fixed-model scenes for the shared Pareto feature library."""

from contextlib import ExitStack
from dataclasses import asdict
from math import pi, tau

import numpy as np
from zcu_tools.simulate.evolution import DriveSource, EnvelopeSpec
from zcu_tools.simulate.fluxonium import (
    DispersiveResonator,
    FluxoniumNoise,
    SingleFluxoniumModel,
)

from tools.family_pareto_features import FeaturePulse, feature_batch
from tools.family_pareto_inputs import Input, Scene

SINGLE_SHAPED_LONG = "feature_single_shaped_long"

_SHAPED_FAMILIES = (
    "single_tone_gate",
    "shaped_sambe",
    "gate_cache",
    "period_table",
    "dop853",
)


def single_shaped_long_input() -> Input:
    """Declare the fixed 21-level Purcell-on shaped single-tone sequence.

    Each build returns one fresh caller-owned Scene.source; close it after use.
    Uses the public fluxonium model, with no program, ADC, settings I/O or evolve.
    The shot has 52 contiguous Gaussian gates and a Gibbs initial density.
    Model and timeline validation errors propagate when build is called.
    """
    params_ghz = (4.0, 1.0, 1.0)
    dc_flux_phi0, temperature_k = 0.5, 0.05
    cutoff, retained_levels = 40, 21
    noise = FluxoniumNoise(q_cap=1e6, q_ind=1e8, xqp=2e-7, aphi=2e-6)
    resonator = DispersiveResonator(7.0, 0.03, tau * 1.1e-3, 0.0)
    drive_ghz_per_gain = 0.1
    gate_count, duration_ns, sigma_ns = 52, 100.0, 20.0
    coupling_ghz, detuning_ghz = 0.0025, 0.0
    phase_cycle = (0.0, pi / 2, pi, 3 * pi / 2)
    shot_ns = gate_count * duration_ns

    def build() -> Scene:
        model = SingleFluxoniumModel(
            params_ghz,
            dc_flux_phi0,
            cutoff=cutoff,
            retained_levels=retained_levels,
            temperature_k=temperature_k,
        )
        drive = DriveSource("charge", drive_ghz_per_gain * model.charge_operator())
        times = np.linspace(0.0, duration_ns, 17)
        values = np.exp(-0.5 * ((times - duration_ns / 2) / sigma_ns) ** 2)
        envelope = EnvelopeSpec("sampled", values.astype(complex), times)
        pulses = tuple(
            FeaturePulse(
                "charge",
                (0, 1),
                coupling_ghz,
                detuning_ghz,
                phase_cycle[index % len(phase_cycle)],
                index * duration_ns,
                duration_ns,
                envelope,
            )
            for index in range(gate_count)
        )
        with ExitStack() as stack:
            source = model.model_source((drive,), noise=noise, resonator=resonator)
            stack.callback(source.close)
            batch = feature_batch(source, pulses, level=(0,), end_ns=shot_ns)
            stack.pop_all()
        return Scene(SINGLE_SHAPED_LONG, source, batch, _SHAPED_FAMILIES)

    reason = "long contiguous shaped single-tone sequence with Purcell loss"
    return Input(
        SINGLE_SHAPED_LONG,
        build,
        reason,
        category="real",
        expected_routes={
            family: {family: (gate_count, shot_ns)} for family in _SHAPED_FAMILIES
        },
        manifest={
            "pulse_sequence": reason,
            "model": {
                "params_ghz": params_ghz,
                "dc_flux_phi0": dc_flux_phi0,
                "native_cutoff": cutoff,
                "retained_levels": retained_levels,
                "temperature_k": temperature_k,
                "noise": asdict(noise),
                "purcell_resonator": asdict(resonator),
                "charge_drive_ghz_per_gain": drive_ghz_per_gain,
                "initial_density": "DC Gibbs",
            },
            "transition": (0, 1),
            "coupling_ghz": coupling_ghz,
            "detuning_ghz": detuning_ghz,
            "gate_count": gate_count,
            "duration_ns": duration_ns,
            "idle_ns": 0.0,
            "envelope": {"shape": "Gaussian", "sigma_ns": sigma_ns, "knots": 17},
            "shot_origin_phase_cycle_rad": phase_cycle,
        },
    )
