"""Fixed-model scenes for the shared Pareto feature library."""

from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from math import pi, tau

import numpy as np
from numpy.typing import NDArray
from zcu_tools.simulate.evolution import (
    DriveSource,
    EnvelopeSpec,
    ModelSource,
    SecularModel,
)
from zcu_tools.simulate.fluxonium import (
    DispersiveResonator,
    FluxoniumNoise,
    SingleFluxoniumModel,
)

from tools.family_pareto_features import FeaturePulse, feature_batch
from tools.family_pareto_inputs import Input, Scene

SINGLE_SHAPED_LONG = "feature_single_shaped_long"
SINGLE_PLATEAU_LONG = "feature_single_plateau_long"
SINGLE_PLATEAU_BIASED = "feature_single_plateau_biased"
SINGLE_SHAPED_PHASE_ORDER = "feature_single_shaped_phase_order"
SINGLE_SLOW_CONSTANT = "feature_single_slow_constant"
INTEGER_CONSTANT_PAIR = "feature_integer_constant_pair"
INTEGER_SHAPED_OVERLAP = "feature_integer_shaped_overlap"
PERIOD_TABLE_BAND_REUSE = "feature_period_table_band_reuse"
COMMON_FRAME_SAME_PORT = "feature_common_frame_same_port"
MULTITONE_GATE_PHASE_REUSE = "feature_multitone_gate_phase_reuse"
SINGLE_TONE_GATE_LONG_REUSE = "feature_single_tone_gate_long_reuse"
DYSON_DETUNING_SWEEP = "feature_dyson_detuning_sweep"
MULTITONE_RWA_INTEGER_LONG_PAIR = "feature_multitone_rwa_integer_long_pair"
FLOQUET_INTEGER_STARK_SHORT = "feature_floquet_integer_stark_short"
FLOQUET_INTEGER_STARK_LONG = "feature_floquet_integer_stark_long"
FLOQUET_INTEGER_STARK_PLATEAU = "feature_floquet_integer_stark_plateau"

_PLATEAU_FAMILIES = ("dyson", "single_tone_rwa", "floquet_period", "t6")
_SHAPED_FAMILIES = (
    "single_tone_gate",
    "shaped_sambe",
    "period_table",
    "dop853",
)


@dataclass(frozen=True)
class _FixedFluxonium:
    params_ghz: tuple[float, float, float]
    dc_flux_phi0: float
    native_cutoff: int
    retained_levels: int
    temperature_k: float
    noise: FluxoniumNoise
    purcell_resonator: DispersiveResonator
    charge_drive_ghz_per_gain: float
    ports: tuple[str, ...] = ("charge",)

    def source(self) -> ModelSource:
        model = SingleFluxoniumModel(
            self.params_ghz,
            self.dc_flux_phi0,
            cutoff=self.native_cutoff,
            retained_levels=self.retained_levels,
            temperature_k=self.temperature_k,
        )
        operator = self.charge_drive_ghz_per_gain * model.charge_operator()
        drives = tuple(DriveSource(port, operator) for port in self.ports)
        return model.model_source(
            drives, noise=self.noise, resonator=self.purcell_resonator
        )

    def manifest(self) -> dict[str, object]:
        metadata = asdict(self)
        if self.ports == ("charge",):
            # A single charge port is implicit in the existing frozen metadata.
            del metadata["ports"]
        return {**metadata, "initial_density": "DC Gibbs"}


_SINGLE = _FixedFluxonium(
    (4.0, 1.0, 1.0),
    0.5,
    40,
    21,
    0.05,
    FluxoniumNoise(q_cap=1e6, q_ind=1e8, xqp=2e-7, aphi=2e-6),
    DispersiveResonator(7.0, 0.03, tau * 1.1e-3, 0.0),
    0.1,
)
_INTEGER = _FixedFluxonium(
    (6.78, 1.47, 0.22),
    0.0,
    80,
    20,
    0.020,
    FluxoniumNoise(q_cap=1e5),
    DispersiveResonator(7.46, 0.10, tau * 0.015, 0.0),
    1.0,
)
_CONSTANT = EnvelopeSpec("constant")
_PHASE_ORDER = tuple(
    phase * pi / 2
    for phase in (
        0,
        2,
        1,
        1,
        3,
        2,
        2,
        1,
        0,
        3,
        2,
        0,
        0,
        1,
        3,
        0,
        1,
        2,
        3,
        3,
        1,
        2,
        0,
        3,
        0,
        1,
        0,
        3,
        1,
        3,
        2,
        2,
        1,
        3,
        0,
        2,
        3,
        1,
        1,
        0,
        2,
        3,
        2,
        0,
        1,
        0,
        1,
        1,
        2,
        0,
        3,
        2,
    )
)


def _gaussian(duration_ns: float, sigma_ns: float, knots: int) -> EnvelopeSpec:
    times = np.linspace(0.0, duration_ns, knots)
    values = np.exp(-0.5 * ((times - duration_ns / 2) / sigma_ns) ** 2)
    return EnvelopeSpec("sampled", values.astype(complex), times)


def single_shaped_long_input() -> Input:
    """Declare the fixed 21-level Purcell-on shaped single-tone sequence.

    Each build returns one fresh caller-owned Scene.source; close it after use.
    Uses the public fluxonium model, with no program, ADC, settings I/O or evolve.
    The shot has 52 contiguous Gaussian gates and a Gibbs initial density.
    Model and timeline validation errors propagate when build is called.
    """
    gate_count, duration_ns, sigma_ns = 52, 100.0, 20.0
    coupling_ghz, detuning_ghz = 0.0025, 0.0
    phase_cycle = (0.0, pi / 2, pi, 3 * pi / 2)
    shot_ns = gate_count * duration_ns

    def build() -> Scene:
        envelope = _gaussian(duration_ns, sigma_ns, 17)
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
            source = _SINGLE.source()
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
            "model": _SINGLE.manifest(),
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


def _direct_scene(
    name: str,
    reason: str,
    model: _FixedFluxonium,
    points: tuple[tuple[FeaturePulse, ...], ...]
    | Callable[[SecularModel], tuple[tuple[FeaturePulse, ...], ...]],
    end_ns: float,
    routes: dict[str, dict[str, tuple[int, float]]],
) -> Input:
    def build() -> Scene:
        with ExitStack() as stack:
            source = model.source()
            stack.callback(source.close)
            first, *rest = points(source.model((0,))) if callable(points) else points
            batch = feature_batch(
                source, first, level=(0,), end_ns=end_ns, additional_points=tuple(rest)
            )
            stack.pop_all()
        return Scene(name, source, batch, tuple(routes))

    return Input(
        name,
        build,
        reason,
        category="real",
        expected_routes=routes,
        manifest={
            "pulse_sequence": reason,
            "model": model.manifest(),
            "shot_ns": end_ns,
        },
    )


def single_plateau_long_input() -> Input:
    """Declare 52 contiguous resonant constant gates on the single model.

    Build returns a fresh caller-owned source. Model/timing errors propagate.
    """
    duration_ns = 20.0
    pulses = tuple(
        FeaturePulse(
            "charge",
            (0, 1),
            0.0025,
            0.0,
            phase,
            slot * duration_ns,
            duration_ns,
            _CONSTANT,
        )
        for slot, phase in enumerate(_PHASE_ORDER)
    )
    driven = (len(pulses), len(pulses) * duration_ns)
    return _direct_scene(
        SINGLE_PLATEAU_LONG,
        "52 contiguous resonant plateaus in a fixed nonperiodic phase order",
        _SINGLE,
        (pulses,),
        driven[1],
        {family: {family: driven} for family in _PLATEAU_FAMILIES},
    )


def single_plateau_biased_input() -> Input:
    """Declare a pair of X/Y plateaus at .45 flux, on both sides of resonance.

    Build returns a fresh caller-owned source. Model/timing errors propagate.
    """
    duration_ns = 100.0
    points = tuple(
        (
            FeaturePulse(
                "charge", (0, 1), 0.0025, detuning, 0.0, 0.0, duration_ns, _CONSTANT
            ),
            FeaturePulse(
                "charge",
                (0, 1),
                0.0025,
                detuning,
                pi / 2,
                duration_ns,
                duration_ns,
                _CONSTANT,
            ),
        )
        for detuning in (-0.1, 0.1)
    )
    return _direct_scene(
        SINGLE_PLATEAU_BIASED,
        "two plateaus at .45 flux with +/-100 MHz detuning on independent shots",
        replace(_SINGLE, dc_flux_phi0=0.45),
        points,
        2 * duration_ns,
        {family: {family: (4, 4 * duration_ns)} for family in _PLATEAU_FAMILIES},
    )


def single_shaped_phase_order_input() -> Input:
    """Declare 44 nonperiodic Gaussian gates, with low and intermediate coupling.

    Build returns a fresh caller-owned source. Model/timing errors propagate.
    """
    duration_ns = 100.0
    phases = _PHASE_ORDER[:44]
    envelope = _gaussian(duration_ns, 20.0, 17)
    points = tuple(
        tuple(
            FeaturePulse(
                "charge",
                (0, 1),
                coupling,
                0.0,
                phase,
                slot * duration_ns,
                duration_ns,
                envelope,
            )
            for slot, phase in enumerate(phases)
        )
        for coupling in (0.0003, 0.0015)
    )
    end_ns = len(phases) * duration_ns
    return _direct_scene(
        SINGLE_SHAPED_PHASE_ORDER,
        "44 nonperiodic Gaussian gates at 0.3 and 1.5 MHz to probe shaped guards",
        _SINGLE,
        points,
        end_ns,
        {
            family: {family: (2 * len(phases), 2 * end_ns)}
            for family in _SHAPED_FAMILIES
        },
    )


def single_slow_constant_input() -> Input:
    """Declare two contiguous 15 MHz plateaus on the single model.

    Build returns a fresh caller-owned source. Model/timing errors propagate.
    """
    duration_ns, carrier_ghz = 100.0, 0.015

    def at_carrier(model: SecularModel) -> tuple[tuple[FeaturePulse, ...], ...]:
        gap = float(model.energies_ghz[1] - model.energies_ghz[0])
        return (
            tuple(
                FeaturePulse(
                    "charge",
                    (0, 1),
                    0.0025,
                    carrier_ghz - gap,
                    phase,
                    start,
                    duration_ns,
                    _CONSTANT,
                )
                for start, phase in ((0.0, 0.0), (duration_ns, pi / 2))
            ),
        )

    return _direct_scene(
        SINGLE_SLOW_CONSTANT,
        "two contiguous 15 MHz constant pulses with a phase change",
        _SINGLE,
        at_carrier,
        2 * duration_ns,
        {
            family: {family: (2, 2 * duration_ns)}
            for family in ("slow_envelope", "dop853")
        },
    )


def integer_constant_pair_input() -> Input:
    """Declare two aligned constant charge-tone pairs on the integer model.

    Build returns a fresh caller-owned source. Model/timing errors propagate.
    """
    duration_ns = 128.0
    pulses = tuple(
        FeaturePulse(
            "charge", (0, 1), coupling, detuning, phase, start, duration_ns, _CONSTANT
        )
        for start, phases in ((0.0, (0.0, 0.0)), (duration_ns, (pi / 2, pi)))
        for (coupling, detuning), phase in zip(
            ((0.0025, 0.0), (0.00025, 0.05)), phases, strict=True
        )
    )
    return _direct_scene(
        INTEGER_CONSTANT_PAIR,
        "two consecutive 128 ns constant pairs, weak second tone 50 MHz above 0→1",
        _INTEGER,
        (pulses,),
        2 * duration_ns,
        {
            family: {family: (2, 2 * duration_ns)}
            for family in ("multitone_rwa", "common_frame", "floquet", "dop853")
        },
    )


def integer_shaped_overlap_input() -> Input:
    """Declare only the 150 ns overlap of the original Stokes-first Gaussian pair.

    Use the original pulse-local knots in the overlap, with both carriers at
    zero phase at the new shot origin. Build starts at DC Gibbs and returns a
    fresh caller-owned source. Model/timing errors propagate.
    """
    duration_ns = 300.0
    overlap_ns = duration_ns / 2
    envelope = _gaussian(duration_ns, 50.0, 25)
    midpoint = len(envelope.sample_ns) // 2
    stokes = EnvelopeSpec(
        "sampled",
        envelope.samples[midpoint:],
        envelope.sample_ns[midpoint:] - overlap_ns,
    )
    pump = EnvelopeSpec(
        "sampled", envelope.samples[: midpoint + 1], envelope.sample_ns[: midpoint + 1]
    )
    pulses = (
        FeaturePulse("charge", (2, 3), 0.003, 0.0, 0.0, 0.0, overlap_ns, stokes),
        FeaturePulse("charge", (0, 3), 0.003, 0.0, 0.0, 0.0, overlap_ns, pump),
    )
    return _direct_scene(
        INTEGER_SHAPED_OVERLAP,
        "150 ns overlap of two resonant Gaussian charge tones",
        _INTEGER,
        (pulses,),
        overlap_ns,
        {family: {family: (1, overlap_ns)} for family in ("multitone_gate", "dop853")},
    )


# ADR-0096 (Family retention) governs the following advantage-scene declarations.
def period_table_band_reuse_input() -> Input:
    """Declare 96 independent resonant 0→3 Gaussian shots on the integer model.

    Gain and width vary at a common carrier, testing period-table reuse within
    first_evolve. Build returns a fresh owned source; model/timing errors propagate.
    """
    duration_ns, point_count, knots = 16.0, 96, 33
    transition = (0, 3)
    couplings_ghz = np.linspace(0.00050, 0.00043, point_count)
    sigmas_ns = tuple(duration_ns / (4 + 0.23 * step) for step in range(8))
    envelopes = tuple(_gaussian(duration_ns, sigma, knots) for sigma in sigmas_ns)
    phase_step_rad = 2.39996322
    points = tuple(
        (
            FeaturePulse(
                "charge",
                transition,
                float(coupling),
                0.0,
                (index * phase_step_rad) % tau,
                0.0,
                duration_ns,
                envelopes[index % len(envelopes)],
            ),
        )
        for index, coupling in enumerate(couplings_ghz)
    )
    item = _direct_scene(
        PERIOD_TABLE_BAND_REUSE,
        "period_table admits 16 ns resonant Integer Gaussians at 0.43–0.50 MHz; "
        "one carrier band spans eight widths and 96 shot-origin phases",
        _INTEGER,
        points,
        duration_ns,
        {
            family: {family: (point_count, point_count * duration_ns)}
            for family in _SHAPED_FAMILIES
        },
    )
    return replace(
        item,
        manifest={
            **item.manifest,
            "comparison_mode": "first_evolve",
            "transition": transition,
            "detuning_ghz": 0.0,
            "coupling_sweep_ghz": (0.00050, 0.00043),
            "point_count": point_count,
            "envelope": {"shape": "Gaussian", "sigmas_ns": sigmas_ns, "knots": knots},
            "shot_origin_phase_step_rad": phase_step_rad,
        },
    )


def common_frame_same_port_input() -> Input:
    """Declare one 32 ns pair of constant 0→1 tones sharing an Integer drive port.

    Both phases are zero at the shot origin. Build returns a fresh owned source;
    model and timing errors propagate.
    """
    duration_ns = 32.0
    transition = (0, 1)
    couplings_ghz = (0.0005, 0.00005)
    detunings_ghz = (0.0, 0.05)
    pulses = tuple(
        FeaturePulse(
            "charge", transition, coupling, detuning, 0.0, 0.0, duration_ns, _CONSTANT
        )
        for coupling, detuning in zip(couplings_ghz, detunings_ghz, strict=True)
    )
    item = _direct_scene(
        COMMON_FRAME_SAME_PORT,
        "common_frame admits a weak 32 ns Integer plateau pair on one port; "
        "its shared rotating frame avoids stepping at the carrier",
        _INTEGER,
        (pulses,),
        duration_ns,
        {
            family: {family: (1, duration_ns)}
            for family in ("common_frame", "floquet", "dop853")
        },
    )
    return replace(
        item,
        manifest={
            **item.manifest,
            "comparison_mode": "first_evolve",
            "transition": transition,
            "port": "charge",
            "couplings_ghz": couplings_ghz,
            "detunings_ghz": detunings_ghz,
            "envelope": "constant",
            "shot_origin_phases_rad": (0.0, 0.0),
        },
    )


def multitone_gate_phase_reuse_input() -> Input:
    """Declare 192 shots of two short Gaussian Integer tones on distinct ports.

    The ports drive the same charge operator. Each shot has different
    shot-origin phases; the two carriers and shapes are fixed. Build returns a
    fresh owned source; model and timing errors propagate.
    """
    duration_ns, sigma_ns, knots, point_count = 24.0, 6.0, 33, 192
    transition, coupling_ghz = (0, 1), 0.0025
    ports = ("charge", "charge_2")
    detunings_ghz = (0.0, 0.05)
    phase_steps_rad = (2.39996322, 3.51296322)
    envelope = _gaussian(duration_ns, sigma_ns, knots)
    points = tuple(
        tuple(
            FeaturePulse(
                port,
                transition,
                coupling_ghz,
                detuning,
                (index * phase_step) % tau,
                0.0,
                duration_ns,
                envelope,
            )
            for port, detuning, phase_step in zip(
                ports, detunings_ghz, phase_steps_rad, strict=True
            )
        )
        for index in range(point_count)
    )
    item = _direct_scene(
        MULTITONE_GATE_PHASE_REUSE,
        "multitone_gate admits 24 ns Integer Gaussian pairs with 2.5 MHz coupling; "
        "192 shots amortize one phase grid",
        replace(_INTEGER, ports=ports),
        points,
        duration_ns,
        {
            family: {family: (point_count, point_count * duration_ns)}
            for family in ("multitone_gate", "dop853")
        },
    )
    return replace(
        item,
        manifest={
            **item.manifest,
            "comparison_mode": "first_evolve",
            "transition": transition,
            "coupling_ghz": coupling_ghz,
            "detunings_ghz": detunings_ghz,
            "point_count": point_count,
            "envelope": {"shape": "Gaussian", "sigma_ns": sigma_ns, "knots": knots},
            "shot_origin_phase_steps_rad": phase_steps_rad,
        },
    )


def single_tone_gate_long_reuse_input() -> Input:
    """Declare 96 phase-scanned 384 ns resonant 0→1 Gaussian Integer shots.

    Each point starts from DC Gibbs and shares one waveform with a different
    shot-origin carrier phase. Build returns a fresh owned source; model and
    timing errors propagate.
    """
    duration_ns, sigma_ns, knots, point_count = 384.0, 96.0, 33, 96
    transition, coupling_ghz = (0, 1), 0.0005
    phase_step_rad = 2.39996322
    envelope = _gaussian(duration_ns, sigma_ns, knots)
    points = tuple(
        (
            FeaturePulse(
                "charge",
                transition,
                coupling_ghz,
                0.0,
                (index * phase_step_rad) % tau,
                0.0,
                duration_ns,
                envelope,
            ),
        )
        for index in range(point_count)
    )
    item = _direct_scene(
        SINGLE_TONE_GATE_LONG_REUSE,
        "single_tone_gate admits weak 384 ns resonant Integer Gaussians; "
        "96 independent shot phases amortize the same shaped gate",
        _INTEGER,
        points,
        duration_ns,
        {
            family: {family: (point_count, point_count * duration_ns)}
            for family in ("single_tone_gate", "shaped_sambe", "period_table", "dop853")
        },
    )
    return replace(
        item,
        manifest={
            **item.manifest,
            "comparison_mode": "first_evolve",
            "transition": transition,
            "coupling_ghz": coupling_ghz,
            "detuning_ghz": 0.0,
            "point_count": point_count,
            "envelope": {"shape": "Gaussian", "sigma_ns": sigma_ns, "knots": knots},
            "shot_origin_phase_step_rad": phase_step_rad,
        },
    )


def dyson_detuning_sweep_input() -> Input:
    """Declare 96 weak, off-resonant 32 ns Single plateaus for first_evolve.

    Points start at DC Gibbs with phase at shot t=0. Build transfers a fresh
    source to the caller, who must close it. Model/timing errors propagate.
    """
    duration_ns, point_count = 32.0, 96
    transition, coupling_ghz = (0, 1), 0.00015
    detuning_range_ghz = (0.025, 0.075)
    phase_step_rad = 2.39996322
    points = tuple(
        (
            FeaturePulse(
                "charge",
                transition,
                coupling_ghz,
                float(detuning),
                (index * phase_step_rad) % tau,
                0.0,
                duration_ns,
                _CONSTANT,
            ),
        )
        for index, detuning in enumerate(np.linspace(*detuning_range_ghz, point_count))
    )
    item = _direct_scene(
        DYSON_DETUNING_SWEEP,
        "dyson admits 32 ns Single plateaus at 0.15 MHz and +25 to +75 MHz "
        "detuning; the 96 shots start from the same DC Gibbs density",
        _SINGLE,
        points,
        duration_ns,
        {
            family: {family: (point_count, point_count * duration_ns)}
            for family in _PLATEAU_FAMILIES
        },
    )
    return replace(
        item,
        manifest={
            **item.manifest,
            "comparison_mode": "first_evolve",
            "transition": transition,
            "coupling_ghz": coupling_ghz,
            "detuning_range_ghz": detuning_range_ghz,
            "point_count": point_count,
            "envelope": "constant",
            "shot_origin_phase_step_rad": phase_step_rad,
        },
    )


def multitone_rwa_integer_long_pair_input() -> Input:
    """Declare weak aligned 512 ns plateaus on two Integer charge ports."""
    duration_ns = 512.0
    ports = ("charge", "charge_2")
    transition = (0, 1)
    couplings_ghz, detunings_ghz = (0.00015, 0.000015), (0.0, 0.050)
    pulses = tuple(
        FeaturePulse(
            port, transition, coupling, detuning, 0.0, 0.0, duration_ns, _CONSTANT
        )
        for port, coupling, detuning in zip(
            ports, couplings_ghz, detunings_ghz, strict=True
        )
    )
    item = _direct_scene(
        MULTITONE_RWA_INTEGER_LONG_PAIR,
        "multitone_rwa admits weak 512 ns Integer plateaus on distinct charge "
        "ports; a 0.015 MHz probe sits 50 MHz above the 0→1 transition",
        replace(_INTEGER, ports=ports),
        (pulses,),
        duration_ns,
        {
            family: {family: (1, duration_ns)}
            for family in ("multitone_rwa", "common_frame", "floquet", "dop853")
        },
    )
    return replace(
        item,
        manifest={
            **item.manifest,
            "comparison_mode": "first_evolve",
            "transition": transition,
            "couplings_ghz": couplings_ghz,
            "detunings_ghz": detunings_ghz,
            "envelope": "constant",
            "shot_origin_phases_rad": (0.0, 0.0),
        },
    )


def _integer_stark_sweep_input(
    name: str,
    reason: str,
    *,
    duration_ns: float,
    couplings_ghz: tuple[float, float],
    stokes_detuning_ghz: float,
    probe_offsets_ghz: NDArray[np.float64],
) -> Input:
    """Declare a same-port Integer Stark sweep for first-evolve comparison.

    name identifies the row and reason describes its workload. duration_ns is
    the length of both constant tones and the shot. couplings_ghz gives the
    Stokes (2→3) and probe (0→3) matrix elements, in that order.
    stokes_detuning_ghz offsets the Stokes tone from its bare line.
    probe_offsets_ghz gives a nonempty sequence of offsets from the bare probe
    line, one per shot in scan order.

    Return an Input whose build produces a fresh caller-owned Integer source
    and the sweep batch. Model errors propagate from build.
    """
    stokes_coupling_ghz, probe_coupling_ghz = couplings_ghz
    stokes = FeaturePulse(
        "charge",
        (2, 3),
        stokes_coupling_ghz,
        stokes_detuning_ghz,
        0.0,
        0.0,
        duration_ns,
        _CONSTANT,
    )
    probe = FeaturePulse(
        "charge", (0, 3), probe_coupling_ghz, 0.0, 0.0, 0.0, duration_ns, _CONSTANT
    )
    points = tuple(
        (stokes, replace(probe, detuning_ghz=offset)) for offset in probe_offsets_ghz
    )
    item = _direct_scene(
        name,
        reason,
        _INTEGER,
        points,
        duration_ns,
        {
            family: {family: (len(points), len(points) * duration_ns)}
            for family in ("floquet", "common_frame", "dop853")
        },
    )
    return replace(item, manifest={**item.manifest, "comparison_mode": "first_evolve"})


def floquet_integer_stark_short_input() -> Input:
    """Declare a short same-port Stokes dressing and weak 0→3 probe sweep.

    Each point shares the detuned constant Stokes tone. Build returns a fresh
    caller-owned Integer source and the 96-point batch. Model errors propagate.
    """
    return _integer_stark_sweep_input(
        FLOQUET_INTEGER_STARK_SHORT,
        "96 weak probe frequencies centered on the dressed 0→3 line share a "
        "single off-resonant 2→3 Stokes frame; the 5.644 ns flat top sits "
        "below the k=0 omission limit",
        duration_ns=5.644,
        couplings_ghz=(0.00004, 0.000002),
        stokes_detuning_ghz=-0.100,
        probe_offsets_ghz=np.linspace(-0.0500000188, 0.0499999812, 96),
    )


def floquet_integer_stark_long_input() -> Input:
    """Declare a 192.804 ns Stokes dressing and linear-response probe sweep.

    Build returns one caller-owned Integer source and 32 same-port shots with
    one shared Stokes frame. Model errors propagate.
    """
    # The dressed center rounds to the bare probe line at the scan precision.
    half_width_ghz = 0.005186614
    return _integer_stark_sweep_input(
        FLOQUET_INTEGER_STARK_LONG,
        "weak 192.804 ns plateau pair near the k=0 omission limit; 32 probe "
        "frequencies around 0→3 share the same off-resonant Stokes frame",
        duration_ns=192.804,
        couplings_ghz=(1.2e-6, 1e-7),
        stokes_detuning_ghz=-0.100,
        probe_offsets_ghz=np.linspace(-half_width_ghz, half_width_ghz, 32),
    )


def floquet_integer_stark_plateau_input() -> Input:
    """Declare a 1 us Stark spectrum with a calibrated-scale Stokes tone.

    The 5.063 MHz Stokes coupling pulls the 0→3 line down by 0.3 MHz. Build
    returns one caller-owned Integer source and 32 same-port shots that scan
    that shifted line by ±5 MHz and share one Stokes frame. Model errors
    propagate.
    """
    stark_shift_ghz, half_width_ghz = -0.0003, 0.005
    return _integer_stark_sweep_input(
        FLOQUET_INTEGER_STARK_PLATEAU,
        "32 weak probe frequencies scan the Stark-shifted 0→3 line for a full "
        "1 us plateau; one off-resonant 2→3 Stokes frame serves every point, "
        "while direct integration repeats the plateau per point",
        duration_ns=1000.0,
        couplings_ghz=(0.005063, 2.075e-7),
        stokes_detuning_ghz=-0.100,
        probe_offsets_ghz=np.linspace(
            stark_shift_ghz - half_width_ghz, stark_shift_ghz + half_width_ghz, 32
        ),
    )


FLUXONIUM_FEATURE_BUILDERS = {
    SINGLE_SHAPED_LONG: single_shaped_long_input,
    SINGLE_PLATEAU_LONG: single_plateau_long_input,
    SINGLE_PLATEAU_BIASED: single_plateau_biased_input,
    SINGLE_SHAPED_PHASE_ORDER: single_shaped_phase_order_input,
    SINGLE_SLOW_CONSTANT: single_slow_constant_input,
    INTEGER_CONSTANT_PAIR: integer_constant_pair_input,
    INTEGER_SHAPED_OVERLAP: integer_shaped_overlap_input,
    PERIOD_TABLE_BAND_REUSE: period_table_band_reuse_input,
}
FLUXONIUM_ADVANTAGE_CANDIDATES = {
    COMMON_FRAME_SAME_PORT: common_frame_same_port_input,
    MULTITONE_GATE_PHASE_REUSE: multitone_gate_phase_reuse_input,
    SINGLE_TONE_GATE_LONG_REUSE: single_tone_gate_long_reuse_input,
    DYSON_DETUNING_SWEEP: dyson_detuning_sweep_input,
    MULTITONE_RWA_INTEGER_LONG_PAIR: multitone_rwa_integer_long_pair_input,
    FLOQUET_INTEGER_STARK_SHORT: floquet_integer_stark_short_input,
    FLOQUET_INTEGER_STARK_LONG: floquet_integer_stark_long_input,
    FLOQUET_INTEGER_STARK_PLATEAU: floquet_integer_stark_plateau_input,
}
