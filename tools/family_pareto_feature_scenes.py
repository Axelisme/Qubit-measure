"""Scenes on the Single and Integer fluxonium, and the synthetic idle scene.

To add a scene, write one @published_scene function here and publish it with
tools.family_pareto_scenarios. Its name, reason and numbers live nowhere else.
Couplings are magnitudes of the co-rotating matrix element, and every carrier
phase is taken at the start of the shot (see FeaturePulse).
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from math import pi, tau

import numpy as np
from numpy.typing import NDArray
from zcu_tools.simulate.evolution import (
    DriveSource,
    EnvelopeSpec,
    FluxLevel,
    FluxSchedule,
    ModelSource,
    SecularDrive,
    SecularModel,
    TimelineBatch,
)
from zcu_tools.simulate.fluxonium import (
    DispersiveResonator,
    FluxoniumNoise,
    SingleFluxoniumModel,
)

from tools.family_pareto_features import FeaturePulse, Shot, fixed_scene
from tools.family_pareto_inputs import SceneDeclaration, published_scene


@dataclass(frozen=True)
class _FixedFluxonium:
    """One fluxonium at one DC flux, starting from the DC Gibbs density."""

    params_ghz: tuple[float, float, float]
    dc_flux_phi0: float
    native_cutoff: int
    retained_levels: int
    temperature_k: float
    noise: FluxoniumNoise
    purcell_resonator: DispersiveResonator
    charge_drive_ghz_per_gain: float
    ports: tuple[str, ...] = ("charge",)

    @property
    def dc_level(self) -> FluxLevel:
        return (0,)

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
_TWO_PORTS = ("charge", "charge_2")
_CONSTANT = EnvelopeSpec("constant")
# Fixed quarter-turn phases without a repeating pattern that a cache could reuse.
_PHASE_ORDER = tuple(
    int(quarter) * pi / 2
    for quarter in "0211322103200130123312030103132213023110232010112032"
)
_PHASE_STEP_RAD = 2.39996322


def _gaussian(duration_ns: float, sigma_ns: float, knots: int) -> EnvelopeSpec:
    times = np.linspace(0.0, duration_ns, knots)
    values = np.exp(-0.5 * ((times - duration_ns / 2) / sigma_ns) ** 2)
    return EnvelopeSpec("sampled", values.astype(complex), times)


@published_scene(
    "idle_coherence",
    default=True,
    category="synthetic",
)
def idle_coherence() -> SceneDeclaration:
    """Three-level idle with complex coherence."""
    rates = np.zeros((3, 3))
    rates[0, 1], rates[1, 0], rates[1, 2] = 0.015, 0.002, 0.007
    slopes = np.arange(3) * 0.03
    x = np.diag(np.ones(2), 1) + np.diag(np.ones(2), -1)
    y = 1j * (np.diag(np.ones(2), 1) - np.diag(np.ones(2), -1))
    model = SecularModel(
        (0,),
        "synthetic-3",
        np.arange(3, dtype=float) * 0.13,
        np.eye(3, dtype=complex),
        (SecularDrive("drive", x.astype(np.complex128), y.astype(np.complex128)),),
        rates,
        (slopes[:, None] - slopes[None, :]) ** 2 / 2,
    )
    vector = np.exp(0.7j * np.arange(3))
    vector /= np.linalg.norm(vector)
    source = ModelSource(
        np.outer(vector, vector.conj()), lambda level: replace(model, level=level)
    )
    batch = TimelineBatch(
        np.arange(2),
        (),
        FluxSchedule(np.arange(3), np.zeros(2), np.zeros((2, 1), dtype=np.int64)),
        np.full(2, 1.5),
    )
    return SceneDeclaration(source, batch)


@published_scene(
    "feature_single_shaped_long",
    default=True,
)
def single_shaped_long() -> SceneDeclaration:
    """Long contiguous shaped single-tone sequence with Purcell loss."""
    gate_count, duration_ns, sigma_ns, knots = 52, 100.0, 20.0, 17
    coupling_ghz, detuning_ghz = 0.0025, 0.0
    phase_cycle = (0.0, pi / 2, pi, 3 * pi / 2)
    envelope = _gaussian(duration_ns, sigma_ns, knots)
    shot = tuple(
        FeaturePulse(
            "charge",
            (0, 1),
            coupling_ghz,
            detuning_ghz,
            phase_cycle[slot % len(phase_cycle)],
            slot * duration_ns,
            duration_ns,
            envelope,
        )
        for slot in range(gate_count)
    )
    return fixed_scene(_SINGLE, (shot,), gate_count * duration_ns)


@published_scene(
    "feature_single_plateau_long",
    default=True,
)
def single_plateau_long() -> SceneDeclaration:
    """52 contiguous resonant plateaus in a fixed nonperiodic phase order."""
    gate_ns = 20.0
    shot = tuple(
        FeaturePulse(
            "charge", (0, 1), 0.0025, 0.0, phase, slot * gate_ns, gate_ns, _CONSTANT
        )
        for slot, phase in enumerate(_PHASE_ORDER)
    )
    return fixed_scene(_SINGLE, (shot,), len(shot) * gate_ns)


@published_scene(
    "feature_single_plateau_biased",
    default=True,
)
def single_plateau_biased() -> SceneDeclaration:
    """Two plateaus at .45 flux with +/-100 MHz detuning on independent shots."""
    gate_ns = 100.0
    points = tuple(
        tuple(
            FeaturePulse(
                "charge", (0, 1), 0.0025, detuning, phase, start, gate_ns, _CONSTANT
            )
            for start, phase in ((0.0, 0.0), (gate_ns, pi / 2))
        )
        for detuning in (-0.1, 0.1)
    )
    return fixed_scene(replace(_SINGLE, dc_flux_phi0=0.45), points, 2 * gate_ns)


@published_scene(
    "feature_single_shaped_phase_order",
    default=True,
)
def single_shaped_phase_order() -> SceneDeclaration:
    """44 nonperiodic Gaussian gates at 0.3 and 1.5 MHz to probe shaped guards."""
    gate_ns, phases = 100.0, _PHASE_ORDER[:44]
    envelope = _gaussian(gate_ns, 20.0, 17)
    points = tuple(
        tuple(
            FeaturePulse(
                "charge",
                (0, 1),
                coupling,
                0.0,
                phase,
                slot * gate_ns,
                gate_ns,
                envelope,
            )
            for slot, phase in enumerate(phases)
        )
        for coupling in (0.0003, 0.0015)
    )
    return fixed_scene(_SINGLE, points, len(phases) * gate_ns)


@published_scene(
    "feature_single_slow_constant",
    default=True,
)
def single_slow_constant() -> SceneDeclaration:
    """Two contiguous 15 MHz constant pulses with a phase change."""
    gate_ns, carrier_ghz = 100.0, 0.015

    def at_carrier(model: SecularModel) -> tuple[Shot, ...]:
        detuning = carrier_ghz - float(model.energies_ghz[1] - model.energies_ghz[0])
        return (
            tuple(
                FeaturePulse(
                    "charge", (0, 1), 0.0025, detuning, phase, start, gate_ns, _CONSTANT
                )
                for start, phase in ((0.0, 0.0), (gate_ns, pi / 2))
            ),
        )

    return fixed_scene(_SINGLE, at_carrier, 2 * gate_ns)


@published_scene(
    "feature_integer_constant_pair",
    default=True,
)
def integer_constant_pair() -> SceneDeclaration:
    """Two consecutive 128 ns constant pairs, weak second tone 50 MHz above 0→1."""
    pair_ns = 128.0
    shot = tuple(
        FeaturePulse(
            "charge", (0, 1), coupling, detuning, phase, start, pair_ns, _CONSTANT
        )
        for start, phases in ((0.0, (0.0, 0.0)), (pair_ns, (pi / 2, pi)))
        for (coupling, detuning), phase in zip(
            ((0.0025, 0.0), (0.00025, 0.05)), phases, strict=True
        )
    )
    return fixed_scene(_INTEGER, (shot,), 2 * pair_ns)


@published_scene(
    "feature_integer_shaped_overlap",
    default=True,
)
def integer_shaped_overlap() -> SceneDeclaration:
    """150 ns overlap of two resonant Gaussian charge tones."""
    # Keep only the overlap of a Stokes-first pair of 300 ns Gaussians: the
    # falling half of the Stokes tone against the rising half of the pump.
    overlap_ns = 150.0
    whole = _gaussian(2 * overlap_ns, 50.0, 25)
    middle = len(whole.sample_ns) // 2
    stokes = EnvelopeSpec(
        "sampled", whole.samples[middle:], whole.sample_ns[middle:] - overlap_ns
    )
    pump = EnvelopeSpec(
        "sampled", whole.samples[: middle + 1], whole.sample_ns[: middle + 1]
    )
    shot = (
        FeaturePulse("charge", (2, 3), 0.003, 0.0, 0.0, 0.0, overlap_ns, stokes),
        FeaturePulse("charge", (0, 3), 0.003, 0.0, 0.0, 0.0, overlap_ns, pump),
    )
    return fixed_scene(_INTEGER, (shot,), overlap_ns)


# ADR-0096 (Family retention) governs the advantage scenes from here on.
@published_scene(
    "feature_period_table_band_reuse",
    default=True,
)
def period_table_band_reuse() -> SceneDeclaration:
    """period_table admits 16 ns resonant Integer Gaussians at 0.43–0.50 MHz; one
    carrier band spans eight widths and 96 shot-origin phases.
    """
    shot_ns, point_count, knots, transition = 16.0, 96, 33, (0, 3)
    coupling_sweep_ghz = (0.00050, 0.00043)
    sigmas_ns = tuple(shot_ns / (4 + 0.23 * step) for step in range(8))
    envelopes = tuple(_gaussian(shot_ns, sigma, knots) for sigma in sigmas_ns)
    points = tuple(
        (
            FeaturePulse(
                "charge",
                transition,
                float(coupling),
                0.0,
                (index * _PHASE_STEP_RAD) % tau,
                0.0,
                shot_ns,
                envelopes[index % len(envelopes)],
            ),
        )
        for index, coupling in enumerate(np.linspace(*coupling_sweep_ghz, point_count))
    )
    return fixed_scene(_INTEGER, points, shot_ns)


def _aligned_plateaus(
    shot_ns: float,
    ports: tuple[str, ...],
    couplings_ghz: tuple[float, ...],
    detunings_ghz: tuple[float, ...],
) -> Shot:
    """Play one constant 0→1 tone per entry over the whole shot, at zero phase."""
    return tuple(
        FeaturePulse(port, (0, 1), coupling, detuning, 0.0, 0.0, shot_ns, _CONSTANT)
        for port, coupling, detuning in zip(
            ports, couplings_ghz, detunings_ghz, strict=True
        )
    )


@published_scene(
    "feature_common_frame_same_port",
    default=True,
)
def common_frame_same_port() -> SceneDeclaration:
    """common_frame admits a weak 32 ns Integer plateau pair on one port; its shared
    rotating frame avoids stepping at the carrier.
    """
    shot_ns, couplings_ghz, detunings_ghz = 32.0, (0.0005, 0.00005), (0.0, 0.05)
    shot = _aligned_plateaus(
        shot_ns, ("charge", "charge"), couplings_ghz, detunings_ghz
    )
    return fixed_scene(_INTEGER, (shot,), shot_ns)


@published_scene(
    "feature_multitone_gate_phase_reuse",
    default=True,
)
def multitone_gate_phase_reuse() -> SceneDeclaration:
    """multitone_gate admits 24 ns Integer Gaussian pairs with 2.5 MHz coupling; 192
    shots amortize one phase grid.
    """
    shot_ns, sigma_ns, knots, point_count = 24.0, 6.0, 33, 192
    transition, coupling_ghz, detunings_ghz = (0, 1), 0.0025, (0.0, 0.05)
    phase_steps_rad = (_PHASE_STEP_RAD, 3.51296322)
    envelope = _gaussian(shot_ns, sigma_ns, knots)
    points = tuple(
        tuple(
            FeaturePulse(
                port,
                transition,
                coupling_ghz,
                detuning,
                (index * phase_step) % tau,
                0.0,
                shot_ns,
                envelope,
            )
            for port, detuning, phase_step in zip(
                _TWO_PORTS, detunings_ghz, phase_steps_rad, strict=True
            )
        )
        for index in range(point_count)
    )
    return fixed_scene(replace(_INTEGER, ports=_TWO_PORTS), points, shot_ns)


@published_scene(
    "feature_single_tone_gate_long_reuse",
    default=True,
)
def single_tone_gate_long_reuse() -> SceneDeclaration:
    """single_tone_gate admits weak 384 ns resonant Integer Gaussians; 96 independent
    shot phases amortize the same shaped gate.
    """
    shot_ns, sigma_ns, knots, point_count = 384.0, 96.0, 33, 96
    transition, coupling_ghz = (0, 1), 0.0005
    envelope = _gaussian(shot_ns, sigma_ns, knots)
    points = tuple(
        (
            FeaturePulse(
                "charge",
                transition,
                coupling_ghz,
                0.0,
                (index * _PHASE_STEP_RAD) % tau,
                0.0,
                shot_ns,
                envelope,
            ),
        )
        for index in range(point_count)
    )
    return fixed_scene(_INTEGER, points, shot_ns)


@published_scene(
    "feature_dyson_detuning_sweep",
)
def dyson_detuning_sweep() -> SceneDeclaration:
    """Dyson admits 32 ns Single plateaus at 0.15 MHz and +25 to +75 MHz detuning; the
    96 shots start from the same DC Gibbs density.
    """
    shot_ns, point_count = 32.0, 96
    transition, coupling_ghz = (0, 1), 0.00015
    detuning_range_ghz = (0.025, 0.075)
    points = tuple(
        (
            FeaturePulse(
                "charge",
                transition,
                coupling_ghz,
                float(detuning),
                (index * _PHASE_STEP_RAD) % tau,
                0.0,
                shot_ns,
                _CONSTANT,
            ),
        )
        for index, detuning in enumerate(np.linspace(*detuning_range_ghz, point_count))
    )
    return fixed_scene(_SINGLE, points, shot_ns)


@published_scene(
    "feature_multitone_rwa_integer_long_pair",
    default=True,
)
def multitone_rwa_integer_long_pair() -> SceneDeclaration:
    """multitone_rwa admits weak 512 ns Integer plateaus on distinct charge ports; a
    0.015 MHz probe sits 50 MHz above the 0→1 transition.
    """
    shot_ns = 512.0
    couplings_ghz, detunings_ghz = (0.00015, 0.000015), (0.0, 0.050)
    return fixed_scene(
        replace(_INTEGER, ports=_TWO_PORTS),
        (_aligned_plateaus(shot_ns, _TWO_PORTS, couplings_ghz, detunings_ghz),),
        shot_ns,
    )


def _integer_stark_sweep(
    shot_ns: float,
    *,
    stokes_ghz: float,
    probe_ghz: float,
    probe_offsets_ghz: NDArray[np.float64],
) -> SceneDeclaration:
    """Scan a weak 0→3 probe while one 2→3 Stokes tone dresses the same port.

    Both tones are constant over the shot. stokes_ghz and probe_ghz are their
    couplings. The Stokes tone sits 100 MHz below its bare line; the offsets
    give the probe carrier from the bare 0→3 line, one shot each.
    """
    stokes = FeaturePulse(
        "charge", (2, 3), stokes_ghz, -0.100, 0.0, 0.0, shot_ns, _CONSTANT
    )
    points: Sequence[Shot] = tuple(
        (
            stokes,
            FeaturePulse(
                "charge", (0, 3), probe_ghz, offset, 0.0, 0.0, shot_ns, _CONSTANT
            ),
        )
        for offset in probe_offsets_ghz
    )
    return fixed_scene(_INTEGER, points, shot_ns)


@published_scene(
    "feature_floquet_integer_stark_short",
)
def floquet_integer_stark_short() -> SceneDeclaration:
    """96 weak probe frequencies centered on the dressed 0→3 line share a single
    off-resonant 2→3 Stokes frame; the 5.644 ns flat top sits below the k=0
    omission limit.
    """
    return _integer_stark_sweep(
        5.644,
        stokes_ghz=0.00004,
        probe_ghz=0.000002,
        probe_offsets_ghz=np.linspace(-0.0500000188, 0.0499999812, 96),
    )


@published_scene(
    "feature_floquet_integer_stark_long",
)
def floquet_integer_stark_long() -> SceneDeclaration:
    """Weak 192.804 ns plateau pair near the k=0 omission limit; 32 probe frequencies
    around 0→3 share the same off-resonant Stokes frame.
    """
    # The dressed center rounds to the bare probe line at the scan precision.
    half_width_ghz = 0.005186614
    return _integer_stark_sweep(
        192.804,
        stokes_ghz=1.2e-6,
        probe_ghz=1e-7,
        probe_offsets_ghz=np.linspace(-half_width_ghz, half_width_ghz, 32),
    )


@published_scene(
    "feature_floquet_integer_stark_plateau",
    default=True,
)
def floquet_integer_stark_plateau() -> SceneDeclaration:
    """32 weak probe frequencies scan the Stark-shifted 0→3 line for a full 1 us
    plateau; one off-resonant 2→3 Stokes frame serves every point, while direct
    integration repeats the plateau per point.
    """
    # The Stokes tone pulls the 0→3 line down by 0.3 MHz; scan ±5 MHz around it.
    shift_ghz, half_width_ghz = -0.0003, 0.005
    return _integer_stark_sweep(
        1000.0,
        stokes_ghz=0.005063,
        probe_ghz=2.075e-7,
        probe_offsets_ghz=np.linspace(
            shift_ghz - half_width_ghz, shift_ghz + half_width_ghz, 32
        ),
    )
