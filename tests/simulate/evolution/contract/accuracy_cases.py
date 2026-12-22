"""Small coherent Engine inputs shared by the accuracy matrix and consumers."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial

import numpy as np
from zcu_tools.simulate.evolution import (
    DriveTrack,
    EnvelopeSpec,
    FluxExpansion,
    FluxSchedule,
    FluxTerm,
    FluxWaveform,
    ModelSource,
    SecularDrive,
    SecularModel,
    TimelineBatch,
)
from zcu_tools.simulate.fluxonium import (
    FluxoniumNoise,
    calculate_directional_loss_rates,
    calculate_eigensystem,
    calculate_oscillator_operators,
)
from zcu_tools.simulate.resonator_mode import diagonalize_resonator
from zcu_tools.simulate.routing import RoutingHistory

from .synthetic_models import synthetic_model


@dataclass(frozen=True)
class AccuracyCase:
    """Named physical input and independently pinned accuracy targets.

    source owns model/history state; batch contains all points. families lists
    independent pinned targets. idle_family names the undriven companion needed
    alongside each target; None means no idle companion. interaction_max_step_ns
    is the independent interaction-picture reference step ceiling, in ns.
    These declarations are test expectations, not per-segment Engine routing.
    """

    name: str
    source: ModelSource
    batch: TimelineBatch
    families: tuple[str, ...]
    idle_family: str | None = None
    interaction_max_step_ns: float = 0.05


DISSIPATIVE_DC_CASES = ("dephasing_pump", "raman_decay", "raman_weak_legs")
OPENCL_CASES = (
    "sampled_gaussian_9",
    "sampled_gaussian_960",
    "sampled_cosine",
    "sampled_gaussian_960_long",
    "sampled_grouped_bath",
)


def dissipative_dc_case(name: str) -> AccuracyCase:
    """Build zero-carrier bath-assisted transfer from an initial ground state.

    Dephasing pump uses pair dephasing 0.1/ns for 1000 ns. Raman decay uses
    a 0.02/ns jump for 500 ns; weak legs use 0.0002/ns for 12500 ns.
    The latter is within a 0.01/ns rate ceiling; the former two exceed it.
    """
    if name == "dephasing_pump":
        energies = [0.0, 0.1, 0.5]
        edges = ((0, 1, 0.001),)
        jumps = ()
        phi, duration = 0.1, 1000.0
    elif name in ("raman_decay", "raman_weak_legs"):
        energies = [0.0, 0.0, 0.02, 0.2, 0.7]
        weak = name == "raman_weak_legs"
        coupling = 0.002 if weak else 0.01
        edges = ((0, 3, coupling), (1, 3, coupling))
        jumps = ((2, 3, 0.0002 if weak else 0.02),)
        phi, duration = 0.0, 12500.0 if weak else 500.0
    else:
        raise ValueError(f"unknown dissipative DC case: {name}")
    size = len(energies)
    x = np.zeros((size, size), dtype=complex)
    rates = np.zeros((size, size))
    for a, b, coupling in edges:
        x[a, b] = x[b, a] = coupling
    for target, source, rate in jumps:
        rates[target, source] = rate
    model = SecularModel(
        (0,),
        "accuracy-" + name,
        np.array(energies),
        np.eye(size, dtype=complex),
        (SecularDrive("drive", x, np.zeros_like(x)),),
        rates,
        phi * (np.ones((size, size)) - np.eye(size)),
    )
    initial = np.zeros((size, size), dtype=complex)
    initial[0, 0] = 1
    batch = timeline(1, duration)
    pulse = replace(
        drive_track(batch, EnvelopeSpec("constant"), frequency=0.0, gain=1.0),
        phase_rad=np.zeros(1),
    )
    return AccuracyCase(
        name,
        ModelSource(initial, lambda level: replace(model, level=level)),
        replace(batch, tracks=(pulse,)),
        ("slow_envelope",),
    )


def coherent_source(model: SecularModel) -> ModelSource:
    """Build a source with full complex coherence and the supplied constant bath."""
    vector = np.exp(0.7j * np.arange(len(model.energies_ghz)))
    vector /= np.linalg.norm(vector)
    return ModelSource(
        np.outer(vector, vector.conj()), lambda level: replace(model, level=level)
    )


def timeline(count: int, duration: float) -> TimelineBatch:
    """Build count independent idle timelines from zero to duration ns."""
    return TimelineBatch(
        np.arange(count),
        (),
        FluxSchedule(
            np.arange(count + 1), np.zeros(count), np.zeros((count, 1), dtype=np.int64)
        ),
        np.full(count, duration),
    )


def drive_track(
    batch: TimelineBatch,
    envelope: EnvelopeSpec,
    *,
    frequency: float = 0.13,
    gain: float = 0.05,
    port: str = "drive",
) -> DriveTrack:
    """Add a full-support tone; frequency is GHz, gain is dimensionless.

    Each point has a distinct off-grid phase to exercise density coherences.
    """
    count = len(batch.points)
    return DriveTrack(
        port,
        np.zeros(count),
        batch.end_ns,
        np.full(count, frequency),
        np.linspace(0.17, 1.37, count),
        np.full(count, gain),
        (envelope,),
        np.zeros(count, dtype=np.int64),
        np.ones(count, dtype=bool),
    )


def linear_drive_model() -> SecularModel:
    """Return a two-level 0.6 GHz model with a noncircular X-only drive and bath.

    The 2 MHz matrix element keeps omitted counterrotating terms small without
    making them vanish as they would for a circularly polarized drive.
    """
    x = np.array([[0, 0.002], [0.002, 0]], complex)
    return SecularModel(
        (0,),
        "accuracy-linear-drive",
        np.array([0.0, 0.6]),
        np.eye(2, dtype=complex),
        (SecularDrive("drive", x, np.zeros_like(x)),),
        np.array([[0.0, 1e-5], [0.0, 0.0]]),
        (np.ones((2, 2)) - np.eye(2)) * 1e-5,
    )


COMPLEX_SINGLE_GATE_CASES = (
    "single_gate_drag",
    "single_gate_fast_drag",
    "single_gate_imaginary_slope_edge",
    "single_gate_diagonal_inside",
)


def _complex_single_gate_case(name: str) -> AccuracyCase:
    if name == "single_gate_diagonal_inside":
        return single_gate_diagonal_case(inside=True)
    if name == "single_gate_imaginary_slope_edge":
        # Just inside the normalized .025/ns limit, with zero in-phase peak.
        slope = 0.025 * (1 - 1e-6)
        times = np.array([0.0, 4.0, 8.0])
        samples = 1j * (1 - slope * (times[-1] - times))
    else:
        duration_ns = 128 if name == "single_gate_drag" else 154
        times = np.arange(duration_ns + 1, dtype=float)
        if name == "single_gate_drag":
            coordinate = (times - duration_ns / 2) / (duration_ns / 4)
            in_phase = np.exp(-0.5 * coordinate**2)
            derivative = -coordinate * in_phase / (duration_ns / 4)
        else:
            # FAST-DRAG uses a cosine series for I and its derivative for Q.
            angular = 2 * np.pi / duration_ns
            angle = angular * times
            in_phase = 0.5 * (1 - np.cos(angle)) + 0.1 * (1 - np.cos(2 * angle))
            derivative = angular * (0.5 * np.sin(angle) + 0.2 * np.sin(2 * angle))
        samples = in_phase + 12j * derivative
    envelope = EnvelopeSpec("sampled", np.asarray(samples, dtype=np.complex128), times)
    batch = timeline(2, float(times[-1]))
    return AccuracyCase(
        name,
        coherent_source(linear_drive_model()),
        replace(batch, tracks=(drive_track(batch, envelope, frequency=0.6, gain=1.0),)),
        ("single_tone_gate",),
    )


def single_gate_diagonal_case(
    *, inside: bool, complex_envelope: bool = True
) -> AccuracyCase:
    """Build a 64 ns diagonal-spread case for the 1e-3 gate budget.

    Use a spread just inside the bound if inside is true, and a real
    envelope if complex_envelope is false.
    """
    a = np.exp(-0.5)
    q = a / 32 if complex_envelope else 0.0
    envelope = EnvelopeSpec(
        "sampled", np.array([a + 1j * q, 1.0, a - 1j * q]), np.array([0.0, 32.0, 64.0])
    )
    # With unit peak and gain, π*64*4.97e-6 is just below 1e-3. The
    # common-mode offset is larger than this spread but cannot change density.
    diagonal = [0.0001, 0.00010497] if inside else [0.0, 0.00028]
    model = SecularModel(
        (0,),
        "single-gate-diagonal",
        np.array([0.0, 0.6]),
        np.eye(2, dtype=complex),
        (SecularDrive("drive", np.diag(diagonal), np.zeros((2, 2), dtype=complex)),),
        np.zeros((2, 2)),
        np.zeros((2, 2)),
    )
    batch = timeline(1, 64.0)
    pulse = replace(
        drive_track(batch, envelope, frequency=4.5 / 64, gain=1.0),
        phase_rad=np.array([-np.pi / 2]),
    )
    shape = "complex" if complex_envelope else "real"
    case_suffix = ("inside" if complex_envelope else "inside_real") if inside else shape
    return AccuracyCase(
        f"single_gate_diagonal_{case_suffix}",
        coherent_source(model),
        replace(batch, tracks=(pulse,)),
        ("single_tone_gate",) if inside else (),
    )


def adiabatic_case() -> AccuracyCase:
    """Build an undriven 8 ns flux ramp with a weak, noncommuting flux term.

    The ramp starts in the DC basis. Its small motion keeps nonadiabatic
    transitions small; the nonzero bath still tests full density coherences.
    """
    model = linear_drive_model()
    source = coherent_source(model)
    expansion = FluxExpansion(
        np.diag(model.energies_ghz).astype(complex),
        (FluxTerm(0, "sin_2pi", model.drives[0].in_phase_ghz * 0.1),),
    )
    source = ModelSource(source.initial_density, source.model, expansion)
    batch = replace(
        timeline(2, 8.0),
        flux_waveform=FluxWaveform(
            np.array([0, 3, 6]),
            np.tile([0.0, 3.0, 8.0], 2),
            np.tile([[0.0], [0.01], [0.02]], (2, 1)),
        ),
    )
    return AccuracyCase("adiabatic_ramp", source, batch, ("adiabatic_map",))


def linear_case(*, shaped: bool) -> AccuracyCase:
    """Build a coherent 24 ns X-only drive, sampled if shaped, else constant.

    Sampled controls exercise gate, Sambe and period playback. Constant controls
    exercise single-tone RWA. Both include decay and off-grid carrier phases.
    """
    batch = timeline(2, 24.0)
    # Real smooth samples satisfy the single-tone gate's slope/curvature
    # domain; X-only polarization still has counterrotating dynamics.
    envelope = (
        EnvelopeSpec(
            "sampled", np.array([0.8, 1.0, 0.8], complex), np.array([0.0, 12.0, 24.0])
        )
        if shaped
        else EnvelopeSpec("constant")
    )
    batch = replace(
        batch, tracks=(drive_track(batch, envelope, frequency=0.6, gain=0.08),)
    )
    families = (
        ("single_tone_gate", "shaped_sambe", "period_table")
        if shaped
        else ("single_tone_rwa",)
    )
    return AccuracyCase(
        "linear_shaped" if shaped else "linear_plateau",
        coherent_source(linear_drive_model()),
        batch,
        families,
    )


def cheap_sampled_case(*, nearby: bool) -> AccuracyCase:
    """Build a smooth sampled three-level case with cheap unexpanded RWA.

    nearby=True uses 0.6/0.6001 GHz carriers; False uses 0.6/0.73 GHz.
    Each case has two 384 ns points, complex coherence and a secular bath.
    Nonflat samples prevent constant-plateau extraction. The nearby pair
    passes measured admission; the separated pair falls back to direct.
    """
    name = "cheap_sampled_nearby" if nearby else "cheap_sampled_separated"
    # Circular adjacent transitions retain one three-state component (real
    # dimension 9), with no omitted edges to restore. Both rows previously
    # qualified for the cheap-RWA exemption from common-frame pricing.
    positive = np.diag(np.full(2, 0.001), 1).astype(complex)
    drive = SecularDrive("a", positive + positive.T, 1j * (positive - positive.T))
    model = SecularModel(
        (0,),
        "cheap-sampled-three-level",
        np.array([0.0, 0.6, 1.2]),
        np.eye(3, dtype=complex),
        (drive, replace(drive, name="b")),
        np.array([[0.0, 1e-5, 0.0], [0.0, 0.0, 2e-5], [0.0, 0.0, 0.0]]),
        (np.ones((3, 3)) - np.eye(3)) * 1e-5,
    )
    batch = timeline(2, 384.0)
    envelope = EnvelopeSpec(
        "sampled", np.array([0.8, 1.0, 0.9], complex), np.array([0.0, 192.0, 384.0])
    )
    batch = replace(
        batch,
        tracks=(
            drive_track(batch, envelope, frequency=0.6, gain=0.08, port="a"),
            drive_track(
                batch,
                envelope,
                frequency=0.6001 if nearby else 0.73,
                gain=0.05,
                port="b",
            ),
        ),
    )
    families = ("multitone_rwa", "common_frame") if nearby else ("dop853",)
    return AccuracyCase(name, coherent_source(model), batch, families)


def joint_case(*, constant: bool) -> AccuracyCase:
    """Build a four-level two-port case with a complete 20-point inventory.

    Both the constant and short sampled envelopes permit multitone_rwa/dop853.
    Return a fresh source/history with coherence, relaxation and dephasing.
    """
    name = "joint_constant" if constant else "joint_gate_inventory"
    a, b = np.zeros((4, 4), complex), np.zeros((4, 4), complex)
    a[0, 2] = a[1, 3] = 0.002
    b[0, 1] = b[2, 3] = 0.002
    model = SecularModel(
        (0,),
        "accuracy-joint-gate",
        np.array([0.0, 0.3, 0.6, 0.9]),
        np.eye(4, dtype=complex),
        (
            SecularDrive("a", a + a.T, np.zeros_like(a)),
            SecularDrive("b", b + b.T, np.zeros_like(b)),
        ),
        np.array([[0, 1e-5, 2e-5, 0], [0, 0, 0, 2e-5], [0, 0, 0, 1e-5], [0, 0, 0, 0]]),
        (np.ones((4, 4)) - np.eye(4)) * 1e-5,
    )
    batch = timeline(20, 1.5)
    shaped = EnvelopeSpec("sampled", np.ones(3, complex), np.array([0.0, 0.75, 1.5]))
    batch = replace(
        batch,
        tracks=(
            drive_track(batch, shaped, frequency=0.6, gain=0.08, port="a"),
            drive_track(batch, shaped, frequency=0.3, gain=0.08, port="b"),
        ),
    )
    if constant:
        batch = replace(
            batch,
            tracks=tuple(
                replace(track, envelopes=(EnvelopeSpec("constant"),))
                for track in batch.tracks
            ),
        )
    return AccuracyCase(
        name, coherent_source(model), batch, ("multitone_rwa", "dop853")
    )


def sampled_multitone_risk_case() -> AccuracyCase:
    """Build a phase-varied dual-tone sequence with an excited-state omission risk.

    The weak point and strong point both pass omission proxies. Abrupt nonzero
    pulse endpoints and different phases make omitted off-resonant coherences
    survive across pulses. The isolated ground state cannot expose this error.
    """
    energies = np.array([0.0, 0.2, 0.8, 1.1])
    a, b = np.zeros((4, 4), complex), np.zeros((4, 4), complex)
    a[1, 2], b[2, 3] = 0.003, 0.002
    model = SecularModel(
        (0,),
        "sampled-multitone-excited-risk",
        energies,
        np.eye(4, dtype=complex),
        (
            SecularDrive("a", a + a.T, 1j * (a - a.T)),
            SecularDrive("b", b + b.T, 1j * (b - b.T)),
        ),
        np.zeros((4, 4)),
        np.zeros((4, 4)),
    )
    duration = 8.0
    phases = (0.13, -1.35, 0.41, 1.91, -0.7, 2.8)
    batch = timeline(2, duration * len(phases))
    envelope = EnvelopeSpec(
        "sampled", np.array([0.8, 1.0, 0.9], complex), np.array([0.0, 3.0, duration])
    )
    tracks = []
    for index, phase in enumerate(phases):
        start = index * duration
        for port, carrier, gain in (("a", 0.69, 0.8), ("b", 0.31, 0.6)):
            track = drive_track(
                batch, envelope, frequency=carrier, gain=gain, port=port
            )
            tracks.append(
                replace(
                    track,
                    start_ns=np.full(2, start),
                    duration_ns=np.full(2, duration),
                    phase_rad=np.full(2, phase - 2 * np.pi * carrier * start),
                    amplitude=np.array([gain * 0.002, gain]),
                )
            )
    return AccuracyCase(
        "sampled_multitone_phase_sequence",
        coherent_source(model),
        replace(batch, tracks=tuple(tracks)),
        ("dop853",),
    )


def sampled_multitone_short_sweep_case() -> AccuracyCase:
    """Build a held-out 25 ns frequency sweep with 32 retained levels."""
    case = joint_case(constant=True)
    base = case.source.model((0,))
    size = 32
    model = SecularModel(
        (0,),
        "sampled-multitone-short-sweep-32",
        np.r_[base.energies_ghz, np.linspace(1.7, 5.2, size - 4)],
        np.eye(size, dtype=complex),
        tuple(
            SecularDrive(
                drive.name,
                np.pad(drive.in_phase_ghz, ((0, size - 4), (0, size - 4))),
                np.pad(drive.quadrature_ghz, ((0, size - 4), (0, size - 4))),
            )
            for drive in base.drives
        ),
        np.pad(base.rates_per_ns, ((0, size - 4), (0, size - 4))),
        (np.ones((size, size)) - np.eye(size)) * 1e-5,
    )
    duration = 25.0
    batch = timeline(3, duration)
    knots = np.linspace(0.0, duration, 9)
    envelope = EnvelopeSpec(
        "sampled", np.sin(np.pi * knots / duration).astype(complex), knots
    )
    return AccuracyCase(
        "sampled_multitone_short_sweep_32",
        coherent_source(model),
        replace(
            batch,
            tracks=(
                drive_track(batch, envelope, frequency=0.6, gain=0.08, port="a"),
                replace(
                    drive_track(batch, envelope, gain=0.08, port="b"),
                    frequency_ghz=np.array([0.278, 0.302, 0.317]),
                ),
            ),
        ),
        ("multitone_rwa", "dop853"),
    )


def multitone_phase_case(
    shape: str, repeats: int, *, varying_phases: bool = True, gain: float = 0.6
) -> AccuracyCase:
    """Build repeated 4 ns dual-tone gates on a coherent three-level model.

    Gaussian, flat-top, arbitrary real samples and Gaussian-plus-derivative
    DRAG use distinct ports with noncircular, cross-coupled quadratures.
    constant_sampled uses the arbitrary samples on one port and a constant
    envelope on the other. Every pulse shares envelope content and offsets;
    varying_phases changes both common-origin carrier phases independently.
    A nonzero bath exercises the four-way secular split on full densities.
    """
    duration = 4.0
    times = np.linspace(0, duration, 9)
    if shape == "gaussian":
        samples = np.exp(-0.5 * ((times - 2) / 0.8) ** 2)
    elif shape == "flat_top":
        samples = np.minimum(1.0, np.minimum(times, duration - times))
    elif shape in ("sampled", "constant_sampled"):
        samples = np.array([0.12, 0.8, 0.35, 1.0, 0.62, 0.9, 0.25, 0.55, 0.08])
    elif shape == "drag":
        gaussian = np.exp(-0.5 * ((times - 2) / 0.8) ** 2)
        samples = gaussian * (1 - 0.6j * (times - 2) / 0.8**2)
    else:
        raise ValueError(f"unknown gate shape: {shape}")
    envelope = EnvelopeSpec("sampled", samples.astype(complex), times)
    x = np.array([[0.01, 0.04, 0.015], [0.04, -0.01, 0.025], [0.015, 0.025, 0]])
    y = 1j * np.array([[0, 0.012, 0.007], [-0.012, 0, 0.009], [-0.007, -0.009, 0]])
    model = SecularModel(
        (0,),
        "accuracy-dual-phase-gate",
        np.array([0.0, 0.3, 0.7]),
        np.eye(3, dtype=complex),
        (
            SecularDrive("a", x.astype(complex), y),
            SecularDrive("b", (0.7 * x[::-1, ::-1]).astype(complex), -0.6 * y),
        ),
        np.array([[0.0, 1e-5, 2e-5], [0.0, 0.0, 1e-5], [0.0, 0.0, 0.0]]),
        (np.ones((3, 3)) - np.eye(3)) * 1e-5,
    )
    batch = timeline(1, repeats * duration)
    tracks = []
    for pulse in range(repeats):
        for slot, frequency in enumerate((0.3, -0.47)):
            phase = (0.137, 1.531)[slot]
            if varying_phases:
                phase += pulse * (0.739, -1.117)[slot]
            track = drive_track(
                timeline(1, duration),
                EnvelopeSpec("constant")
                if shape == "constant_sampled" and slot == 0
                else envelope,
                frequency=frequency,
                gain=gain * (1 if slot == 0 else -0.8),
                port=("a", "b")[slot],
            )
            tracks.append(
                replace(
                    track,
                    start_ns=np.array([pulse * duration]),
                    phase_rad=np.array([phase]),
                )
            )
    return AccuracyCase(
        f"dual_phase/{shape}/{repeats}/{varying_phases}/{gain}",
        coherent_source(model),
        replace(batch, tracks=tuple(tracks)),
        ("multitone_gate",),
    )


def common_frame_case(name: str) -> AccuracyCase:
    """Build nearby_carriers or either cheap_sampled_* pricing input.

    nearby_carriers uses two short constant X-only tones. The two
    cheap_sampled names use cheap_sampled_case with its near/far carriers.
    All return fresh source/history and coherent dissipative models.
    Unknown names raise ValueError.
    """
    if name in ("cheap_sampled_nearby", "cheap_sampled_separated"):
        return cheap_sampled_case(nearby=name == "cheap_sampled_nearby")
    if name != "nearby_carriers":
        raise ValueError(f"unknown common-frame case: {name}")
    constant = EnvelopeSpec("constant")
    model = linear_drive_model()
    batch = timeline(2, 6.5)
    batch = replace(
        batch,
        tracks=(
            drive_track(batch, constant, frequency=0.6, gain=0.08),
            drive_track(batch, constant, frequency=0.63, gain=0.05),
        ),
    )
    families = ("common_frame",)
    return AccuracyCase(name, coherent_source(model), batch, families)


def _sideband_model(kappa: float) -> tuple[SecularModel, dict[tuple[int, int], int]]:
    """Dress six parent levels with three photons and index states by (parent, photon).

    kappa is the bare cavity decay rate in 1/ns.

    Each pairwise loss line is an independent jump, so coherence shared between
    photon numbers is lost with every photon. The reference solver uses this same
    model, which makes the matrix a kernel comparison, not a cavity prediction.
    """
    params, flux, cutoff, photons = (4.0, 1.0, 1.0), 0.40, 30, 3
    native = calculate_oscillator_operators(params, cutoff=cutoff)
    angle = 2 * np.pi * flux
    parent = (
        native.static_ghz
        + np.cos(angle) * native.cosine_ghz
        + np.sin(angle) * native.sine_ghz
    )
    _, parent_vectors = np.linalg.eigh(parent)
    dressed = diagonalize_resonator(parent, 0.08 * native.charge, 6.0, photons)
    cavity = np.eye(photons)
    overlaps = np.abs(np.kron(parent_vectors, cavity).conj().T @ dressed.vectors) ** 2
    dominant = {
        int(np.argmax(overlaps[q * photons + k])): (q, k)
        for q in range(6)
        for k in range(photons)
    }
    assert len(dominant) == 6 * photons, "two labels share one dressed state"
    indices = sorted(dominant)
    retained = dressed.vectors[:, indices]
    energies = dressed.energies_ghz[indices]
    rates = kappa * np.abs(dressed.project_lowering(indices)) ** 2
    rates *= energies[:, None] < energies[None, :]
    parent_rates = calculate_directional_loss_rates(
        params,
        flux,
        calculate_eigensystem(params, flux, cutoff=cutoff, evals_count=cutoff),
        FluxoniumNoise(q_cap=1e6),
        cutoff=cutoff,
        temperature_k=0,
    )
    for target, source in zip(*np.nonzero(parent_rates), strict=True):
        jump = np.outer(parent_vectors[:, target], parent_vectors[:, source].conj())
        projected = retained.conj().T @ np.kron(jump, cavity) @ retained
        rates += parent_rates[target, source] * np.abs(projected) ** 2
    np.fill_diagonal(rates, 0)
    drive = retained.conj().T @ np.kron(native.charge, cavity) @ retained
    model = SecularModel(
        (0,),
        "single-tone-sideband",
        energies,
        np.eye(len(indices), dtype=complex),
        (SecularDrive("drive", drive, np.zeros_like(drive)),),
        rates,
        np.zeros_like(rates),
    )
    return model, {dominant[index]: i for i, index in enumerate(indices)}


def single_tone_sideband_case() -> AccuracyCase:
    """Build the synthetic 600 ns single-tone reset with five cavity lifetimes idle.

    Full native cutoff 30 is dressed before retaining six parent levels times
    three photons. Flux is 0.40, fr=6 GHz, g=0.08 GHz, kappa/(2*pi)=5 MHz.
    The charge tone drives dressed |e,0> to |g,1> at g_sb=1 MHz; the initial
    state is |e,0>. Intrinsic capacitive Q=1e6 loss remains active at zero K.
    Plateau targets are floquet_period and t6, each with the t4 idle companion.
    """
    kappa = 2 * np.pi * 0.005
    model, label_to_index = _sideband_model(kappa)
    excited = label_to_index[(1, 0)]
    photon = label_to_index[(0, 1)]
    initial = np.zeros_like(model.eigenvectors)
    initial[excited, excited] = 1
    source = ModelSource(initial, lambda level: replace(model, level=level))
    batch = timeline(1, 600.0 + 5 / kappa)
    track = drive_track(
        batch,
        EnvelopeSpec("constant"),
        frequency=float(model.energies_ghz[photon] - model.energies_ghz[excited]),
        gain=2 * 0.001 / abs(model.drives[0].in_phase_ghz[photon, excited]),
    )
    batch = replace(batch, tracks=(replace(track, duration_ns=np.array([600.0])),))
    return AccuracyCase(
        "single_tone_sideband",
        source,
        batch,
        ("floquet_period", "t6"),
        idle_family="t4",
    )


def _grouped_opencl_case() -> AccuracyCase:
    # The spectator flips across complex jump amplitudes. The unequal gaps
    # of the two qubit coherences make their relative H0 phase time-dependent.
    up, down = 0.004, 0.007
    rates = np.zeros((4, 4))
    rates[1, 0] = rates[3, 2] = up
    rates[0, 1] = rates[2, 3] = down
    drive = np.zeros((4, 4), dtype=np.complex128)
    drive[0, 2] = drive[2, 0] = drive[1, 3] = drive[3, 1] = 0.004
    model = SecularModel(
        (0,),
        "accuracy-sampled-grouped-bath",
        np.array([0.0, 0.029, 0.083, 0.1145]),
        np.eye(4, dtype=complex),
        (SecularDrive("drive", drive, np.zeros_like(drive)),),
        rates,
        np.zeros_like(rates),
        coherence_groups=(
            ((1, 0, complex(np.sqrt(up))), (3, 2, 1j * np.sqrt(up))),
            ((0, 1, complex(np.sqrt(down))), (2, 3, -1j * np.sqrt(down))),
        ),
    )
    initial = np.array([1, 0, 1j, 0]) / np.sqrt(2)
    duration = 120.0
    batch = timeline(1, duration)
    envelope = EnvelopeSpec(
        "sampled", np.array([0.2, 1.0 + 0.3j, 0.4]), np.linspace(0, duration, 3)
    )
    tracks = (
        drive_track(batch, envelope, frequency=0.083, gain=0.25),
        drive_track(batch, envelope, frequency=0.11, gain=0.2),
    )
    return AccuracyCase(
        "sampled_grouped_bath",
        ModelSource(
            np.outer(initial, initial.conj()), lambda level: replace(model, level=level)
        ),
        replace(batch, tracks=tracks),
        ("dop853",),
        interaction_max_step_ns=0.5,
    )


def _opencl_case(name: str) -> AccuracyCase:
    if name == "sampled_grouped_bath":
        return _grouped_opencl_case()
    large_model = name == "sampled_gaussian_960"
    long = name == "sampled_gaussian_960_long"
    cosine = name == "sampled_cosine"
    model = synthetic_model(21 if large_model else 3)
    duration = 1000.0 if long else 100.0
    count = 1 if large_model or long else 2
    knots = 960 if large_model or long else 41 if cosine else 9
    times = np.linspace(0.0, duration, knots, endpoint=not large_model)
    samples = (
        np.sin(np.pi * times / duration) ** 2
        if cosine
        else np.exp(-0.5 * ((times - duration / 2) / (duration / 6)) ** 2)
    )
    envelope = EnvelopeSpec("sampled", samples.astype(np.complex128), times)
    batch = timeline(count, duration)
    tracks = (
        drive_track(batch, envelope, frequency=0.129, gain=0.003),
        drive_track(batch, envelope, frequency=0.17, gain=-0.007),
    )
    # The dense case has a CPU idle tail after the GPU returns a density.
    if large_model:
        batch = replace(batch, end_ns=batch.end_ns + 2.3)
    return AccuracyCase(
        name,
        coherent_source(model),
        replace(batch, tracks=tracks),
        ("dop853",),
        idle_family="t4" if large_model else None,
    )


CPU_DP54_CASES = (
    "cpu_dp54_short_sampled",
    "cpu_dp54_two_tone_960",
    "cpu_dp54_duration_edge",
)


def cpu_dp54_case(name: str) -> AccuracyCase:
    """Build a synthetic sampled dop853 accuracy case with a fresh source.

    Each case plays two tones on one coherent point. The 100 ns, 24-level
    case uses 960 knots per tone; the 3-level cases use nine knots at 100 or
    10,000 ns. Unknown names raise ValueError.
    """
    if name not in CPU_DP54_CASES:
        raise ValueError(f"unknown CPU DP5(4) case: {name}")
    dense = name == "cpu_dp54_two_tone_960"
    duration_edge = name == "cpu_dp54_duration_edge"
    duration = 10_000.0 if duration_edge else 100.0
    times = np.linspace(0.0, duration, 960 if dense else 9, endpoint=not dense)
    samples = np.exp(-0.5 * ((times - duration / 2) / (duration / 6)) ** 2)
    envelope = EnvelopeSpec("sampled", samples.astype(np.complex128), times)
    second = (
        EnvelopeSpec(
            "sampled", (1 + 0.3j) * np.sin(np.pi * times / duration) ** 2, times
        )
        if dense
        else envelope
    )
    batch = timeline(1, duration)
    tracks = (
        drive_track(batch, envelope, frequency=0.129, gain=0.003),
        drive_track(batch, second, frequency=0.17, gain=-0.007),
    )
    return AccuracyCase(
        name,
        coherent_source(synthetic_model(24 if dense else 3)),
        replace(batch, tracks=tracks),
        ("dop853",),
        # At 10 µs the adaptive, knot-stopped oracle does not need 200,000
        # steps at each tolerance just to obey the default ceiling.
        interaction_max_step_ns=0.5 if duration_edge else 0.05,
    )


def accuracy_case(name: str) -> AccuracyCase:
    """Build an isolated matrix input; unknown names raise ValueError.

    Names: idle_coherence, weak_plateau, strong_plateau, shaped_complex,
    two_carriers, continuous_flux, joint_gate_inventory, joint_constant, low_carrier,
    linear_shaped, linear_plateau, nearby_carriers, cheap_sampled_nearby,
    cheap_sampled_separated, adiabatic_ramp, single_tone_sideband,
    COMPLEX_SINGLE_GATE_CASES, single_gate_diagonal_inside_real, dephasing_pump,
    raman_decay, raman_weak_legs,
    and the OPENCL_CASES.
    Each call
    owns a fresh source/history. The joint gate keeps its 20-point inventory.
    """
    if name in DISSIPATIVE_DC_CASES:
        return dissipative_dc_case(name)
    if name in OPENCL_CASES:
        return _opencl_case(name)
    if name in COMPLEX_SINGLE_GATE_CASES:
        return _complex_single_gate_case(name)
    specialized: dict[str, Callable[[], AccuracyCase]] = {
        "linear_shaped": partial(linear_case, shaped=True),
        "linear_plateau": partial(linear_case, shaped=False),
        "nearby_carriers": partial(common_frame_case, "nearby_carriers"),
        "cheap_sampled_nearby": partial(common_frame_case, "cheap_sampled_nearby"),
        "cheap_sampled_separated": partial(
            common_frame_case, "cheap_sampled_separated"
        ),
        "adiabatic_ramp": adiabatic_case,
        "joint_gate_inventory": partial(joint_case, constant=False),
        "sampled_multitone_phase_sequence": sampled_multitone_risk_case,
        "sampled_multitone_short_sweep_32": sampled_multitone_short_sweep_case,
        "joint_constant": partial(joint_case, constant=True),
        "single_tone_sideband": single_tone_sideband_case,
        "single_gate_diagonal_inside_real": partial(
            single_gate_diagonal_case, inside=True, complex_envelope=False
        ),
    }
    if name in specialized:
        return specialized[name]()
    model = synthetic_model()
    batch = timeline(2, 1.5)
    constant = EnvelopeSpec("constant")
    shaped = EnvelopeSpec(
        "sampled",
        np.array([0.2 + 0.1j, 1.0 - 0.3j, 0.4 + 0.2j]),
        np.array([0.0, 0.6, 1.5]),
    )
    if name == "idle_coherence":
        families = ("t4",)
    elif name == "weak_plateau":
        batch = replace(batch, tracks=(drive_track(batch, constant, gain=4e-5),))
        families = ("dyson", "floquet_period", "t6")
    elif name == "strong_plateau":
        batch = replace(
            batch, tracks=(drive_track(batch, constant, frequency=0.7, gain=0.08),)
        )
        families = ("floquet_period", "t6")
    elif name == "shaped_complex":
        batch = replace(batch, tracks=(drive_track(batch, shaped),))
        families = ("dop853",)
    elif name == "two_carriers":
        model = replace(
            model,
            drives=tuple(
                replace(
                    d,
                    in_phase_ghz=d.in_phase_ghz * 0.001,
                    quadrature_ghz=d.quadrature_ghz * 0.001,
                )
                for d in model.drives
            ),
        )
        batch = replace(
            batch,
            tracks=(
                drive_track(batch, constant, frequency=3.7, gain=0.1),
                drive_track(batch, constant, frequency=0.11, gain=0.002),
            ),
        )
        families = ("floquet", "dop853")
    elif name == "continuous_flux":
        source = coherent_source(model)
        expansion = FluxExpansion(
            np.diag(model.energies_ghz).astype(complex),
            (FluxTerm(0, "sin_2pi", model.drives[0].in_phase_ghz * 0.01),),
        )
        source = ModelSource(source.initial_density, source.model, expansion)
        waveform = FluxWaveform(
            np.array([0, 3, 6]),
            np.tile([0.0, 0.7, 1.5], 2),
            np.tile([[0.0], [0.1], [-0.05]], (2, 1)),
        )
        batch = replace(
            batch, tracks=(drive_track(batch, shaped),), flux_waveform=waveform
        )
        return AccuracyCase(name, source, batch, ("flux_dop853",))
    elif name == "low_carrier":
        model = linear_drive_model()
        batch = timeline(2, 8.0)
        batch = replace(
            batch, tracks=(drive_track(batch, constant, frequency=0.02, gain=0.2),)
        )
        families = ("slow_envelope",)
    else:
        raise ValueError(f"unknown accuracy case: {name}")
    return AccuracyCase(name, coherent_source(model), batch, families)


def multisegment_case() -> AccuracyCase:
    """Build the accuracy table's complete idle/drive/idle sequence."""
    case = accuracy_case("weak_plateau")
    pulse = replace(
        case.batch.tracks[0],
        start_ns=np.full(2, 0.3),
        duration_ns=np.full(2, 0.9),
        amplitude=np.full(2, 0.05),
    )
    return replace(
        case,
        name="multisegment/final",
        batch=replace(case.batch, tracks=(pulse,), segment_boundaries=((0.7,), (0.7,))),
    )


def history_case(count: int, history: RoutingHistory) -> AccuracyCase:
    """Build count shaped 24 ns gates sharing caller-owned routing history.

    Two points are cold Sambe; an eight-point inventory makes later two-point
    inputs choose single_tone_gate. families is empty because this case checks
    default dispatch rather than independent pinned routes.
    """
    x = np.array([[0, 0.002], [0.002, 0]], complex)
    model = SecularModel(
        (0,),
        "accuracy-history",
        np.array([0.0, 0.6]),
        np.eye(2, dtype=complex),
        (SecularDrive("drive", x, np.zeros_like(x)),),
        np.array([[0.0, 1e-5], [0.0, 0.0]]),
        (np.ones((2, 2)) - np.eye(2)) * 1e-5,
    )
    src = coherent_source(model)
    source = ModelSource(src.initial_density, src.model, history=history)
    batch = timeline(count, 24.0)
    envelope = EnvelopeSpec(
        "sampled", np.array([0.8, 1.0, 0.8], complex), np.array([0.0, 12.0, 24.0])
    )
    batch = replace(
        batch, tracks=(drive_track(batch, envelope, frequency=0.6, gain=0.08),)
    )
    return AccuracyCase("history_gate", source, batch, ())
