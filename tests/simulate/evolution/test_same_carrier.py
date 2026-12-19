"""Same-carrier drive folding at the public Engine boundary."""

from collections.abc import Mapping
from contextlib import closing
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
from numpy.typing import NDArray
from zcu_tools.simulate import routing
from zcu_tools.simulate.boundary import TimeBase
from zcu_tools.simulate.evolution import (
    CaptureBuffer,
    DriveTiming,
    DriveTrack,
    Engine,
    EnvelopeSpec,
    ModelSource,
    NoValidKernel,
    SecularDrive,
    SecularModel,
    TimelineBatch,
    canonical_json,
    physical_input,
    read_capture_metadata,
    read_frozen_input,
    reference_key,
    write_frozen_input,
)
from zcu_tools.simulate.evolution.kernel import GuardResult, KernelContext, SegmentTable
from zcu_tools.simulate.evolution.kernels._carrier_reuse import CarrierWorkspace
from zcu_tools.simulate.evolution.kernels.floquet import FloquetKernel
from zcu_tools.simulate.evolution.kernels.multitone_rwa import MultitoneRWAKernel
from zcu_tools.simulate.routing import RoutingHistory

from ._engine import RecordingKernel, batch, folded_origin_batch, run, source, track
from .contract.floquet_cases import floquet_case

pytestmark = pytest.mark.sim


def _drives():
    return (
        SecularDrive(
            "a",
            np.array([[0.2, 0.4j, 0], [-0.4j, -0.1, 0.3], [0, 0.3, 0.1]]),
            np.array([[0.1, -0.2, 0.3j], [-0.2, 0.2, 0], [-0.3j, 0, -0.1]]),
        ),
        SecularDrive(
            "b",
            np.array([[0.1, 0.3, 0.2j], [0.3, 0.1, 0], [-0.2j, 0, -0.1]]),
            np.array([[0.2, 0, 0.4], [0, -0.3, 0.1j], [0.4, -0.1j, 0.1]]),
        ),
    )


def _source(*drives: SecularDrive):
    base = source()
    return ModelSource(
        base.initial_density,
        lambda level: replace(
            base.model(level),
            drives=tuple(
                replace(drive, in_phase_ghz=drive.in_phase_ghz * (1 + 0.2 * level[0]))
                for drive in drives
            ),
        ),
    )


def test_exact_folded_phase_survives_another_tracks_boundary_and_frozen_replay(
    tmp_path,
):
    clock = TimeBase(Fraction(3000))
    envelope = EnvelopeSpec("sampled", np.array([0.3, 0.7]), np.array([0.0, 13.0]))
    seed = track(1, envelope)
    densities = []
    with (
        closing(_source(*_drives())) as src,
        closing(Engine(1, backend="cpu")) as engine,
    ):
        for origin in (0, 3 * 2**41):
            first = replace(
                _clocked_track(seed, clock, origin, 1, 64),
                port="a",
                amplitude=np.array([0.1]),
            )
            second = replace(first, port="b", amplitude=np.array([-0.07]))
            splitter = replace(
                _clocked_track(seed, clock, origin, 35, 30),
                port="a",
                amplitude=np.array([0.04]),
            )
            timeline = replace(
                batch(1),
                tracks=(first, second, splitter),
                start_ns=first.start_ns,
                end_ns=clock.ns(np.array([origin + 65])),
                initial_densities=src.initial_density[None],
            )
            result = routing.evolve(
                engine, src, (timeline,), families=("dop853",), budget=1e-8
            )
            assert result.paths.segments_by_kernel == {"dop853": 2}
            densities.append(result.densities)
        path = tmp_path / "exact.json"
        write_frozen_input(path, src, timeline)
        restored = read_frozen_input(path)
        with closing(restored.source):
            selected = restored.batch.select_points([0])
            assert reference_key(restored.source, selected) == reference_key(
                src, timeline
            )
            float_only = replace(
                timeline,
                tracks=tuple(replace(t, exact_timing=None) for t in timeline.tracks),
            )
            assert reference_key(src, timeline) != reference_key(src, float_only)
            replay = routing.evolve(
                engine, restored.source, (selected,), families=("dop853",), budget=1e-8
            )
            np.testing.assert_array_equal(replay.densities, densities[-1])
    np.testing.assert_allclose(*densities, rtol=0, atol=1e-9)


def _clocked_track(
    seed: DriveTrack, clock: TimeBase, origin: int, onset: int, duration: int
) -> DriveTrack:
    starts = np.array([origin + onset], dtype=np.int64)
    lengths = np.array([duration], dtype=np.int64)
    return replace(
        seed,
        start_ns=clock.ns(starts),
        duration_ns=clock.ns(lengths),
        phase_reference_ns=clock.exact_ns(origin),
        exact_timing=DriveTiming(clock, starts, lengths, (39,)),
    )


def test_equal_support_at_one_carrier_admits_a_single_tone_family():
    pulse = replace(
        track(1, EnvelopeSpec("constant")),
        port="a",
        frequency_ghz=np.array([-0.02]),
        amplitude=np.array([-0.3]),
        phase_rad=np.array([0.4]),
    )
    other = replace(
        pulse, port="b", amplitude=np.array([0.2]), phase_rad=np.array([-0.9])
    )
    timeline = replace(batch(1), tracks=(pulse, other))

    result = run(
        Engine(1), _source(*_drives()), (timeline,), families=("slow_envelope",)
    )

    assert result.paths.segments_by_kernel == {"slow_envelope": 1}


def _sampled_pair() -> tuple[DriveTrack, DriveTrack]:
    samples = np.array([0j, 0.25 + 0.1j, 0.5 - 0.14j, 0j])
    times = np.array([0.0, 1.0, 2.0, 3.0])
    envelope = EnvelopeSpec("sampled", samples, times)
    scaled = EnvelopeSpec("sampled", (0.3 - 0.8j) * samples, times)
    pulse = replace(track(1, envelope), port="a")
    return pulse, replace(pulse, port="b", envelopes=(scaled,))


def _origin_outputs(
    families: tuple[str, ...] | None,
    *,
    phase_only: bool = False,
) -> list[NDArray[np.complex128]]:
    drive = np.array([[0, 0.0575], [0.0575, 0]], dtype=complex)
    zero = np.zeros_like(drive)
    model = SecularModel(
        (0,),
        "folded-origin-qubit",
        np.array([0.0, 1.125]),
        np.eye(2, dtype=complex),
        tuple(SecularDrive(port, drive, zero) for port in ("a", "b")),
        np.zeros((2, 2)),
        np.zeros((2, 2)),
    )
    states = np.array([[1, 0], [0, 1], [1, 1], [1, 1j]], dtype=complex)
    states[2:] /= np.sqrt(2)
    initial = states[:, :, None] * states[:, None, :].conj()
    # Two sampled knots exclude the gate, leaving the shaped period routes.
    envelope = EnvelopeSpec("sampled", np.array([0.2, 1.0]), np.array([0.0, 64.0]))
    outputs = []
    baseline_route = None
    with (
        closing(ModelSource(initial[0], lambda _: model)) as src,
        closing(Engine(1, backend="cpu")) as engine,
    ):
        for shift in (0.0, 137.0) if phase_only else (0.0, 137.0, 136.0):
            timeline = folded_origin_batch(
                initial,
                envelope,
                64.0,
                shift=0.0 if phase_only else shift,
            )
            if phase_only:
                # Keep the relative recipe exactly the same. Changing only
                # the oscillator reference now changes the played Hamiltonian.
                timeline = replace(
                    timeline,
                    tracks=tuple(
                        replace(line, phase_reference_ns=Fraction(-int(shift)))
                        for line in timeline.tracks
                    ),
                )
            result = routing.evolve(
                engine, src, (timeline,), families=families, budget=0.02
            )
            assert not result.paths.guard_failed_by_family
            played = result.paths.segments_by_kernel
            if families is not None:
                assert played == {"shaped_sambe": len(initial)}
            elif baseline_route is None:
                baseline_route = played
            else:
                assert played == baseline_route
            outputs.append(result.densities)
    return outputs


def _origin_deltas(
    reference: NDArray[np.complex128],
    translated: NDArray[np.complex128],
) -> tuple[float, float]:
    def choi(outputs: NDArray[np.complex128]) -> NDArray[np.complex128]:
        # The computational subspace is the whole qubit. Recover the image of
        # |0><1| from the X+ and Y+ probes to build the normalized Choi matrix.
        zero, one, plus, plus_i = outputs
        mixed = (zero + one) / 2
        coherence = (plus - mixed) + 1j * (plus_i - mixed)
        return (
            np.block([[zero, coherence], [coherence.conj().T, one]]).astype(
                np.complex128
            )
            / 2
        )

    before, after = choi(reference), choi(translated)
    # No bath: compare the two unitary channels by normalized Choi overlap.
    infidelity = 1 - np.vdot(before, after).real / (
        np.linalg.norm(before) * np.linalg.norm(after)
    )
    delta = reference - translated
    population = np.max(np.abs(delta.diagonal(axis1=1, axis2=2)))
    y_plus = np.max(np.abs(delta[:, 0, 1].imag))
    return float(infidelity), float(max(population, y_plus))


@pytest.mark.parametrize(
    "families", [None, ("t4", "shaped_sambe")], ids=["default", "sambe"]
)
def test_folded_shaped_channel_is_invariant_to_time_origin(
    families: tuple[str, ...] | None,
):
    baseline, fractional_cycles, integer_cycles = _origin_outputs(families)
    for translated in (fractional_cycles, integer_cycles):
        infidelity, probability = _origin_deltas(baseline, translated)
        assert infidelity <= 1e-8
        assert probability <= 1e-6


def test_folded_shaped_channel_changes_when_only_phase_changes():
    baseline, phase_shifted = _origin_outputs(("t4", "shaped_sambe"), phase_only=True)
    infidelity, probability = _origin_deltas(baseline, phase_shifted)
    assert infidelity > 1e-8 or probability > 1e-6


def _sambe_carrier_case() -> tuple[SecularModel, TimelineBatch]:
    coupling = np.array([[0, 0.02], [0.02, 0]], dtype=complex)
    model = SecularModel(
        (0,),
        "folded-sambe-carrier-scan",
        np.array([0.0, 1.125]),
        np.eye(2, dtype=complex),
        tuple(
            SecularDrive(port, coupling, np.zeros_like(coupling)) for port in ("a", "b")
        ),
        np.zeros((2, 2)),
        np.zeros((2, 2)),
    )
    states = np.array([[1, 0], [0, 1], [1, 1], [1, 1j]], dtype=complex)
    states[2:] /= np.sqrt(2)
    initial = states[:, :, None] * states[:, None, :].conj()
    frequency = np.repeat(np.linspace(1.10, 1.16, 12), len(initial))
    duration = 400.0
    size = len(frequency)
    envelope = EnvelopeSpec("sampled", np.array([0.2, 1.0]), np.array([0.0, duration]))
    first = replace(
        track(size, envelope, start=160.0, duration=duration),
        port="a",
        frequency_ghz=frequency,
        phase_rad=np.full(size, 0.05),
    )
    second = replace(first, port="b", phase_rad=np.full(size, 0.05 + 5e-8))
    return model, replace(
        batch(size),
        tracks=(first, second),
        start_ns=first.start_ns,
        end_ns=first.start_ns + duration,
        initial_densities=np.tile(initial, (12, 1, 1)),
    )


@pytest.mark.parametrize(
    "families", [None, ("shaped_sambe",)], ids=["default", "fixed"]
)
@pytest.mark.parametrize("shift", [137, 144])
def test_folded_sambe_carrier_scan_preserves_interpolation_at_translated_origin(
    families: tuple[str, ...] | None, shift: int, monkeypatch, record_property
):
    model, timeline = _sambe_carrier_case()
    # With t=0 values, the 144 ns translation straddles a binary64 ULP step
    # across this carrier band. Translate the clock, not either phase value.
    moved = replace(
        timeline,
        start_ns=timeline.tracks[0].start_ns - shift,
        end_ns=timeline.end_ns - shift,
        tracks=tuple(
            replace(
                line,
                start_ns=line.start_ns - shift,
                phase_reference_ns=Fraction(-shift),
            )
            for line in timeline.tracks
        ),
    )
    hits = 0
    evaluate = CarrierWorkspace.evaluate

    def observe(workspace, identity, frequency, build, *, group):
        nonlocal hits
        exact_values = []

        def observe_build(at):
            value = build(at)
            if at == frequency:
                exact_values.append(value)
            return value

        value = evaluate(workspace, identity, frequency, observe_build, group=group)
        hits += not any(value is exact for exact in exact_values)
        return value

    # Routing telemetry does not expose applied carrier polynomial hits.
    monkeypatch.setattr(CarrierWorkspace, "evaluate", observe)
    outputs, references, carrier_hits = [], [], []
    initial = timeline.initial_densities
    assert initial is not None
    with (
        closing(ModelSource(initial[0], lambda _: model)) as src,
        closing(Engine(1, backend="cpu")) as engine,
    ):
        for case in (timeline, moved):
            count = len(case.points)
            exact = routing.evolve(
                engine, src, (case,), families=("dop853",), budget=1e-8
            )
            assert exact.paths.segments_by_kernel == {"dop853": count}
            references.append(exact.densities)
            hits = 0
            result = routing.evolve(
                engine, src, (case,), families=families, budget=1e-2
            )
            assert result.paths.segments_by_kernel == {"shaped_sambe": count}
            assert not result.paths.guard_failed_by_family
            outputs.append(result.densities)
            carrier_hits.append(hits)
    delta_f, delta_p = _projected_channel_deltas(*outputs)
    direct_delta = float(np.max(np.abs(references[0] - references[1])))
    record_property("projected_deltas", (delta_f, delta_p))
    record_property("carrier_hits", carrier_hits)
    record_property("direct_max_delta", direct_delta)
    assert direct_delta <= 1e-8
    assert min(carrier_hits) > 0
    assert delta_f <= 1e-8
    assert delta_p <= 1e-6


@pytest.mark.parametrize(
    "shift_events", [True, False], ids=["both", "remote-reference"]
)
def test_folded_sambe_preserves_damped_signed_drive_with_distinct_references(
    shift_events: bool,
    record_property,
):
    coupling = np.array([[0, 0.020, 0], [0.020, 0, 0.016], [0, 0.016, 0]], complex)
    rates = np.zeros((3, 3))
    rates[0, 1] = 1 / 30000
    rates[1, 2] = 1 / 15000
    model = SecularModel(
        (0,),
        "folded-sambe-qutrit",
        np.array([0.0, 1.125, 2.30]),
        np.eye(3, dtype=complex),
        tuple(
            SecularDrive(port, coupling, np.zeros_like(coupling)) for port in ("a", "b")
        ),
        rates,
        np.zeros((3, 3)),
    )
    states = np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0], [1, 1j, 0]], dtype=complex)
    states[2:] /= np.sqrt(2)
    initial = states[:, :, None] * states[:, None, :].conj()
    count = len(initial)
    frequency, duration = -1.125, 64.0
    phases = (np.pi - 0.15, -np.pi + 0.29)
    envelope = EnvelopeSpec("sampled", np.array([0.2, 1.0]), np.array([0.0, duration]))
    seed = replace(
        track(count, envelope, start=160.0, duration=duration),
        port="a",
        frequency_ghz=np.full(count, frequency),
    )
    # Build the unfurled reference phasor from the two signed-carrier lines.
    combined = np.exp(1j * phases[0]) + np.exp(
        1j * (phases[1] - 2 * np.pi * frequency / 8)
    )
    equivalent = replace(
        batch(count),
        tracks=(
            replace(
                seed,
                amplitude=np.full(count, abs(combined)),
                phase_rad=np.full(count, np.angle(combined)),
            ),
        ),
        start_ns=seed.start_ns,
        end_ns=seed.start_ns + duration,
        initial_densities=initial,
    )
    outputs = []
    with (
        closing(ModelSource(initial[0], lambda _: model)) as src,
        closing(Engine(1, backend="cpu")) as engine,
    ):
        direct = routing.evolve(
            engine, src, (equivalent,), families=("dop853",), budget=1e-8
        )
        for clock in (0, 2**53):
            # Moving only the second reference by this many integral carrier
            # cycles is also equivalent, and must preserve its fractional cycle.
            event_shift = clock if shift_events else 0
            first = replace(
                seed,
                start_ns=seed.start_ns + event_shift,
                phase_rad=np.full(count, phases[0]),
                phase_reference_ns=Fraction(event_shift),
            )
            second = replace(
                first,
                port="b",
                phase_rad=np.full(count, phases[1]),
                phase_reference_ns=Fraction(clock) + Fraction(1, 8),
            )
            timeline = replace(
                equivalent,
                tracks=(first, second),
                start_ns=first.start_ns,
                end_ns=first.start_ns + duration,
            )
            if not clock:
                folded_direct = routing.evolve(
                    engine, src, (timeline,), families=("dop853",), budget=1e-8
                )
                direct_delta = np.max(
                    np.abs(folded_direct.densities - direct.densities)
                )
                record_property("direct_max_delta", float(direct_delta))
                assert direct_delta <= 1e-8
            result = routing.evolve(
                engine, src, (timeline,), families=("shaped_sambe",), budget=1e-2
            )
            assert result.paths.segments_by_kernel == {"shaped_sambe": count}
            assert not result.paths.guard_failed_by_family
            outputs.append(result.densities)
    delta_f, delta_p = _projected_channel_deltas(*outputs)
    record_property("projected_deltas", (delta_f, delta_p))
    assert delta_f <= 1e-8
    assert delta_p <= 1e-6


def test_folded_gate_with_bath_transfer_is_invariant_to_time_origin():
    def port(name: str, edges: tuple[tuple[int, int, float], ...]) -> SecularDrive:
        positive = np.zeros((5, 5), dtype=np.complex128)
        for lower, upper, coupling in edges:
            positive[lower, upper] = coupling
        return SecularDrive(name, positive + positive.T, 1j * (positive - positive.T))

    rate = 0.002
    rates = np.zeros((5, 5))
    rates[1, 0] = rates[4, 3] = rate
    jump = complex(np.sqrt(rate))
    # The driven ladder gives the coupled coherences different dressed charges,
    # so a split estimate in the lab basis can depend on the carrier phase.
    model = SecularModel(
        (0,),
        "folded-transfer-gate",
        np.array([0.0, 0.03, 0.33, 0.6, 0.63]),
        np.eye(5, dtype=np.complex128),
        (
            port("a", ((0, 3, 0.04), (1, 2, 0.03), (2, 4, 0.03))),
            port("b", ((0, 3, 0.024), (1, 2, 0.024))),
        ),
        rates,
        np.zeros_like(rates),
        coherence_groups=(((1, 0, jump), (4, 3, jump)),),
    )
    states = np.array([[1, 1, 0, 0, 0], [0, 0, 0, 1, 1j]], dtype=np.complex128)
    initial = (states[:, :, None] * states[:, None, :].conj()) / 2
    frequency, duration = 0.6, 10.0
    envelope = EnvelopeSpec(
        "sampled", np.array([1.0, 0.98, 0.96]), np.array([0.0, 5.0, 10.0])
    )
    outputs = []
    with (
        closing(ModelSource(initial[0], lambda _: model)) as src,
        closing(Engine(1, backend="cpu")) as engine,
    ):
        for shift in (0.0, 1.1):
            first = replace(
                track(2, envelope, start=5.0 - shift, duration=duration),
                port="a",
                frequency_ghz=np.full(2, frequency),
                phase_rad=np.full(2, 0.4 + 2 * np.pi * frequency * shift),
            )
            other = replace(
                first,
                port="b",
                phase_rad=first.phase_rad - 1.3,
                amplitude=np.full(2, 0.7),
            )
            timeline = replace(
                batch(2),
                tracks=(first, other),
                start_ns=first.start_ns,
                end_ns=first.start_ns + duration,
                initial_densities=initial,
            )
            result = routing.evolve(
                engine,
                src,
                (timeline,),
                budget=1e-3,
                families=("t4", "single_tone_gate"),
            )
            assert result.paths.segments_by_kernel == {"single_tone_gate": 2}
            assert not result.paths.guard_failed_by_family
            outputs.append(result.densities)
    np.testing.assert_allclose(outputs[0], outputs[1], rtol=0, atol=1e-6)


def _projected_channel_deltas(
    baseline: NDArray[np.complex128], shifted: NDArray[np.complex128]
) -> tuple[float, float]:
    # Project onto the computational subspace without renormalizing leakage.
    delta = (shifted - baseline).reshape(-1, 4, *baseline.shape[-2:])[..., :2, :2]
    zero, one, plus, plus_i = np.moveaxis(delta, 1, 0)
    mixed = (zero + one) / 2
    coherence = (plus - mixed) + 1j * (plus_i - mixed)
    survival = np.trace(zero + one, axis1=-2, axis2=-1).real
    process_overlap = (
        zero[:, 0, 0].real + one[:, 1, 1].real + 2 * coherence[:, 0, 1].real
    )
    fidelity = np.max(np.abs(survival + process_overlap)) / 6
    witness = np.array([1, 1j]) / np.sqrt(2)
    witness_delta = witness.conj() @ delta @ witness
    population = np.max(np.abs(delta.diagonal(axis1=-2, axis2=-1)))
    return float(fidelity), float(max(population, np.max(np.abs(witness_delta))))


@pytest.mark.parametrize("case", ["isolated", "weak_relaxation", "multilevel_default"])
def test_folded_period_table_is_invariant_to_time_origin(case: str, record_property):
    multilevel = case == "multilevel_default"
    energies = [0.0, 1.125, 2.05, 2.75, 3.6] if multilevel else [0.0, 3.0]
    levels = len(energies)
    coupling = 0.02 if multilevel else 0.25
    side = np.sqrt(np.arange(1, levels))
    drive = (coupling * (np.diag(side, 1) + np.diag(side, -1))).astype(complex)
    rates = (
        np.diag(1e-4 * side**2, -1)
        if case != "isolated"
        else np.zeros((levels, levels))
    )
    model = SecularModel(
        (0,),
        "folded-period-origin",
        np.array(energies),
        np.eye(levels, dtype=complex),
        tuple(SecularDrive(port, drive, np.zeros_like(drive)) for port in ("a", "b")),
        rates,
        np.zeros_like(rates),
    )
    states = np.zeros((4, levels), dtype=complex)
    states[:, :2] = [[1, 0], [0, 1], [1, 1], [1, 1j]]
    states[2:] /= np.sqrt(2)
    initial = states[:, :, None] * states[:, None, :].conj()
    if multilevel:
        duration, shift = 400.0, 137.0
        frequency = np.repeat(np.linspace(1.10, 1.16, 12), 4)
        samples = [0.2, 1.0]
        initial = np.tile(initial, (12, 1, 1))
    else:
        duration, shift = 64.0, 0.25
        frequency = np.full(4, 1.125)
        samples = [0.97, 1.0]
    envelope = EnvelopeSpec("sampled", np.array(samples), np.array([0.0, duration]))
    count = len(initial)
    first = replace(
        track(count, envelope, start=160.0, duration=duration),
        port="a",
        frequency_ghz=frequency,
        phase_rad=np.full(count, 0.05),
    )

    def timeline(start: float, phase_shift: float):
        pulse = replace(
            first,
            start_ns=first.start_ns + start,
            phase_rad=first.phase_rad + 2 * np.pi * frequency * phase_shift,
        )
        return replace(
            batch(count),
            tracks=(pulse, replace(pulse, port="b")),
            start_ns=pulse.start_ns,
            end_ns=pulse.start_ns + duration,
            initial_densities=initial,
        )

    baseline, translated = timeline(0.0, 0.0), timeline(-shift, shift)
    with (
        closing(ModelSource(initial[0], lambda _: model)) as src,
        closing(Engine(1, backend="cpu")) as engine,
    ):

        def evolve(inputs, families, family, budget):
            result = routing.evolve(
                engine, src, (inputs,), families=families, budget=budget
            )
            assert result.paths.segments_by_kernel == {family: count}
            assert not result.paths.guard_failed_by_family
            return result.densities

        direct = ("t4", "dop853")
        direct_baseline = evolve(baseline, direct, "dop853", 1e-9)
        direct_shifted = evolve(translated, direct, "dop853", 1e-9)
        np.testing.assert_allclose(direct_baseline, direct_shifted, rtol=0, atol=1e-9)

        families = None if multilevel else ("t4", "period_table")
        before = evolve(baseline, families, "period_table", 1e-2)
        after = evolve(translated, families, "period_table", 1e-2)
        fidelity, probability = _projected_channel_deltas(before, after)
        record_property("projected_deltas", (fidelity, probability))
        record_property("period_segments_per_origin", count)
        assert fidelity <= 1e-8 and probability <= 1e-6, (fidelity, probability)

        if case == "isolated":
            rotated = evolve(timeline(0.0, shift), families, "period_table", 1e-2)
            fidelity, probability = _projected_channel_deltas(before, rotated)
            assert fidelity > 1e-8 or probability > 1e-6, (fidelity, probability)


def test_complex_scaled_samples_on_the_same_clock_admit_a_shaped_family():
    timeline = replace(batch(1), tracks=_sampled_pair())

    # Test the route without requiring this arbitrary model to pass a numerical guard.
    result = run(
        Engine(1, kernels=(RecordingKernel("shaped_sambe"),)),
        _source(*_drives()),
        (timeline,),
        families=("shaped_sambe",),
    )

    assert result.paths.segments_by_kernel == {"shaped_sambe": 1}


@pytest.mark.parametrize("level", [0, 2])
def test_fold_matches_unfolded_dop853_with_signed_gain_and_phase(level: int):
    pulse, other = _sampled_pair()
    pulse = replace(
        pulse,
        start_ns=np.array([1.125]),
        frequency_ghz=np.array([-0.12]),
        amplitude=np.array([-0.31]),
        phase_rad=np.array([0.4]),
    )
    other = replace(
        other,
        start_ns=pulse.start_ns,
        frequency_ghz=pulse.frequency_ghz,
        amplitude=np.array([0.2]),
        phase_rad=np.array([-0.9]),
    )
    timeline = batch(1, duration=4.125)
    folded = replace(
        timeline,
        tracks=(pulse, other),
        flux=replace(timeline.flux, level=np.array([[level]])),
        segment_boundaries=((2.5,),),
    )
    # A redundant knot leaves the physical interpolation identical, but gives
    # the two channels different native sample clocks so they cannot fold.
    envelope = other.envelopes[0]
    times = np.array([0.0, 0.5, 1.0, 2.0, 3.0])
    resampled = EnvelopeSpec("sampled", envelope.values(times), times)
    unfurled = replace(folded, tracks=(pulse, replace(other, envelopes=(resampled,))))

    with (
        closing(_source(*_drives())) as src,
        closing(Engine(1, backend="cpu")) as engine,
    ):
        actual = routing.evolve(
            engine, src, (folded,), budget=1e-10, families=("t4", "dop853")
        )
        expected = routing.evolve(
            engine, src, (unfurled,), budget=1e-10, families=("t4", "dop853")
        )

    np.testing.assert_allclose(actual.densities, expected.densities, rtol=0, atol=5e-10)


@pytest.mark.parametrize("mismatch", ["shape", "support", "signed_carrier"])
def test_incompatible_lines_stay_in_the_existing_multitone_route(mismatch: str):
    pulse, other = _sampled_pair()
    if mismatch == "shape":
        # One pair of a three-line group is proportional. Keep the entire group
        # multitone rather than merging only the matching pair.
        other = replace(other, envelopes=(pulse.envelopes[0],))
        third = replace(pulse, envelopes=(EnvelopeSpec("constant"),))
        tracks = (pulse, other, third)
    elif mismatch == "support":
        tracks = (pulse, replace(other, duration_ns=np.array([4.0])))
    else:
        tracks = (pulse, replace(other, frequency_ghz=-pulse.frequency_ghz))
    timeline = replace(batch(1), tracks=tracks)
    kernels = (RecordingKernel("shaped_sambe"), RecordingKernel("dop853"))
    # The multitone row must skip the single-tone offer and still accept direct.
    with (
        closing(Engine(1, kernels=kernels)) as engine,
        pytest.raises(NoValidKernel, match="domain multiple"),
    ):
        routing.evolve(
            engine, _source(*_drives()), (timeline,), families=("shaped_sambe",)
        )
    result = run(Engine(1, kernels=kernels), _source(*_drives()), (timeline,))
    assert result.paths.segments_by_kernel == {"dop853": 1}


def test_unrelated_fold_does_not_change_two_tone_floquet_frame():
    class FrameSizes(FloquetKernel):
        def __init__(self) -> None:
            self.sizes: list[int] = []

        def guard_prepared(
            self, table: SegmentTable, rows: NDArray[np.int64], context: KernelContext
        ) -> GuardResult:
            result = super().guard_prepared(table, rows, context)
            self.sizes.extend(item.prepared.nbytes for item in result.preparations)
            return result

    case = floquet_case("sideband")
    floquet = FrameSizes()
    # This separate DC pair exercises the virtual bank, not Floquet playback.
    dc = replace(
        case.batch.tracks[0], frequency_ghz=np.zeros(1), amplitude=np.full(1, 1e18)
    )
    other = replace(dc, port=case.batch.tracks[1].port)
    folded = replace(case.batch, points=np.array([1]), tracks=(dc, other))
    # Observe routing of the real Floquet row without evolving the strong DC pair.
    with (
        closing(case.source),
        closing(
            Engine(
                1,
                backend="cpu",
                kernels=(floquet, RecordingKernel("slow_envelope")),
            )
        ) as engine,
    ):
        standalone = routing.evolve(engine, case.source, (case.batch,))
        standalone_sizes = tuple(floquet.sizes)
        floquet.sizes.clear()
        combined = routing.evolve(engine, case.source, (case.batch, folded))
    assert standalone.paths.segments_by_kernel == {"floquet": 1}
    assert combined.paths.segments_by_kernel == {"floquet": 1, "slow_envelope": 1}
    np.testing.assert_array_equal(combined.densities[0], standalone.densities[0])
    assert standalone_sizes and tuple(floquet.sizes) == standalone_sizes


@pytest.mark.parametrize("folded_slot", ["stark", "probe"])
def test_floquet_uses_its_folded_port_after_an_unrelated_virtual_port(
    folded_slot: str,
) -> None:
    case = floquet_case("sideband")
    stark, probe = case.batch.tracks
    # Floquet picks its Stark tone by gain, and a folded slot always has gain 1.
    # Rescale the physical operator and gain inversely to retain the same pump.
    with closing(case.source):
        native = case.source.model((0,))
        pump, read = native.drives
        model = replace(
            native, drives=(replace(pump, in_phase_ghz=pump.in_phase_ghz / 10), read)
        )
        initial = case.source.initial_density
    stark = replace(stark, amplitude=10 * stark.amplitude, phase_rad=np.zeros(1))
    probe = replace(probe, phase_rad=np.zeros(1))
    standalone = replace(case.batch, tracks=(stark, probe))
    pulse = stark if folded_slot == "stark" else probe
    half = replace(pulse, amplitude=pulse.amplitude / 2)
    tracks = (half, half, probe) if folded_slot == "stark" else (stark, half, half)
    folded = replace(standalone, tracks=tracks)
    dc = replace(stark, frequency_ghz=np.zeros(1))
    unrelated = replace(
        standalone, points=np.array([1]), tracks=(dc, replace(dc, port=probe.port))
    )
    with (
        closing(ModelSource(initial, lambda level: model)) as src,
        closing(
            Engine(
                1,
                backend="cpu",
                kernels=(FloquetKernel(), RecordingKernel("slow_envelope")),
            )
        ) as engine,
    ):
        expected = routing.evolve(engine, src, (standalone,))
        actual = routing.evolve(engine, src, (unrelated, folded))
    assert expected.paths.segments_by_kernel == {"floquet": 1}
    assert actual.paths.segments_by_kernel == {"floquet": 1, "slow_envelope": 1}
    np.testing.assert_allclose(
        actual.densities[1], expected.densities[0], rtol=0, atol=1e-10
    )


def test_expanded_pair_history_follows_fold_recipe_not_encounter_order() -> None:
    class UsageHistory(RoutingHistory):
        def __init__(self) -> None:
            super().__init__()
            self.usage: dict[bytes, int] = {}

        def record_gate_usage(
            self, inventory: Mapping[bytes, int], *, content: bytes
        ) -> dict[bytes, int]:
            self.usage = super().record_gate_usage(inventory, content=content)
            return self.usage

    # The 60 MHz detuning is outside the initial 50 MHz window. The 4 MHz
    # circular component exceeds the omission-transfer limit. At 75 ns the
    # restored RWA product wins the price comparison at two uses, not one.
    positive = np.array([[0, 0.004], [0, 0]], dtype=complex)
    zero = np.zeros_like(positive)
    model = SecularModel(
        (0,),
        "folded-expanded-pair",
        np.array([0.0, 0.36]),
        np.eye(2, dtype=complex),
        (
            SecularDrive("a", positive + positive.T, 1j * (positive - positive.T)),
            *(SecularDrive(name, zero, zero) for name in ("b", "c", "probe")),
        ),
        np.zeros((2, 2)),
        np.zeros((2, 2)),
    )
    pulse = replace(
        track(1, EnvelopeSpec("constant"), duration=75.0),
        port="a",
        frequency_ghz=np.array([0.3]),
    )
    probe = replace(pulse, port="probe", frequency_ghz=np.array([0.9]))
    template = batch(1, duration=75.0)
    first, other = (
        replace(
            template,
            points=np.array([point]),
            tracks=(pulse, replace(pulse, port=channel), probe),
        )
        for point, channel in enumerate(("b", "c"))
    )
    # Both folds produce identical quadratures but use different physical lines.
    history = UsageHistory()
    initial = np.diag(np.full(2, 0.5, dtype=np.complex128))
    with (
        closing(ModelSource(initial, lambda level: model, history=history)) as src,
        closing(
            Engine(
                1,
                kernels=(MultitoneRWAKernel(), RecordingKernel("dop853")),
                backend="cpu",
            )
        ) as engine,
    ):
        cold = routing.evolve(engine, src, (first,))
        assert cold.paths.segments_by_kernel == {"dop853": 1}
        assert routing.reuse(src, cold.routing_facts)
        assert list(history.usage.values()) == [1]
        (first_key,) = history.usage

        warming = routing.evolve(engine, src, (other, first))
        assert first_key in history.usage, "the warm recipe lost its history key"
        (other_key,) = history.usage.keys() - {first_key}
        assert history.usage == {first_key: 2, other_key: 1}
        assert warming.paths.segments_by_kernel == {"dop853": 1, "multitone_rwa": 1}
        assert not routing.reuse(src, cold.routing_facts)

        warm = routing.evolve(engine, src, (first, other))
        assert history.usage == {first_key: 3, other_key: 2}
        assert warm.paths.segments_by_kernel == {"multitone_rwa": 2}
        repeated = routing.evolve(engine, src, (first, other))
        assert history.usage == {first_key: 3, other_key: 2}
        assert repeated.paths.segments_by_kernel == warm.paths.segments_by_kernel


@pytest.fixture
def channel_sets():
    a, b = _drives()
    c = replace(b, name="c", in_phase_ghz=-b.in_phase_ghz)
    pulse = replace(
        track(1, EnvelopeSpec("constant")),
        port="a",
        frequency_ghz=np.zeros(1),
        amplitude=np.array([0.2]),
    )
    batches = tuple(
        replace(
            batch(1),
            points=np.array([point]),
            tracks=(pulse, replace(pulse, port=channel)),
        )
        for point, channel in enumerate(("b", "c", "b", "c"))
    )
    return (a, b, c), batches


def test_channel_sets_keep_distinct_preparations_across_batches(channel_sets):
    drives, batches = channel_sets
    with (
        closing(_source(*drives)) as src,
        closing(Engine(1, backend="cpu")) as engine,
    ):
        result = routing.evolve(
            engine,
            src,
            batches,
            telemetry=True,
            families=("slow_envelope",),
        )
        assert routing.reuse(src, result.routing_facts, families=("slow_envelope",))

    assert result.paths.routing["slow_envelope"].prepare_key_builds == 2
    np.testing.assert_array_equal(result.densities[:2], result.densities[2:])
    assert np.max(np.abs(result.densities[0] - result.densities[1])) > 1e-3


def test_model_only_prepare_shares_dop853_without_aliasing_fold_recipes(channel_sets):
    drives, batches = channel_sets
    folded = batches[:2]
    # Identical interpolation does not imply an identical sample clock.
    times = np.array([0.0, 1.5, 3.0])
    redundant_clock = np.array([0.0, 0.75, 1.5, 3.0])
    envelope = EnvelopeSpec("sampled", np.ones(len(times), dtype=complex), times)
    resampled = EnvelopeSpec(
        "sampled", np.ones(len(redundant_clock), dtype=complex), redundant_clock
    )
    folded = tuple(
        replace(
            item, tracks=tuple(replace(t, envelopes=(envelope,)) for t in item.tracks)
        )
        for item in folded
    )
    unfurled = tuple(
        replace(
            item,
            tracks=(item.tracks[0], replace(item.tracks[1], envelopes=(resampled,))),
        )
        for item in folded
    )
    with (
        closing(_source(*drives)) as src,
        closing(Engine(1, backend="cpu")) as engine,
    ):
        actual = routing.evolve(
            engine, src, folded, budget=1e-10, telemetry=True, families=("dop853",)
        )
        expected = routing.evolve(
            engine, src, unfurled, budget=1e-10, families=("dop853",)
        )

    assert actual.paths.routing["dop853"].prepare_key_builds == 1
    np.testing.assert_allclose(actual.densities, expected.densities, rtol=0, atol=5e-10)
    assert np.max(np.abs(actual.densities[0] - actual.densities[1])) > 1e-3


def test_prefix_reuses_only_the_same_channels_and_capture_keeps_physics(channel_sets):
    drives, batches = channel_sets
    suffix = replace(batches[0].tracks[0], start_ns=np.array([3.0]))
    timelines = tuple(
        replace(item, tracks=(*item.tracks, suffix), end_ns=np.array([6.0]))
        for item in batches
    )
    capture = CaptureBuffer()
    with (
        closing(_source(*drives)) as src,
        closing(Engine(1, backend="cpu")) as engine,
    ):
        result = routing.evolve(
            engine, src, timelines, capture=capture, families=("slow_envelope",)
        )
        physical = tuple(
            canonical_json(physical_input(src, item)) for item in timelines
        )

    assert (
        tuple(canonical_json(record.physical) for record in capture.records) == physical
    )
    adopted = [
        {adopter["batch"] for adopter in prefix["adopters"]}
        for record in capture.records
        for prefix in read_capture_metadata(record)["prefix_runs"]
    ]
    assert adopted == [{0, 2}, {1, 3}]
    np.testing.assert_array_equal(result.densities[:2], result.densities[2:])
    assert np.max(np.abs(result.densities[0] - result.densities[1])) > 1e-3
