"""Independent cavity histories through the public source and program seams.

Evolution is replaced by prescribed unchanged densities; ADC sampling remains real.
"""

from collections.abc import Generator
from dataclasses import replace
from threading import Event

import numpy as np
import pytest
from zcu_tools.cfg_model import MuxReadoutTone
from zcu_tools.program.v2 import TimelineBuilder
from zcu_tools.program.v2.modules.readout import MuxReadoutCfg
from zcu_tools.program.v2.simulation import IntegratedRound
from zcu_tools.simulate import adc
from zcu_tools.simulate.adc import ReadoutPulse
from zcu_tools.simulate.boundary import (
    AcquireRequest,
    PointTimeline,
    PulseEvent,
    ReadoutWindow,
    RoundRequest,
    RoundSignals,
)
from zcu_tools.simulators.environment import SimulationEnvironment
from zcu_tools.simulators.six_fluxonium.config import parse_six_fluxonium
from zcu_tools.simulators.six_fluxonium.environment import six_fluxonium
from zcu_tools.simulators.six_fluxonium.environment.routing import route_request
from zcu_tools.simulators.six_fluxonium.environment.runtime import SixFluxoniumSource

from tests.core._simulation import TIME_BASE, single_point_template, tick_tuple, ticks
from tests.program._profiles import profile_soccfg
from tests.simulators._controls import interval_drive
from tests.simulators._sources import six_engines as six_engines
from tests.simulators.six_fluxonium.config._data import six_document

pytestmark = [pytest.mark.sim, pytest.mark.usefixtures("six_engines")]


def test_pulse_routing_uses_q1_receiver_delay_even_for_q2_tones() -> None:
    document = six_document()
    document["qubits"]["Q1"]["readout"]["adc"]["time_of_flight_ns"] = 5.0
    settings = parse_six_fluxonium(document)
    gen, channel = settings.pulse_gen_ch, settings.pulse_ro_ch
    window = ReadoutWindow(
        channel,
        gen,
        4,
        TIME_BASE.period_ticks(1000),
        tick_tuple((0.025, 0.031)),
        frequency_mhz=(6925.0, 6925.0),
        phase_deg=(0, 0),
        generator_channels=(gen, gen),
    )
    timeline = PointTimeline(
        (),
        tuple(
            PulseEvent(gen, ticks(start), ticks(0.004), 6925, 0, 0.1)
            for start in (0.016, 0.024)
        ),
        (window,),
        ticks(0.040),
        time_base=TIME_BASE,
    )
    request = AcquireRequest(
        "integrated",
        (1,),
        0,
        (window,),
        123,
        0,
        "test",
        templates=(single_point_template(timeline),),
        time_base=TIME_BASE,
    )
    # The first grid ends at 23 ns on the device. With zero delay neither
    # trigger owns the first pulse, so routing rejects it as a cavity drive.
    (group,) = route_request(settings, request)
    assert (group.cavity, group.channels, group.gen_ch) == (1, (channel,), gen)
    (routed,) = group.templates
    assert [TIME_BASE.ns(event.start_ticks[0]) for event in routed.events] == [16, 24]
    np.testing.assert_array_equal(
        routed.readouts[0].trigger_ticks, [[ticks(0.025), ticks(0.031)]]
    )


@pytest.fixture
def projection_environment() -> Generator[
    tuple[SimulationEnvironment, SixFluxoniumSource]
]:
    document = six_document()
    for qubit in document["qubits"].values():
        qubit["dc_bias"]["offset"] = -0.5 * qubit["dc_bias"]["period"]
        qubit["dc_bias"]["coil_offset"] = 0
        qubit["chip"]["temperature_k"] = 0.05
        qubit["chip"]["qubit"]["q_cap"] = 30000
        qubit["numerics"]["truncation"] = {"native_cutoff": 12, "levels": 2}
        qubit["numerics"]["projection_prune_floor"] = 0
        qubit["readout"]["adc"]["gain"] = 1e6
        qubit["readout"]["resonator"]["charge_coefficient_ghz"] = 0.03
    settings = parse_six_fluxonium(document)
    env = six_fluxonium(settings, soccfg=profile_soccfg("six_fluxonium"))
    source = SixFluxoniumSource(settings, env.devices)
    try:
        yield env, source
    finally:
        source.close()
        env.close()


def repeated_mux_program(
    env: SimulationEnvironment, *, reads=2, reps=4096, controlled=False, gain=0.1
):
    readout = MuxReadoutCfg(
        gen_ch=0,
        nqz=1,
        mixer_freq=6900,
        length=0.064,
        ro_length=0.026,
        trig_offset=0.008,
        tones=[
            MuxReadoutTone(ro_ch=ch, freq=6800 + 125 * ch, gain=gain) for ch in (0, 1)
        ],
    )
    module = readout.build("readout")
    builder = TimelineBuilder(env.soccfg, reps=reps, initial_delay=0, relax_delay=0)
    with builder.repeat("reads", reads):
        builder.emit(module)
        if controlled:
            for channel in (1, 2):
                builder.emit(interval_drive(channel))
        builder.timeline_inc(0.096)
    builder.delay_by_timeline()
    return builder.build()


def test_two_cavity_heralds_keep_conditional_and_independent_shot_histories(
    projection_environment,
):
    env, source = projection_environment
    program = repeated_mux_program(env, controlled=True)
    program.acquire(env.soc, progress=False)
    request = env.soc.binding.rounds[0].acquire
    result = source.execute(RoundRequest(request, source.snapshot(), 0))
    if not isinstance(result, IntegratedRound):
        raise AssertionError("integrated source must deliver retained raw shots")
    raw = program.get_raw()
    if raw is None:
        raise AssertionError("program must retain both cavity shot streams")
    selected_ground = []
    for group in route_request(source.settings, request):
        single = source.sources[group.cavity]
        subrequest = replace(
            request,
            templates=group.templates,
            readouts=tuple(w for w in request.readouts if w.channel in group.channels),
        )
        prepared = single.prepare(subrequest, single.snapshot())
        facts = single.model_facts(single.snapshot())
        transition = np.eye(2)
        expected = np.real(np.diag(facts.source.initial_density))[:, None] * transition
        readout = prepared.raw.readout
        if not isinstance(readout, adc.ProjectionChain):
            raise AssertionError("projective preparation must return a chain")
        np.testing.assert_allclose(
            readout.initial,
            expected.sum(axis=1),
            atol=1e-8,
        )
        centers = prepared.channel.conditional.sums[0]
        shots = np.asarray(raw[group.cavity]).reshape(-1, 2, 2)
        states = np.argmin(
            np.linalg.norm(shots[:, :, None, :] - centers[None], axis=-1), axis=-1
        )
        ground = states[:, 0] == 0
        selected_ground.append(ground)
        assert 500 < ground.sum() < request.reps - 500
        assert np.mean(states[ground, 1] == 0) == pytest.approx(
            transition[0, 0], abs=0.035
        )
        assert np.mean(states[~ground, 1] == 1) == pytest.approx(
            transition[1, 1], abs=0.035
        )
        channel = next(
            c for c in result.statistics.channels if c.channel == group.channels[0]
        )
        np.testing.assert_allclose(
            channel.sums / request.reps, shots.mean(axis=0), atol=1000, rtol=0.03
        )
        bins = np.argmin(
            np.linalg.norm(
                channel.conditional_sums[:, :, None, :] - centers[:, None, :, :],
                axis=-1,
            ),
            axis=-1,
        )
        for event, marginal in enumerate((expected.sum(axis=1), expected.sum(axis=0))):
            observed = np.bincount(
                bins[event], weights=result.statistics.state_counts, minlength=2
            )
            np.testing.assert_allclose(observed / request.reps, marginal, atol=0.025)
    first, second = selected_ground
    assert np.mean(first & second) == pytest.approx(
        np.mean(first) * np.mean(second), abs=0.025
    )
    assert np.count_nonzero(first != second) > 500


def shared_cavity_request(env: SimulationEnvironment):
    program = repeated_mux_program(env, reps=256)
    program.acquire(env.soc, progress=False)
    request = env.soc.binding.rounds[0].acquire
    template = request.templates[0]
    first, second = template.readouts
    terminal = replace(
        second,
        trigger_ticks=second.trigger_ticks[:, 1:],
        frequency_mhz=first.frequency_mhz[:, 1:],
        phase_deg=second.phase_deg[:, 1:],
        generator_channels=second.generator_channels[:, 1:],
    )
    events = tuple(
        replace(event, frequency_mhz=np.full_like(event.frequency_mhz, 6800))
        for event in template.events
    )
    return replace(
        request,
        templates=(replace(template, events=events, readouts=(first, terminal)),),
    )


def test_partial_adc_observation_shares_terminal_paths_in_raw_integrated_and_decimated(
    projection_environment,
):
    env, source = projection_environment
    request = shared_cavity_request(env)
    result = source.execute(RoundRequest(request, source.snapshot(), 0))
    if not isinstance(result, IntegratedRound):
        raise AssertionError("integrated source must retain statistics")
    raw = result.raw.materialize(request.reps, 0)
    assert raw[0].shape[-2] == 2
    assert raw[1].shape[-2] == 1
    np.testing.assert_array_equal(raw[0][..., 1, :], raw[1][..., 0, :])
    first, second = result.statistics.channels
    # Integrated draws add independent per-ADC nearest-integer rounding noise.
    np.testing.assert_allclose(
        first.sums[..., 1, :],
        second.sums[..., 0, :],
        atol=6 * np.sqrt(request.reps / 6),
        rtol=0,
    )
    np.testing.assert_array_equal(
        first.conditional_sums[..., 1, :, :], second.conditional_sums[..., 0, :, :]
    )
    traces = source.execute(
        RoundRequest(replace(request, mode="decimated"), source.snapshot(), 0)
    )
    if not isinstance(traces, RoundSignals):
        raise AssertionError("decimated source must return physical traces")
    single = source.sources[0]
    validated = single.preflight(
        request,
        single.snapshot(),
        receivers=tuple(
            single.settings.readout.adc.model_copy(update={"ro_ch": ch})
            for ch in (0, 1)
        ),
    )
    prepared = single.prepare_readouts(validated)
    assert tuple(
        channel.conditional.event_indices for channel in prepared.channels
    ) == ((0, 1), (1,))
    readout = prepared.raw.readout
    if not isinstance(readout, adc.ProjectionChain):
        raise AssertionError("projective preparation must return a chain")
    assert len(readout.transitions) == 1
    a, b = traces.channels
    assert a.iq.shape[-3] == 2 and b.iq.shape[-3] == 1
    np.testing.assert_array_equal(a.iq[..., 1, :, :], b.iq[..., 0, :, :])


@pytest.mark.parametrize("same_cavity", [True, False])
def test_all_sources_preflight_second_adc_template_layout_before_any_evolution(
    projection_environment, same_cavity
):
    env, source = projection_environment
    program = repeated_mux_program(env, reps=1)
    program.acquire(env.soc, progress=False)
    request = env.soc.binding.rounds[0].acquire
    original = request.templates[0]
    if same_cavity:
        original = replace(
            original,
            events=tuple(
                replace(event, frequency_mhz=np.full_like(event.frequency_mhz, 6800))
                for event in original.events
            ),
            readouts=tuple(
                replace(window, frequency_mhz=np.full_like(window.frequency_mhz, 6800))
                for window in original.readouts
            ),
        )
    first, second = original.readouts
    conflict = replace(
        second,
        trigger_ticks=np.column_stack(
            (
                second.trigger_ticks[:, 0],
                second.trigger_ticks[:, 0]
                + 3 * request.time_base.period_ticks(env.soccfg["gens"][0]["f_fabric"]),
            )
        ),
    )
    other = replace(
        original, points=np.array([1], dtype=np.int64), readouts=(first, conflict)
    )
    request = replace(
        request,
        point_dims=(2,),
        point_names=("point",),
        loop_dims=(1, 2),
        templates=(original, other),
    )
    cancelled = Event()
    cancelled.set()
    # Evolution checks this public cancellation query. Layout rejection must win
    # even when a different physical source precedes the conflicting ADC.
    with pytest.raises(ValueError, match=r"ADC 1: template 1.*layout.*template 0"):
        source.execute(RoundRequest(request, source.snapshot(), 0, cancel=cancelled))


def test_observed_cavity_requires_terminal_tone_even_with_a_herald(
    projection_environment,
):
    env, source = projection_environment
    program = repeated_mux_program(env, reps=1)
    program.acquire(env.soc, progress=False)
    request = env.soc.binding.rounds[0].acquire
    original = request.templates[0]
    latest = max(event.start_ticks[0] for event in original.events)
    events = tuple(
        event
        for event in original.events
        if not (event.start_ticks[0] == latest and event.frequency_mhz[0] > 6900)
    )
    request = replace(request, templates=(replace(original, events=events),))
    with pytest.raises(ValueError, match="incident terminal tone"):
        route_request(source.settings, request)


def test_mux_warm_raw_survives_input_change_and_stop_after_publication(
    projection_environment,
):
    env, _ = projection_environment
    program = repeated_mux_program(env, reads=1, reps=3)
    changed = repeated_mux_program(env, reads=1, reps=3, gain=0.2)
    for current in (program, changed):
        current.acquire(env.soc, threshold=0.0, progress=False, remove_offset=False)
    stop = Event()
    published = []

    def observe(_count, *_args):
        data = program.get_raw()
        assert data is not None
        published.append([channel.tobytes() for channel in data])
        stop.set()

    program.acquire(
        env.soc,
        rounds=3,
        threshold=0.0,
        remove_offset=False,
        progress=False,
        round_hook=observe,
        cancel_flag=stop,
    )
    assert len(published) == 1
    later = program.get_raw()
    assert later is not None
    assert [channel.tobytes() for channel in later] == published[0]


def test_identical_mux_acquires_reuse_only_live_raw_tables(
    projection_environment, monkeypatch
):
    env, source = projection_environment
    program = repeated_mux_program(env, reads=1, reps=3)
    program.acquire(env.soc, progress=False)
    request = env.soc.binding.rounds[0].acquire
    calls = 0
    incident = ReadoutPulse.incident

    def observe(pulse, time_ns, reference_frequency_ghz):
        nonlocal calls
        calls += 1
        return incident(pulse, time_ns, reference_frequency_ghz)

    # Equal samples do not tell us whether the cavity tables were rebuilt.
    monkeypatch.setattr(ReadoutPulse, "incident", observe)

    def acquire():
        result = source.execute(RoundRequest(replace(request), source.snapshot(), 0))
        assert isinstance(result, IntegratedRound)
        return result.raw

    first = acquire()
    before = calls
    expected = first.materialize(3, 0)
    assert calls > before
    second = acquire()
    before = calls
    actual = second.materialize(3, 0)
    assert calls == before
    for channel, shots in expected.items():
        np.testing.assert_array_equal(actual[channel], shots)
    first.materialize(3, 0)
    assert calls > before


def test_terminal_only_native_outputs_preserve_same_seed_given_densities(
    projection_environment,
):
    env, source = projection_environment
    program = repeated_mux_program(env, reads=1, reps=3)
    program.acquire(env.soc, progress=False)
    request = env.soc.binding.rounds[0].acquire
    for mode in ("integrated", "decimated"):
        round_request = RoundRequest(replace(request, mode=mode), source.snapshot(), 0)
        first, second = source.execute(round_request), source.execute(round_request)
        if isinstance(first, IntegratedRound) and isinstance(second, IntegratedRound):
            np.testing.assert_array_equal(
                first.statistics.state_counts, second.statistics.state_counts
            )
            for a, b in zip(
                first.statistics.channels, second.statistics.channels, strict=True
            ):
                np.testing.assert_array_equal(a.sums, b.sums)
                np.testing.assert_array_equal(a.conditional_sums, b.conditional_sums)
            for channel, values in first.raw.materialize(3, 0).items():
                np.testing.assert_array_equal(
                    values, second.raw.materialize(3, 0)[channel]
                )
        elif isinstance(first, RoundSignals) and isinstance(second, RoundSignals):
            for a, b in zip(first.channels, second.channels, strict=True):
                np.testing.assert_array_equal(a.iq, b.iq)
        else:
            raise AssertionError("the same mode must produce the same result kind")


@pytest.mark.parametrize("mode", ["integrated", "decimated"])
def test_different_cavity_event_topologies_are_legal(projection_environment, mode):
    env, source = projection_environment
    program = repeated_mux_program(env, reps=16)
    program.acquire(env.soc, progress=False)
    request = env.soc.binding.rounds[0].acquire
    original = request.templates[0]
    first, second = original.readouts
    terminal = replace(
        second,
        trigger_ticks=second.trigger_ticks[:, 1:],
        frequency_mhz=second.frequency_mhz[:, 1:],
        phase_deg=second.phase_deg[:, 1:],
        generator_channels=second.generator_channels[:, 1:],
    )
    # Cavity 1 has no herald pulse or trigger. Cavity 0 still projects once.
    earliest = min(event.start_ticks[0] for event in original.events)
    events = tuple(
        event
        for event in original.events
        if not (event.start_ticks[0] == earliest and event.frequency_mhz[0] > 6900)
    )
    request = replace(
        request,
        mode=mode,
        templates=(replace(original, events=events, readouts=(first, terminal)),),
    )
    result = source.execute(RoundRequest(request, source.snapshot(), 0))
    if isinstance(result, IntegratedRound):
        raw = result.raw.materialize(request.reps, 0)
        assert raw[0].shape[-2] == 2 and raw[1].shape[-2] == 1
        assert result.statistics.state_counts.sum() == request.reps
        assert tuple(
            channel.sums.shape[-2] for channel in result.statistics.channels
        ) == (2, 1)
    else:
        assert tuple(channel.iq.shape[-3] for channel in result.channels) == (2, 1)
