"""Source routing diagnostics, six-history ownership and builder controls."""

import gc
import warnings
from contextlib import ExitStack, closing
from dataclasses import replace

import numpy as np
import pytest
from zcu_tools.cfg_model import MuxReadoutTone
from zcu_tools.device import FakeDevice
from zcu_tools.program.v2 import TimelineBuilder
from zcu_tools.program.v2.modules.readout import MuxReadoutCfg
from zcu_tools.program.v2.simulation import AcquireOutcome
from zcu_tools.simulate import routing
from zcu_tools.simulate.boundary import (
    ACQUISITION_RNG_VERSION,
    AcquireRequest,
    ReadoutSlot,
    ReadoutWindow,
    RoundRequest,
    TimelineTemplate,
)
from zcu_tools.simulate.evolution import (
    CaptureBuffer,
    Engine,
    read_capture_metadata,
)
from zcu_tools.simulate.routing import RoutingHistory
from zcu_tools.simulators.six_fluxonium.config import parse_six_fluxonium
from zcu_tools.simulators.six_fluxonium.environment import runtime
from zcu_tools.simulators.six_fluxonium.environment.routing import route_request

from tests.core._simulation import TIME_BASE, tick_array, tick_tuple
from tests.program._profiles import profile_soccfg
from tests.simulators._controls import interval_drive
from tests.simulators._engine import controlled_engine
from tests.simulators._sources import own_environment, record_engines
from tests.simulators._sources import six_engines as six_engines
from tests.simulators.single_fluxonium.environment._inputs import slot
from tests.simulators.six_fluxonium.config._data import six_document

pytestmark = [pytest.mark.sim, pytest.mark.usefixtures("six_engines")]


def routing_settings():
    document = six_document()
    for qubit in document["qubits"].values():
        qubit["chip"]["temperature_k"] = 0.05
        qubit["numerics"]["truncation"] = {"native_cutoff": 12, "levels": 2}
        qubit["readout"]["adc"]["noise_psd_adc2_ns"] = 0.01
    return parse_six_fluxonium(document)


def read_program(env, *, gain=0.1, controlled=False):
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
    builder = TimelineBuilder(env.soccfg, reps=8, initial_delay=0, relax_delay=0)
    with builder.repeat("reads", 2):
        builder.emit(readout.build("readout"))
        if controlled:
            for channel in (1, 2):
                builder.emit(interval_drive(channel))
        builder.timeline_inc(0.096)
    builder.delay_by_timeline()
    return builder.build()


def test_alternating_programs_reuse_both_preparations_in_each_cavity():
    config = routing_settings()
    with ExitStack() as stack:
        env = own_environment(
            stack,
            runtime.six_fluxonium(config, soccfg=profile_soccfg("six_fluxonium")),
        )
        owner = stack.enter_context(
            closing(runtime.SixFluxoniumSource(config, env.devices))
        )
        requests = []
        for gain in (0.1, 0.2):
            read_program(env, gain=gain).acquire(env.soc, progress=False)
            requests.append(env.soc.binding.rounds[0].acquire)
        snapshot = owner.snapshot()
        for request in requests:
            owner.execute(RoundRequest(request, snapshot, 0))
        observed = owner.sources[:2]
        calls = [len(controlled_engine(single.engine).calls) for single in observed]
        assert all(calls)
        for request in requests:
            owner.execute(RoundRequest(request, snapshot, 0))
        assert [
            len(controlled_engine(single.engine).calls) for single in observed
        ] == calls
        caches = [single.preparation_cache for single in owner.sources]
        assert len(set(caches)) == 6
        assert [cache.builds for cache in caches] == [2, 2, 0, 0, 0, 0]
        assert [cache.hits for cache in caches] == [2, 2, 0, 0, 0, 0]
        occupancy_q2 = caches[1].resident_bytes

        bias = config.qubits.ordered()[0].dc_bias
        device = env.devices.get_all_devices()[bias.source.name]
        assert isinstance(device, FakeDevice)
        device.set_value(bias.source.initial + 0.1 * bias.period)
        for request in requests:
            owner.execute(RoundRequest(request, owner.snapshot(), 0))
        assert [cache.builds for cache in caches[:2]] == [4, 2]
        assert caches[1].hits == 4
        assert caches[1].resident_bytes == occupancy_q2 > 0
        device.set_value(bias.source.initial)
        owner.execute(RoundRequest(requests[0], owner.snapshot(), 0))
        assert [cache.builds for cache in caches[:2]] == [5, 2]
    assert all(cache.resident_bytes == 0 for cache in caches)


def partitioned_request() -> AcquireRequest:
    """Keep ADC 0 on Q1 while ADC 1 changes from Q2 to Q3."""
    frequencies = ([6800.0, 6800.0], [6925.0, 7050.0])
    period = TIME_BASE.period_ticks(1000)
    template = TimelineTemplate(
        np.arange(2, dtype=np.int64),
        (
            replace(slot(0, 0, 64, frequency_mhz=6800), gain=np.array([1e-8, 0.1])),
            replace(slot(0, 0, 64, gain=0.1), frequency_mhz=np.array(frequencies[1])),
        ),
        tuple(
            ReadoutSlot(
                channel,
                26,
                period,
                tick_array([[0.008], [0.008]]),
                np.array(freq)[:, None],
                np.zeros((2, 1)),
                np.zeros((2, 1), dtype=np.int64),
            )
            for channel, freq in enumerate(frequencies)
        ),
        tick_array([0.064, 0.064]),
    )
    return AcquireRequest(
        "integrated",
        (1, 2),
        0,
        tuple(ReadoutWindow(ch, 0, 26, period, tick_tuple((0.008,))) for ch in (0, 1)),
        123,
        0,
        ACQUISITION_RNG_VERSION,
        point_dims=(2,),
        point_names=("sweep",),
        templates=(template,),
        time_base=TIME_BASE,
    )


def test_cached_cavity_partitions_still_warn_for_the_over_limit_partition(monkeypatch):
    # Readout-limit calibration is an environment constant, not a YAML option.
    fractions = {f"Q{i}": (1e-6,) if i == 1 else () for i in range(1, 7)}
    monkeypatch.setattr(runtime, "SIX_READOUT_LIMIT_FRACTIONS", fractions)
    document = six_document()
    document["qubits"]["Q1"]["readout"]["resonator"]["charge_coefficient_ghz"] = 0.03
    config = parse_six_fluxonium(document)
    request = partitioned_request()
    with ExitStack() as stack:
        env = own_environment(
            stack, runtime.six_fluxonium(config, soccfg=profile_soccfg("six_fluxonium"))
        )
        owner = stack.enter_context(
            closing(runtime.SixFluxoniumSource(config, env.devices))
        )
        q1 = owner.sources[0]
        engine = controlled_engine(q1.engine)
        for acquire_sequence in (0, 1):
            owner.begin_acquire()
            current = replace(request, sequence=acquire_sequence)
            snapshot = owner.snapshot()
            rounds = tuple(RoundRequest(current, snapshot, index) for index in (0, 1))
            for round_request in rounds:
                owner.execute(round_request)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", UserWarning)
                owner.finish_acquire(
                    AcquireOutcome(rounds, 0, 0, True, str(acquire_sequence))
                )
            limits = [str(w.message) for w in caught if "n_max=" in str(w.message)]
            assert len(limits) == 1, f"acquire {acquire_sequence}: {limits}"
            assert "Q1" in limits[0]
            assert len(engine.calls) == 2


def test_failed_cavity_preparation_keeps_other_cavity_entries_reusable():
    config = routing_settings()
    request = partitioned_request()
    (template,) = request.templates
    q1_tone, switched_tone = template.events
    changed = replace(
        request,
        sequence=1,
        templates=(
            replace(
                template,
                events=(
                    q1_tone,
                    replace(switched_tone, gain=switched_tone.gain * 2),
                ),
            ),
        ),
    )
    with ExitStack() as stack:
        env = own_environment(
            stack, runtime.six_fluxonium(config, soccfg=profile_soccfg("six_fluxonium"))
        )
        owner = stack.enter_context(
            closing(runtime.SixFluxoniumSource(config, env.devices))
        )
        snapshot = owner.snapshot()
        children = owner.sources[:3]
        engines = [controlled_engine(child.engine) for child in children]
        caches = [child.preparation_cache for child in children]
        owner.execute(RoundRequest(request, snapshot, 0))
        resident = [cache.resident_bytes for cache in caches]
        assert all(resident)

        engines[1].error = RuntimeError("Q2 evolution failed")
        with pytest.raises(RuntimeError, match="Q2 evolution failed"):
            owner.execute(RoundRequest(changed, snapshot, 0))
        assert [cache.resident_bytes for cache in caches] == [
            resident[0],
            0,
            resident[2],
        ]

        engines[1].error = None
        before = [len(engine.calls) for engine in engines]
        owner.execute(RoundRequest(replace(request, sequence=2), snapshot, 0))
        assert [len(engine.calls) for engine in engines] == [
            before[0],
            before[1] + 1,
            before[2],
        ]


def test_source_passes_cavity_spans_and_honors_engine_reuse_answer():
    config = routing_settings()
    history = RoutingHistory()
    env = runtime.six_fluxonium(config, soccfg=profile_soccfg("six_fluxonium"))
    try:
        source = runtime.SixFluxoniumSource(
            config, env.devices, history=history, families={"t4"}
        )
        try:
            program = read_program(env, controlled=True)
            program.acquire(env.soc, progress=False)
            request = env.soc.binding.rounds[0].acquire
            source.execute(RoundRequest(request, source.snapshot(), 0))
            groups = route_request(config, request)
            assert len(groups) == 2
            for group in groups:
                single = source.sources[group.cavity]
                subrequest = replace(
                    request,
                    templates=group.templates,
                    readouts=tuple(
                        window
                        for window in request.readouts
                        if window.channel in group.channels
                    ),
                )
                snapshot = single.snapshot()
                first = single.prepare(subrequest, snapshot)
                assert len(controlled_engine(single.engine).calls) >= 2
                assert all(
                    model.history is history
                    for model, _ in controlled_engine(single.engine).calls
                )
                diagnostics = first.projection_diagnostics
                assert diagnostics is not None
                assert diagnostics.evolution_calls >= 2
                assert single.prepare(subrequest, snapshot) is first
                controlled_engine(single.engine).reuse_allowed = False
                resolved = single.prepare(subrequest, snapshot)
                assert resolved is not first
                assert (
                    resolved.paths.segments_by_kernel == first.paths.segments_by_kernel
                )
        finally:
            source.close()
    finally:
        env.close()


def test_segment_route_uses_six_child_compact_point_id():
    config = routing_settings()
    with ExitStack() as stack:
        env = own_environment(
            stack, runtime.six_fluxonium(config, soccfg=profile_soccfg("six_fluxonium"))
        )
        source = stack.enter_context(
            closing(runtime.SixFluxoniumSource(config, env.devices))
        )
        read_program(env, controlled=True).acquire(env.soc, progress=False)
        request = env.soc.binding.rounds[0].acquire
        (template,) = request.templates
        other = replace(
            template,
            points=np.array([1]),
            events=tuple(
                replace(e, frequency_mhz=e.frequency_mhz + 250)
                if e.gen_ch == 0
                else replace(e, gen_ch=e.gen_ch + 2)
                for e in template.events
            ),
            readouts=tuple(
                replace(w, frequency_mhz=w.frequency_mhz + 250)
                for w in template.readouts
            ),
        )
        request = replace(
            request,
            point_dims=(2,),
            point_names=("sweep",),
            loop_dims=(1, 2),
            templates=(other, template),
        )
        source.execute(RoundRequest(request, source.snapshot(), 0))
        group = next(
            group
            for group in route_request(config, request)
            if group.points.tolist() == [1]
        )
        model, batches = controlled_engine(source.sources[group.cavity].engine).calls[
            -1
        ]
        engine = stack.enter_context(closing(Engine(1, backend="cpu")))
        capture = CaptureBuffer()
        routing.evolve(
            engine,
            model,
            batches,
            routes={routing.RowKey(0, 0, 0): routing.Use("dop853")},
            capture=capture,
        )
        with pytest.raises(ValueError, match="no segment"):
            routing.evolve(
                engine,
                model,
                batches,
                routes={routing.RowKey(0, 1, 0): routing.Use("dop853")},
            )

    routes = read_capture_metadata(capture.records[0])["routes"]
    (row,) = (route for route in routes if route["segment"] == 0)
    assert (row["point"], row["segment"], row["family"]) == (0, 0, "dop853")


def test_builder_rejects_unknown_family_before_acquire():
    with pytest.raises(ValueError, match="unknown kernel families"):
        runtime.six_fluxonium(
            routing_settings(),
            soccfg=profile_soccfg("six_fluxonium"),
            families={"unknown"},
        )


def test_acquire_passes_family_policy_and_propagates_engine_failure(six_engines):
    families = {"dop853"}
    env = runtime.six_fluxonium(
        routing_settings(),
        soccfg=profile_soccfg("six_fluxonium"),
        families=families,
    )
    try:
        error = RuntimeError("numeric backend rejected fixture")
        for engine in six_engines:
            engine.error = error
        with pytest.raises(
            RuntimeError, match="numeric backend rejected fixture"
        ) as caught:
            read_program(env).acquire(env.soc, progress=False)
        assert caught.value is error
        assert [
            engine.requested_families for engine in six_engines if engine.calls
        ] == [families]
    finally:
        env.close()


@pytest.mark.parametrize("borrowed", [False, True])
def test_source_keeps_six_owned_histories_or_borrows_one_without_clearing_on_close(
    borrowed,
):
    config = routing_settings()
    shared = RoutingHistory() if borrowed else None
    env = runtime.six_fluxonium(config, soccfg=profile_soccfg("six_fluxonium"))
    try:
        source = runtime.SixFluxoniumSource(config, env.devices, history=shared)
        try:
            assert len(source.sources) == 6
            histories = tuple(
                single.model_facts(single.snapshot()).source.history
                for single in source.sources
            )
            if borrowed:
                assert all(history is shared for history in histories)
            else:
                assert len({id(history) for history in histories}) == 6
            generations = tuple(history.generation for history in histories)
            source.close()
            assert tuple(history.generation for history in histories) == tuple(
                generation if borrowed else generation + 1 for generation in generations
            )
        finally:
            source.close()
    finally:
        env.close()


def test_builder_close_preserves_borrowed_history():
    history = RoutingHistory()
    env = runtime.six_fluxonium(
        routing_settings(),
        soccfg=profile_soccfg("six_fluxonium"),
        history=history,
    )
    try:
        read_program(env).acquire(env.soc, progress=False)
        generation = history.generation
    finally:
        env.close()
    assert history.generation == generation


@pytest.mark.parametrize("mode", ["integrated", "decimated"])
def test_history_clear_preserves_complete_same_seed_cavity_iq_sequence(mode):
    cleared_history, retained_history = RoutingHistory(), RoutingHistory()
    config = routing_settings()
    cleared = runtime.six_fluxonium(
        config,
        soccfg=profile_soccfg("six_fluxonium"),
        history=cleared_history,
    )
    retained = runtime.six_fluxonium(
        config,
        soccfg=profile_soccfg("six_fluxonium"),
        history=retained_history,
    )
    try:
        cleared_program, retained_program = (
            read_program(cleared),
            read_program(retained),
        )
        for index in range(4):
            if index == 2:
                cleared_history.clear()
            if mode == "integrated":
                actual = cleared_program.acquire(cleared.soc, progress=False)
                expected = retained_program.acquire(retained.soc, progress=False)
            else:
                actual = cleared_program.acquire_decimated(cleared.soc, progress=False)
                expected = retained_program.acquire_decimated(
                    retained.soc, progress=False
                )
            for actual_iq, expected_iq in zip(actual, expected, strict=True):
                np.testing.assert_array_equal(actual_iq, expected_iq)
            actual_raw, expected_raw = (
                cleared_program.get_raw(),
                retained_program.get_raw(),
            )
            assert actual_raw is not None and expected_raw is not None
            for actual_iq, expected_iq in zip(actual_raw, expected_raw, strict=True):
                np.testing.assert_array_equal(actual_iq, expected_iq)
    finally:
        for env in (cleared, retained):
            env.close()


def test_unreferenced_environment_releases_its_engines_without_close(monkeypatch):
    engines = record_engines(monkeypatch, runtime)
    env = runtime.six_fluxonium(
        routing_settings(), soccfg=profile_soccfg("six_fluxonium")
    )
    read_program(env).acquire(env.soc, progress=False)

    del env
    gc.collect()

    assert engines
    assert all(engine() is None for engine in engines)
