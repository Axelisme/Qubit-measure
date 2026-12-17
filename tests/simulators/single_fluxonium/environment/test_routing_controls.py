"""Source routing diagnostics and builder-visible acquisition controls."""

import gc
from contextlib import ExitStack, closing
from dataclasses import replace
from threading import Event

import numpy as np
import pytest
from zcu_tools.program.v2.modules.delay import SoftDelay
from zcu_tools.program.v2.modules.pulse import PulseCfg
from zcu_tools.program.v2.modules.readout import PulseReadoutCfg
from zcu_tools.program.v2.modules.waveform import ConstWaveformCfg
from zcu_tools.simulate import routing
from zcu_tools.simulate.evolution import (
    Cancelled,
    CaptureBuffer,
    Engine,
    read_capture_metadata,
)
from zcu_tools.simulate.evolution.kernels import REGISTRY
from zcu_tools.simulate.evolution.kernels.t4 import T4
from zcu_tools.simulate.routing import RoutingHistory
from zcu_tools.simulators.single_fluxonium.config import parse_single_fluxonium
from zcu_tools.simulators.single_fluxonium.environment import runtime

from tests.program._profiles import profile_soccfg
from tests.program._timeline import compile_modules
from tests.simulators._engine import EngineDouble, controlled_engine
from tests.simulators._sources import (
    own_environment,
    record_engines,
    single_environment,
)
from tests.simulators.single_fluxonium.environment._inputs import settings

pytestmark = pytest.mark.sim


def routing_settings():
    values = settings().model_dump(mode="json")
    values["chip"]["temperature_k"] = 0.05
    values["numerics"]["truncation"]["levels"] = 2
    values["numerics"]["time_scale"] = 0
    values["readout"]["adc"]["noise_psd_adc2_ns"] = 0.01
    return parse_single_fluxonium(values)


def read_program(env, *, post_herald_drive=False):
    readout = PulseReadoutCfg(
        gen_ch=0,
        ro_ch=0,
        nqz=1,
        freq=7000,
        gain=0.1,
        waveform=ConstWaveformCfg(length=0.008),
        ro_length=0.004,
        trig_offset=0.002,
    )
    drive = (
        PulseCfg(
            ch=1,
            nqz=1,
            freq=1000,
            gain=0.1,
            waveform=ConstWaveformCfg(length=0.008),
        ).build("drive")
        if post_herald_drive
        else None
    )
    return compile_modules(
        env.soccfg,
        modules=[
            SoftDelay("prefix", 0.008),
            readout.build("herald"),
            drive,
            SoftDelay("wait", 0.024),
            readout.build("terminal"),
        ],
        reps=8,
        initial_delay=0,
        relax_delay=0,
    )


def test_source_passes_projective_spans_and_honors_engine_reuse_answer():
    config = routing_settings()
    history = RoutingHistory()
    env = single_environment(config, soccfg=profile_soccfg("single_fluxonium"))
    try:
        source = runtime.SingleFluxoniumSource(
            config,
            env.devices,
            runtime=runtime.SingleFluxoniumRuntimeOptions(
                engine=EngineDouble(workers=1), families={"t4"}, history=history
            ),
        )
        try:
            program = read_program(env, post_herald_drive=True)
            program.acquire(env.soc, progress=False)
            request = env.soc.binding.rounds[0].acquire
            snapshot = source.snapshot()
            first = source.prepare(request, snapshot)
            assert len(controlled_engine(source.engine).calls) >= 2
            assert all(
                model.history is history
                for model, _ in controlled_engine(source.engine).calls
            )
            diagnostics = first.projection_diagnostics
            assert diagnostics is not None
            assert diagnostics.evolution_calls >= 2
            assert source.prepare(request, snapshot) is first
            controlled_engine(source.engine).reuse_allowed = False
            resolved = source.prepare(request, snapshot)
            assert resolved is not first
            assert resolved.paths.segments_by_kernel == first.paths.segments_by_kernel
        finally:
            source.close()
    finally:
        env.close()


@pytest.fixture
def alternating_requests():
    config = routing_settings()
    with ExitStack() as stack:
        env = own_environment(
            stack, single_environment(config, soccfg=profile_soccfg("single_fluxonium"))
        )
        requests = []
        for drive in (False, True):
            read_program(env, post_herald_drive=drive).acquire(env.soc, progress=False)
            requests.append(env.soc.binding.rounds[0].acquire)
        yield config, env.devices, requests


def test_alternating_programs_reuse_both_preparations(alternating_requests):
    config, devices, (a, b) = alternating_requests
    engine = EngineDouble()
    with closing(
        runtime.SingleFluxoniumSource(
            config,
            devices,
            runtime=runtime.SingleFluxoniumRuntimeOptions(engine=engine),
        )
    ) as source:
        snapshot = source.snapshot()
        first, second = source.prepare(a, snapshot), source.prepare(b, snapshot)
        assert first is not second
        calls = len(engine.calls)
        assert source.prepare(a, snapshot) is first
        assert source.prepare(b, snapshot) is second
        assert len(engine.calls) == calls
        assert source.preparation_cache.builds == 2
        assert source.preparation_cache.hits == 2

        engine.reuse_allowed = False
        assert source.prepare(a, snapshot) is not first
        engine.reuse_allowed = True
        assert source.prepare(b, snapshot) is second
        assert source.preparation_cache.resident_bytes > 0

        # Change a model setting, then restore it. Neither generation may
        # reuse an entry from the first generation.
        changed = config.model_dump(mode="json")
        changed["chip"]["temperature_k"] = 0.06
        source.settings = parse_single_fluxonium(changed)
        assert source.prepare(a, source.snapshot()) is not first
        source.settings = config
        assert source.prepare(b, source.snapshot()) is not second
    assert source.preparation_cache.resident_bytes == 0


def test_invalid_point_dtype_does_not_discard_preparation(alternating_requests):
    config, devices, (request, _) = alternating_requests
    engine = EngineDouble()
    with closing(
        runtime.SingleFluxoniumSource(
            config,
            devices,
            runtime=runtime.SingleFluxoniumRuntimeOptions(engine=engine),
        )
    ) as source:
        validated = source.preflight(request, source.snapshot())
        built = source.prepare_readouts(validated)
        calls = len(engine.calls)
        invalid_points = np.zeros(1, dtype="float64")
        with pytest.raises(ValueError, match="one int64 index per request point"):
            source.prepare_readouts(validated, points=invalid_points)
        assert source.prepare_readouts(validated) is built
        assert len(engine.calls) == calls


def test_reused_preparation_reemits_accuracy_warning(alternating_requests):
    class ExceedingIdle(T4):
        def apply(self, prepared, key_index, table, rows, states, context):
            result = super().apply(prepared, key_index, table, rows, states, context)
            result[:] = True
            return result

    config, devices, (request, _) = alternating_requests
    kernels = tuple(ExceedingIdle() if k.name == "t4" else k for k in REGISTRY)
    engine = Engine(1, kernels=kernels, backend="cpu")
    with closing(
        runtime.SingleFluxoniumSource(
            config,
            devices,
            runtime=runtime.SingleFluxoniumRuntimeOptions(
                engine=engine, families={"t4"}
            ),
        )
    ) as source:
        snapshot = source.snapshot()
        with pytest.warns(RuntimeWarning, match="segment accuracy check exceeded"):
            built = source.prepare(request, snapshot)
        with pytest.warns(RuntimeWarning, match="segment accuracy check exceeded"):
            assert source.prepare(request, snapshot) is built


@pytest.mark.parametrize("error", [RuntimeError, Cancelled])
def test_failed_preparation_clears_all_residents(alternating_requests, error):
    config, devices, (a, b) = alternating_requests
    engine = EngineDouble()
    with closing(
        runtime.SingleFluxoniumSource(
            config,
            devices,
            runtime=runtime.SingleFluxoniumRuntimeOptions(engine=engine),
        )
    ) as source:
        snapshot = source.snapshot()
        source.prepare(a, snapshot)
        source.prepare(b, snapshot)
        assert source.preparation_cache.resident_bytes > 0
        cancel = Event()
        if error is Cancelled:
            cancel.set()
            failed_request = a
        else:
            engine.error = RuntimeError("injected evolution failure")
            failed_request = replace(a, mode="decimated")
        with pytest.raises(error):
            source.prepare(failed_request, snapshot, cancel=cancel)
        assert source.preparation_cache.resident_bytes == 0
        engine.error = None
        builds = source.preparation_cache.builds
        source.prepare(b, snapshot)
        assert source.preparation_cache.builds == builds + 1


def test_zero_preparation_budget_disables_residency(alternating_requests):
    config, devices, (request, _) = alternating_requests
    with closing(
        runtime.SingleFluxoniumSource(
            config,
            devices,
            runtime=runtime.SingleFluxoniumRuntimeOptions(
                engine=EngineDouble(), preparation_cache_bytes=0
            ),
        )
    ) as source:
        snapshot = source.snapshot()
        assert source.prepare(request, snapshot) is not source.prepare(
            request, snapshot
        )
        assert source.preparation_cache.resident_bytes == 0
        assert source.preparation_cache.builds == 2
        assert source.preparation_cache.hits == 0


def test_segment_route_targets_first_retained_single_continuation_span():
    config = routing_settings()
    with ExitStack() as stack:
        env = own_environment(
            stack, single_environment(config, soccfg=profile_soccfg("single_fluxonium"))
        )
        recorder = EngineDouble()
        source = stack.enter_context(
            closing(
                runtime.SingleFluxoniumSource(
                    config,
                    env.devices,
                    runtime=runtime.SingleFluxoniumRuntimeOptions(engine=recorder),
                )
            )
        )
        read_program(env, post_herald_drive=True).acquire(env.soc, progress=False)
        request = env.soc.binding.rounds[0].acquire
        (template,) = request.templates
        request = replace(
            request,
            point_dims=(2,),
            point_names=("sweep",),
            loop_dims=(1, 2),
            templates=(replace(template, points=np.array([1])), template),
        )
        source.prepare(request, source.snapshot())
        model, batches = next(
            (model, batches)
            for model, batches in recorder.calls
            if batches[0].points.tolist() == [1]
            and batches[0].start_ns is not None
            and batches[0].start_ns[0] > 0
        )
        engine = stack.enter_context(closing(Engine(1, backend="cpu")))
        capture = CaptureBuffer()
        routing.evolve(
            engine,
            model,
            batches,
            routes={routing.RowKey(0, 1, 0): routing.Use("dop853", check_guard=False)},
            capture=capture,
        )
    routes = read_capture_metadata(capture.records[0])["routes"]
    (actual,) = (row for row in routes if row["segment"] == 0)
    (drive,) = (event for event in template.events if event.gen_ch == 1)
    start = request.time_base.ns(drive.start_ticks[0])
    duration = request.time_base.ns(drive.duration_ticks[0])
    assert (actual["point"], actual["segment"], actual["start_ns"]) == (1, 0, start)
    assert actual["family"] == "dop853"
    assert actual["duration_ns"] == pytest.approx(duration)


def test_builder_close_preserves_borrowed_history():
    history = RoutingHistory()
    env = single_environment(
        routing_settings(),
        soccfg=profile_soccfg("single_fluxonium"),
        history=history,
    )
    try:
        read_program(env).acquire(env.soc, progress=False)
        generation = history.generation
    finally:
        env.close()
    assert history.generation == generation


def test_builder_rejects_unknown_family_before_acquire():
    with pytest.raises(ValueError, match="unknown kernel families"):
        runtime.single_fluxonium(
            routing_settings(),
            soccfg=profile_soccfg("single_fluxonium"),
            families={"unknown"},
        )


@pytest.mark.parametrize(
    "post_herald_drive, families, domain",
    [
        (False, {"dop853"}, "idle"),
        (True, {"t4"}, "plateau"),
    ],
)
def test_acquire_propagates_engine_failure(
    post_herald_drive,
    families,
    domain,
):
    engine = EngineDouble()
    error = RuntimeError("numeric backend rejected fixture")
    engine.error = error
    env = single_environment(
        routing_settings(),
        engine=engine,
        soccfg=profile_soccfg("single_fluxonium"),
        families=families,
    )
    try:
        program = read_program(env, post_herald_drive=post_herald_drive)
        with pytest.raises(
            RuntimeError, match="numeric backend rejected fixture"
        ) as caught:
            program.acquire(env.soc, progress=False)
        assert caught.value is error
    finally:
        env.close()


@pytest.mark.parametrize("mode", ["integrated", "decimated"])
def test_history_clear_preserves_complete_same_seed_acquire_iq_sequence(mode):
    cleared_history, retained_history = RoutingHistory(), RoutingHistory()
    config = routing_settings()
    cleared = single_environment(
        config,
        soccfg=profile_soccfg("single_fluxonium"),
        history=cleared_history,
    )
    retained = single_environment(
        config,
        soccfg=profile_soccfg("single_fluxonium"),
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
    env = runtime.single_fluxonium(
        routing_settings(), soccfg=profile_soccfg("single_fluxonium")
    )
    read_program(env).acquire(env.soc, progress=False)

    del env
    gc.collect()

    assert engines
    assert all(engine() is None for engine in engines)
