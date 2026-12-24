"""Source-owned noiseless preparations, fresh per-acquire streams and bounded reuse."""

from contextlib import ExitStack, closing
from dataclasses import replace
from unittest.mock import Mock

import pytest
from zcu_tools.device import DeviceManager
from zcu_tools.program.v2.simulation import IntegratedRound
from zcu_tools.simulate import routing
from zcu_tools.simulate.boundary import RoundRequest
from zcu_tools.simulators.ftf.environment import FTFSource
from zcu_tools.simulators.ftf.environment import template as template_module

from tests.core._simulation import tick_array, ticks
from tests.program._profiles import profile_soccfg
from tests.program._timeline import compile_modules
from tests.simulators._engine import EngineDouble
from tests.simulators.ftf.environment._templates import (
    drift_settings,
    expect_statistics,
    request,
    settings,
    snapshot,
    template,
)

pytestmark = pytest.mark.sim


def test_delivered_raw_keeps_its_round_after_eviction_and_close():
    source = FTFSource(
        settings().with_telemetry(enabled=False),
        DeviceManager(),
        soccfg=profile_soccfg("ftf"),
        engine=EngineDouble(),
    )
    acquire = request()
    try:
        session = source.open_acquire(acquire)
        result = session.sample_round(snapshot(), 2)
        assert isinstance(result, IntegratedRound)
        expected = {
            channel: raw.tobytes()
            for channel, raw in result.raw.materialize(
                acquire.reps, acquire.avg_level
            ).items()
        }
        source.preparation_cache.max_bytes = 0
        source.open_acquire(replace(acquire, sequence=8)).sample_round(snapshot(), 3)
    finally:
        source.close()

    delivered = result.raw.materialize(acquire.reps, acquire.avg_level)
    assert {channel: raw.tobytes() for channel, raw in delivered.items()} == expected
    for raw in delivered.values():
        raw.flat[0] += 1
    again = result.raw.materialize(acquire.reps, acquire.avg_level)
    assert {channel: raw.tobytes() for channel, raw in again.items()} == expected


def draw(source, acquire=None, snap=None):
    return source.execute(
        RoundRequest(
            request() if acquire is None else acquire,
            snapshot() if snap is None else snap,
            0,
        )
    )


@pytest.fixture
def delayed_readout_template():
    """Leave room for shaped controls and retain each ADC's readout offset."""
    base = template(tones=1)
    readout = base.events[-1]
    shift = ticks(0.140) - readout.start_ticks
    return replace(
        base,
        events=(
            *base.events[:-1],
            replace(readout, start_ticks=readout.start_ticks + shift),
        ),
        readouts=tuple(
            replace(window, trigger_ticks=window.trigger_ticks + shift[:, None])
            for window in base.readouts
        ),
        duration_ticks=base.duration_ticks + shift,
    )


def test_preparation_hits_preserve_routes_for_later_acquires(
    delayed_readout_template,
):
    import numpy as np
    from zcu_tools.simulate.boundary import PulseEnvelope

    base = delayed_readout_template
    drive, readout = base.events
    times = np.linspace(0.0, 0.128, 129)
    waveform = PulseEnvelope(
        1344,  # 1 ns on the synthetic clock.
        tuple(np.exp(-0.5 * ((times - 0.064) / 0.032) ** 2).astype(complex)),
    )
    drive = replace(
        drive,
        start_ticks=tick_array(np.zeros(2)),
        duration_ticks=tick_array(np.full(2, 0.128)),
        gain=np.full(2, -0.002),
        envelopes=(waveform,),
    )
    readout = replace(readout, start_ticks=tick_array(np.full(2, 0.140)))
    acquire = request(templates=(replace(base, events=(drive, readout)),))
    routes = []
    for clear in (False, True):
        source = FTFSource(settings(), DeviceManager(), soccfg=profile_soccfg("ftf"))
        try:
            draw(source, acquire)
            first_paths = source.evaluations[0].paths.segments_by_kernel
            if clear:
                source.preparation_cache.clear()
            draw(source, replace(acquire, sequence=8))
            assert source.preparation_cache.hits == (0 if clear else 1)
            assert source.evaluations[0].paths.segments_by_kernel == first_paths
            later_drive = replace(drive, phase_deg=drive.phase_deg + 17.0)
            later = replace(base, events=(later_drive, readout))
            draw(source, replace(acquire, templates=(later,), sequence=9))
            routes.append(source.evaluations[0].paths.segments_by_kernel)
        finally:
            source.close()
    assert routes[0] == routes[1]


@pytest.fixture
def shaped_template(delayed_readout_template):
    import numpy as np
    from zcu_tools.simulate.boundary import PulseEnvelope

    base = delayed_readout_template
    drive, readout = base.events
    times = np.linspace(0.0, 0.128, 129)
    waveform = PulseEnvelope(
        1344,  # 1 ns on the synthetic clock.
        tuple(np.exp(-0.5 * ((times - 0.064) / 0.032) ** 2).astype(complex)),
    )
    return replace(
        base,
        events=(
            replace(
                drive,
                start_ticks=tick_array(np.zeros(2)),
                duration_ticks=tick_array(np.full(2, 0.128)),
                gain=np.full(2, -0.002),
                envelopes=(waveform,),
            ),
            replace(readout, start_ticks=tick_array(np.full(2, 0.140))),
        ),
    )


@pytest.mark.parametrize("drifting", [False, True])
def test_period_reuse_across_readout_lengths_after_cancel(
    shaped_template, drifting, tmp_path
):
    from contextlib import nullcontext
    from threading import Event

    from zcu_tools.simulate.evolution import Cancelled
    from zcu_tools.simulate.rebuild import RebuildTrace, current_trace
    from zcu_tools.simulators.ftf.environment import FTFAcquisitionOptions
    from zcu_tools.simulators.preparation_cache import PreparationCache

    config = drift_settings(sigma=0) if drifting else settings()
    drive, readout = shaped_template.events
    shorter = replace(readout, duration_ticks=readout.duration_ticks - ticks(0.002))
    first = request(templates=(shaped_template,))
    second = replace(
        first,
        sequence=9,
        templates=(replace(shaped_template, events=(drive, shorter)),),
    )
    trace = RebuildTrace()
    token = current_trace.set(trace)
    try:
        with (
            closing(
                FTFSource(
                    config,
                    DeviceManager(),
                    soccfg=profile_soccfg("ftf"),
                    acquisition=FTFAcquisitionOptions(
                        truth_log=tmp_path / "truth.jsonl"
                    ),
                )
            ) as source,
            PreparationCache[bytes]().reuse_scope() if drifting else nullcontext(),
        ):
            cancel = Event()
            cancel.set()
            session = source.open_acquire(first)
            with pytest.raises(Cancelled):
                session.sample_round(snapshot(), 0, cancel=cancel)
            failed = source.open_acquire(replace(first, sequence=7))
            broken = Mock(spec=Event)
            broken.is_set.side_effect = RuntimeError("failed cancellation query")
            with pytest.raises(RuntimeError, match="failed cancellation query"):
                failed.sample_round(snapshot(), 0, cancel=broken)
            draw(source, replace(first, sequence=8))
            periods = [e for e in trace.events if e["product"] == "period"]
            assert periods and all(e["status"] == "build" for e in periods)
            draw(source, second)
            later = [e for e in trace.events if e["product"] == "period"][
                len(periods) :
            ]
            assert later
            assert all(e["status"] == ("build" if drifting else "hit") for e in later)
    finally:
        current_trace.reset(token)


@pytest.mark.parametrize("rebuild", [False, True])
def test_cached_and_rebuilt_small_acquires_keep_their_route_after_a_large_one(
    rebuild, shaped_template, monkeypatch
):
    shaped = shaped_template
    small = request(templates=(shaped,))
    large = replace(
        small,
        sequence=8,
        point_dims=(160,),
        loop_dims=(3, 160),
        templates=tuple(
            replace(shaped, points=shaped.points + 2 * i) for i in range(80)
        ),
    )
    evolve = Mock(wraps=routing.evolve)
    monkeypatch.setattr(routing, "evolve", evolve)
    routes = []
    for clear in (False, True):
        source = FTFSource(settings(), DeviceManager(), soccfg=profile_soccfg("ftf"))
        try:
            draw(source, small)
            assert (
                source.evaluations[0].paths.segments_by_kernel.get("shaped_sambe") == 2
            )
            if rebuild:
                source.preparation_cache.clear()
                draw(source, replace(small, sequence=8))
            draw(source, large)
            if clear:
                source.preparation_cache.clear()
            evolve.reset_mock()
            draw(source, replace(small, sequence=9))
            assert evolve.called == clear
            routes.append(source.evaluations[0].paths.segments_by_kernel)
        finally:
            source.close()
    assert routes[0] == routes[1]
    assert routes[0].get("shaped_sambe") == 2


def test_shaped_drive_cache_hit_keeps_diagnostics_without_reinserting(
    delayed_readout_template,
):
    import numpy as np
    from zcu_tools.simulate.boundary import PulseEnvelope
    from zcu_tools.simulators.preparation_cache import PreparationCache

    class CountingPreparations[T](PreparationCache[T]):
        def __init__(self):
            super().__init__()
            self.puts = 0

        def put(self, key, value):
            self.puts += 1
            super().put(key, value)

    source = FTFSource(settings(), DeviceManager(), soccfg=profile_soccfg("ftf"))
    cache = CountingPreparations()
    source.preparation_cache = cache
    base = delayed_readout_template
    drive, readout = base.events
    times = np.linspace(0.0, 0.128, 129)
    waveform = PulseEnvelope(
        1344,  # 1 ns on the synthetic clock.
        tuple(np.exp(-0.5 * ((times - 0.064) / 0.032) ** 2).astype(complex)),
    )
    acquire = request(
        templates=(
            replace(
                base,
                events=(
                    replace(
                        drive,
                        start_ticks=tick_array(np.zeros(2)),
                        duration_ticks=tick_array(np.full(2, 0.128)),
                        gain=np.full(2, -0.002),
                        envelopes=(waveform,),
                    ),
                    replace(readout, start_ticks=tick_array(np.full(2, 0.140))),
                ),
            ),
        )
    )
    try:
        draw(source, acquire)
        first_paths = source.evaluations[0].paths
        draw(source, replace(acquire, sequence=8))
        assert source.evaluations[0].paths == first_paths
        assert cache.hits == 1
        assert cache.puts == 1, (
            "unchanged results must retain their population preparation"
        )
    finally:
        source.close()


@pytest.mark.parametrize("clear", [False, True])
def test_repeated_content_keeps_routes_stable_with_or_without_preparation_cache(
    clear, delayed_readout_template
):
    import numpy as np
    from zcu_tools.simulate.boundary import PulseEnvelope

    base = delayed_readout_template
    drive, readout = base.events
    times = np.linspace(0.0, 0.128, 129)
    waveform = PulseEnvelope(
        1344,  # 1 ns on the synthetic clock.
        tuple(np.exp(-0.5 * ((times - 0.064) / 0.032) ** 2).astype(complex)),
    )
    acquire = request(
        templates=(
            replace(
                base,
                events=(
                    replace(
                        drive,
                        start_ticks=tick_array(np.zeros(2)),
                        duration_ticks=tick_array(np.full(2, 0.128)),
                        gain=np.full(2, -0.002),
                        envelopes=(waveform,),
                    ),
                    replace(readout, start_ticks=tick_array(np.full(2, 0.140))),
                ),
            ),
        )
    )
    source = FTFSource(settings(), DeviceManager(), soccfg=profile_soccfg("ftf"))
    try:
        draw(source, acquire)
        first_paths = source.evaluations[0].paths
        assert first_paths.segments_by_kernel.get("shaped_sambe") == 2
        for sequence in range(8, 20):
            if clear:
                source.preparation_cache.clear()
            draw(source, replace(acquire, sequence=sequence))
            assert source.evaluations[0].paths == first_paths
    finally:
        source.close()


def test_mixed_cavity_drive_preparation_is_reused_across_acquires(monkeypatch):
    import numpy as np

    base = template()
    earlier = replace(
        base.events[-1],
        start_ticks=tick_array(np.zeros(2)),
        duration_ticks=tick_array(np.full(2, 0.002)),
        envelopes=(None,),
    )
    acquire = replace(
        request(
            templates=(
                replace(base, events=(earlier, *base.events)),
                replace(base, points=base.points + 2),
            )
        ),
        point_dims=(4,),
        loop_dims=(3, 4),
    )
    evolve = routing.evolve
    calls = 0

    def observe_evolve(engine, model, batches, **kwargs):
        nonlocal calls
        calls += 1
        return evolve(engine, model, batches, **kwargs)

    # Equal outputs do not distinguish reuse from another solve. Observe the
    # public evolution handoff.
    monkeypatch.setattr(routing, "evolve", observe_evolve)
    with closing(
        FTFSource(settings(), DeviceManager(), soccfg=profile_soccfg("ftf"))
    ) as source:
        draw(source, acquire)
        first_calls = calls
        assert first_calls > 0
        draw(source, replace(acquire, sequence=8))
        assert calls == first_calls


def test_equal_content_acquires_skip_adc_preparation_and_keep_streams_exact():
    source = FTFSource(settings(), DeviceManager(), soccfg=profile_soccfg("ftf"))
    reference = FTFSource(settings(), DeviceManager(), soccfg=profile_soccfg("ftf"))
    try:
        first = expect_statistics(draw(source))
        later = replace(request(), sequence=8)
        second_delivery = draw(source, later)
        assert isinstance(second_delivery, IntegratedRound)
        second = expect_statistics(second_delivery)
        assert source.preparation_cache.builds == 1
        assert source.preparation_cache.hits == 1
        expected_delivery = draw(reference, later)
        assert isinstance(expected_delivery, IntegratedRound)
        expected = expect_statistics(expected_delivery)
        assert first.channels[0].sums.tobytes() != second.channels[0].sums.tobytes()
        assert second.channels[0].sums.tobytes() == expected.channels[0].sums.tobytes()
        assert second.state_counts.tobytes() == expected.state_counts.tobytes()
        assert source.evaluations[0].acquire_sequence == 8
        assert source.evaluations[0].round_index == 0
        assert (
            second_delivery.raw.materialize(later.reps, later.avg_level)[0].tobytes()
            == expected_delivery.raw.materialize(later.reps, later.avg_level)[
                0
            ].tobytes()
        )
    finally:
        source.close()
        reference.close()


@pytest.mark.parametrize(
    "change",
    [
        "contents",
        "envelope",
        "snapshot",
        "receiver",
        "tolerance",
        "revision",
        "engine",
        "mode",
        "layout",
        "reps",
    ],
)
def test_changed_preparation_inputs_miss(change, monkeypatch):
    source = FTFSource(settings(), DeviceManager(), soccfg=profile_soccfg("ftf"))
    cleanup = ExitStack()
    try:
        draw(source)
        assert hasattr(source, "preparation_cache"), (
            "source must own bounded preparations"
        )
        acquire, snap = request(), snapshot()
        if change in ("contents", "envelope"):
            t = acquire.templates[0]
            event = t.events[0]
            if change == "contents":
                # Borrowed C1 arrays can change in place, even with the same record identity.
                event.phase_deg[0] += 3
            else:
                env = event.envelopes[0]
                assert env is not None
                event = replace(event, envelopes=(replace(env, values=(1j, 1j)),))
            acquire = replace(acquire, templates=(replace(t, events=(event,)),))
        elif change == "snapshot":
            snap = replace(snap, model_identity="changed")
        elif change == "receiver":
            source.readout = replace(
                source.readout,
                pulse=replace(source.readout.pulse, gain=2 * source.readout.pulse.gain),
            )
        elif change == "tolerance":
            n = source.settings.numerics
            source.settings = source.settings.model_copy(
                update={
                    "numerics": n.model_copy(
                        update={
                            "solver": n.solver.model_copy(
                                update={"rtol": n.solver.rtol * 2}
                            )
                        }
                    )
                }
            )
        elif change == "revision":
            # No public seam changes the backend revision; observe the preparation miss through acquire.
            monkeypatch.setattr(template_module, "BACKEND_VERSION", "changed-backend")
        elif change == "engine":
            from zcu_tools.simulate.evolution import Engine

            cleanup.callback(source.engine.close)
            source.engine = Engine(1)
        elif change == "mode":
            acquire = request("decimated")
        elif change == "layout":
            acquire = replace(
                acquire,
                point_dims=(1, 2),
                point_names=("outer", "inner"),
                loop_dims=(3, 1, 2),
            )
        else:
            acquire = replace(acquire, reps=4, loop_dims=(4, 2))
        draw(source, acquire, snap)
        assert source.preparation_cache.builds == 2
        assert source.preparation_cache.hits == 0
    finally:
        source.close()
        cleanup.close()


def test_close_and_failed_preparation_release_residents():
    source = FTFSource(settings(), DeviceManager(), soccfg=profile_soccfg("ftf"))
    try:
        draw(source)
        cache = source.preparation_cache
        assert cache.resident_bytes > 0
        ordinary = request()
        (first,) = ordinary.templates
        (window,) = first.readouts
        wrong_gen = replace(window, generator_channels=window.generator_channels + 1)
        invalid = replace(ordinary, templates=(replace(first, readouts=(wrong_gen,)),))
        with pytest.raises(
            ValueError, match="ADC timing and its bound readout generator"
        ):
            draw(source, invalid)
        assert cache.resident_bytes == 0
        draw(source)
        assert cache.resident_bytes > 0
        source.close()
        assert cache.resident_bytes == 0
        with pytest.raises(RuntimeError, match="closed"):
            source.open_acquire(request())
    finally:
        source.close()


def test_preparation_hits_reemit_accuracy_warning_and_keep_numeric_identity():
    from zcu_tools.simulate.evolution import Engine
    from zcu_tools.simulate.evolution.kernels import REGISTRY
    from zcu_tools.simulate.evolution.kernels.t4 import T4

    class ExceedingIdle(T4):
        def apply(self, prepared, key_index, table, rows, states, context):
            result = super().apply(prepared, key_index, table, rows, states, context)
            result[:] = True
            return result

    kernels = tuple(ExceedingIdle() if k.name == "t4" else k for k in REGISTRY)
    source = FTFSource(
        settings(),
        DeviceManager(),
        soccfg=profile_soccfg("ftf"),
        engine=Engine(1, kernels=kernels),
    )
    try:
        with pytest.warns(RuntimeWarning, match="segment accuracy check exceeded"):
            draw(source)
        paths = source.evaluations[0].paths
        with pytest.warns(RuntimeWarning, match="segment accuracy check exceeded"):
            draw(source, replace(request(), sequence=8))
        assert source.evaluations[0].paths == paths
        assert source.evaluations[0].acquire_sequence == 8
    finally:
        source.close()


def test_public_acquire_stop_reentry_and_delayed_raw_survive_preparation_hits():
    from zcu_tools.program.v2.modules.readout import PulseReadoutCfg
    from zcu_tools.program.v2.modules.waveform import ConstWaveformCfg
    from zcu_tools.simulators.ftf.environment import ftf

    env = ftf(settings(), soccfg=profile_soccfg("ftf"))
    try:
        prog = compile_modules(
            env.soccfg,
            modules=[
                PulseReadoutCfg(
                    gen_ch=0,
                    ro_ch=0,
                    nqz=1,
                    freq=6000,
                    gain=0.1,
                    waveform=ConstWaveformCfg(length=0.02),
                    ro_length=0.02,
                ).build("readout")
            ],
            reps=3,
        )
        observed = []

        def hook(count, data, stop):
            observed.append(count)
            with pytest.raises(RuntimeError, match="active|reentr"):
                prog.acquire(env.soc, progress=False)
            stop.set()

        prog.acquire(
            env.soc,
            progress=False,
            round_hook=hook,
            rounds=3,
        )
        first_request = env.soc.binding.last_request
        assert first_request is not None
        raw = prog.get_raw()
        assert raw is not None
        first_raw = raw[0].copy()
        prog.acquire(
            env.soc,
            progress=False,
            round_hook=hook,
            rounds=3,
        )
        assert observed == [1, 1]
        second_request = env.soc.binding.last_request
        assert second_request is not None
        assert second_request.sequence == first_request.sequence + 1
        assert raw[0].tobytes() == first_raw.tobytes()
        again = prog.get_raw()
        assert again is not None
        assert again[0].shape == first_raw.shape
    finally:
        env.devices.close_all_devices()
