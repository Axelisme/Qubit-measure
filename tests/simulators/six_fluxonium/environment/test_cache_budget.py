"""Six-cavity preparation reuse and independent source physics."""

from contextlib import contextmanager
from dataclasses import replace
from threading import Event

from zcu_tools.device import DeviceManager
from zcu_tools.program.v2 import Pulse, PulseReadout, SweepCfg, TimelineBuilder
from zcu_tools.program.v2.modules.waveform import ConstWaveformCfg, CosineWaveformCfg
from zcu_tools.simulate import routing
from zcu_tools.simulate.evolution import Engine, ModelSource
from zcu_tools.simulators.six_fluxonium.config import parse_six_fluxonium
from zcu_tools.simulators.six_fluxonium.environment.runtime import (
    SixFluxoniumSource,
    six_fluxonium,
)

from tests.program._profiles import profile_soccfg
from tests.simulate.evolution._engine import batch, source
from tests.simulators.six_fluxonium.config._data import six_document


@contextmanager
def backend():
    settings = parse_six_fluxonium(six_document())
    devices = DeviceManager()
    owner = SixFluxoniumSource(settings, devices)
    try:
        yield owner
    finally:
        owner.close()
        devices.close_all_devices()


def test_long_gain_sweep_evolves_only_once_across_rounds(monkeypatch):
    document = six_document()
    document["qubits"]["Q1"]["numerics"]["truncation"] = {
        "native_cutoff": 12,
        "levels": 2,
    }
    config = parse_six_fluxonium(document)
    soccfg = profile_soccfg("six_fluxonium")
    builder = TimelineBuilder(soccfg, reps=2, relax_delay=0)
    gain = builder.add_sweep(
        "gain", SweepCfg(start=0.01, stop=0.5, expts=1001, step=0.00049)
    )
    builder.emit(
        Pulse(
            "drive",
            Pulse.Cfg(
                waveform=CosineWaveformCfg(length=0.008),
                ch=1,
                freq=400.0,
                gain=gain,
                nqz=1,
            ),
        )
    )
    builder.emit(
        PulseReadout(
            "readout",
            PulseReadout.Cfg(
                waveform=ConstWaveformCfg(length=0.02),
                gen_ch=13,
                ro_ch=6,
                freq=6800.0,
                gain=0.01,
                nqz=2,
                ro_length=0.01,
                trig_offset=0.004,
            ),
        )
    )
    program = builder.build()
    work = []
    evolve = routing.evolve

    def observe(engine, source, batches, **kwargs):
        result = evolve(engine, source, batches, **kwargs)
        work.append(len(result.points))
        return result

    # Acquire does not report how many points were evolved; observe the real
    # numeric seam without substituting its policy or result.
    monkeypatch.setattr(routing, "evolve", observe)
    env = six_fluxonium(config, soccfg=soccfg)
    try:
        program.acquire(env.soc, rounds=2, progress=False)
        assert work == [1001]
    finally:
        env.close()


def test_independent_sources_and_model_keys_keep_distinct_physics_after_warmup():
    with backend() as owner:
        expected = []
        sources = []
        for index in range(6):
            base = source()
            model = replace(
                base.model((0,)),
                identity=f"circuit-{index}",
                rates_per_ns=base.model((0,)).rates_per_ns * (index + 1),
            )
            src = ModelSource(
                base.initial_density, lambda level, m=model: replace(m, level=level)
            )
            sources.append(src)
            reference = Engine(1)
            try:
                result = routing.evolve(reference, src, (batch(1),), cancel=Event())
                expected.append(result.densities.tobytes())
            finally:
                reference.close()
        assert len(set(expected)) == 6
        for _ in range(2):
            for single, src, truth in zip(
                owner.sources, sources, expected, strict=True
            ):
                # All engines see identical row keys, but circuit identities differ.
                actual = routing.evolve(single.engine, src, (batch(1),), cancel=Event())
                assert actual.densities.tobytes() == truth
        # A different source must use its own circuit's rates.
        actual = routing.evolve(
            owner.sources[0].engine, sources[-1], (batch(1),), cancel=Event()
        )
        assert actual.densities.tobytes() == expected[-1]
