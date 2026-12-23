"""FTF reports the dispersive photon limit at the acquire boundary."""

import warnings
from contextlib import closing
from dataclasses import replace

import numpy as np
import pytest
from zcu_tools.device import DeviceManager
from zcu_tools.program.v2.modules.pulse import PulseCfg
from zcu_tools.program.v2.modules.readout import PulseReadoutCfg
from zcu_tools.program.v2.modules.waveform import ConstWaveformCfg
from zcu_tools.program.v2.simulation import SimulationBinding, SimulationCallbacks
from zcu_tools.simulate.evolution import EvolutionResult, PathDiagnostics
from zcu_tools.simulators.ftf.config import parse_ftf
from zcu_tools.simulators.ftf.environment import FTFSource, ftf, runtime

from tests.core._simulation import tick_array, ticks
from tests.program._profiles import profile_soccfg
from tests.program._timeline import compile_modules
from tests.simulators._engine import EngineDouble
from tests.simulators.ftf.environment._templates import (
    request,
    settings,
    snapshot,
    template,
)

pytestmark = pytest.mark.sim


def _source(engine, *, cavity, narrow=False, coupled=True):
    config = settings().with_telemetry(enabled=False)
    pair = config.readout.resonators
    values = {}
    for name in ("r1", "r2"):
        resonator = getattr(pair, name)
        updates = {}
        if narrow and name == cavity:
            updates.update(kappa_external_mhz=1e-7, kappa_internal_mhz=1e-7)
        if name != cavity or not coupled:
            updates["charge_coefficients_ghz"] = (
                resonator.charge_coefficients_ghz.model_copy(
                    update=dict.fromkeys(("f1", "coupler", "f2"), 0.0)
                )
            )
        values[name] = resonator.model_copy(update=updates)
    readout = config.readout.model_copy(
        update={"resonators": pair.model_copy(update=values)}
    )
    return FTFSource(
        config.model_copy(update={"readout": readout}),
        DeviceManager(),
        soccfg=profile_soccfg("ftf"),
        engine=engine,
    )


def _acquire_warnings(source, driven, *, rounds=1, acquisitions=1):
    binding = SimulationBinding(
        snapshot,
        source.execute,
        backend_version="ftf-photon-limit-test",
        callbacks=SimulationCallbacks(
            on_begin=source.begin_acquire, on_end=source.finish_acquire
        ),
    )
    messages = []
    for _ in range(acquisitions):
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always", UserWarning)
            with binding.acquire() as sequence:
                inputs = replace(request(templates=(driven,)), sequence=sequence)
                for index in range(rounds):
                    binding.sample_round(inputs, index)
                    assert not captured, "diagnostics belong at acquire completion"
        assert all(item.category is UserWarning for item in captured)
        messages.append(tuple(str(item.message) for item in captured))
    return messages


def _state_one_tone(source, cavity):
    frequencies = source.model_facts(snapshot()).readout.frequencies_ghz
    return np.full(2, 1000 * frequencies[1, 0 if cavity == "r1" else 1])


def test_acquire_with_two_retained_levels():
    base = template()
    terminal = replace(base.events[0], gain=np.zeros(2))
    with closing(_source(EngineDouble(), cavity="r1")) as source:
        (messages,) = _acquire_warnings(source, replace(base, events=(terminal,)))
    assert messages == ()


@pytest.mark.parametrize("cavity", ["r1", "r2"])
def test_terminal_readout_reports_each_cavity_once(cavity, monkeypatch):
    fractions = {
        name: (1.0, 1e-10) if name == cavity.upper() else () for name in ("R1", "R2")
    }
    # Neither the public circuit settings nor the acquire lets us set calibration fractions.
    monkeypatch.setattr(runtime, "READOUT_LIMIT_FRACTIONS", fractions)
    state = np.array([[[0.0, 0.0], [0.0, 1.0]]] * 2, dtype=complex)
    engine = EngineDouble(
        result=EvolutionResult(np.arange(2), state, PathDiagnostics())
    )
    with closing(_source(engine, cavity=cavity)) as source:
        base = template()
        terminal = replace(
            base.events[0], frequency_mhz=_state_one_tone(source, cavity)
        )
        driven = replace(base, events=(terminal,))
        first, reused = _acquire_warnings(source, driven, rounds=2, acquisitions=2)
    assert first == reused
    assert len(first) == 1
    assert cavity.upper() in first[0]
    assert "n_max" in first[0]


class _EarlyPopulationEngine(EngineDouble):
    """Prescribe excited population only after controls end at 4 ns."""

    def __init__(self, population):
        super().__init__()
        self.population = population

    def route(self, source, batches, **kwargs):
        result = super().route(source, batches, **kwargs)
        excited = self.population * (np.concatenate([b.end_ns for b in batches]) == 4)
        density = np.zeros_like(result.densities)
        density[:, 0, 0] = 1 - excited
        density[:, 1, 1] = excited
        return replace(result, densities=density)


@pytest.mark.parametrize(
    ("population", "gain", "coupled", "exceeds"),
    [
        # This tone exceeds the excited-state limit but not the ground-state limit.
        (0.01, 6.7e-5, True, True),
        (0.009, 6.7e-5, True, False),
        (0.01, 1e-12, True, False),
        (0.01, 2e-4, False, False),
    ],
    ids=["at-one-percent", "rare-level", "in-range", "charge-decoupled"],
)
def test_early_cavity_drive_uses_population_at_its_start(
    population, gain, coupled, exceeds, monkeypatch
):
    # Public settings cannot isolate the population threshold from Fock calibration.
    monkeypatch.setattr(
        runtime, "READOUT_LIMIT_FRACTIONS", {"R1": (1e-10, 1e-10), "R2": ()}
    )
    with closing(
        _source(
            _EarlyPopulationEngine(population),
            cavity="r1",
            narrow=True,
            coupled=coupled,
        )
    ) as source:
        base = template()
        terminal = replace(base.events[0], gain=np.zeros(2))
        # Both points start in ground and return there after this untriggered drive.
        early = replace(
            terminal,
            start_ticks=tick_array(np.full(2, 0.004)),
            duration_ticks=np.full(2, ticks(0.002)),
            frequency_mhz=_state_one_tone(source, "r1"),
            gain=np.full(2, gain),
            envelopes=(None,),
        )
        (messages,) = _acquire_warnings(source, replace(base, events=(early, terminal)))
    assert len(messages) == int(exceeds)
    if exceeds:
        assert "R1" in messages[0]
        assert "level joint-1" in messages[0]
        assert "n_max=" in messages[0]
        assert "joint-0 (" in messages[0]
        assert "joint-1 (1%)" in messages[0]


def test_applicability_warnings_do_not_depend_on_telemetry(tmp_path):
    document = settings().model_dump(mode="json")
    document["readout"]["drive"]["input_per_gain"] = 40_000.0
    config = parse_ftf(document)
    outcomes = []
    for enabled in (True, False):
        with closing(
            ftf(
                config.with_telemetry(enabled=enabled, directory=tmp_path),
                soccfg=profile_soccfg("ftf"),
                time_scale=0,
            )
        ) as env:
            program = compile_modules(
                env.soccfg,
                modules=[
                    PulseCfg(
                        ch=0,
                        nqz=1,
                        freq=6000.0,
                        gain=0.5,
                        waveform=ConstWaveformCfg(length=0.02),
                    ).build("early"),
                    PulseReadoutCfg(
                        gen_ch=0,
                        ro_ch=0,
                        nqz=1,
                        freq=6000.0,
                        gain=0.1,
                        pre_delay=0.01,
                        trig_offset=0.02,
                        waveform=ConstWaveformCfg(length=0.04),
                        ro_length=0.04,
                    ).build("ro"),
                ],
                reps=2,
            )
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter("always", UserWarning)
                iq = program.acquire(env.soc, progress=False, rounds=1)
        outcomes.append(
            (np.asarray(iq).tobytes(), [str(item.message) for item in captured])
        )
    (measured, reported), (plain, unlogged) = outcomes
    assert plain == measured
    assert unlogged == reported
    assert any("readout photons exceed" in message for message in reported)
    assert any("reverses energy ordering" in message for message in reported)
