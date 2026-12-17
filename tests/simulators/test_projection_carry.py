"""Standalone and routed acquires preserve the same shot across readouts."""

from contextlib import closing
from dataclasses import replace
from typing import Literal

import numpy as np
import pytest
from zcu_tools.program.v2.modules.delay import SoftDelay
from zcu_tools.program.v2.modules.readout import PulseReadoutCfg
from zcu_tools.program.v2.modules.waveform import ConstWaveformCfg
from zcu_tools.simulate.evolution import ModelSource
from zcu_tools.simulate.fluxonium import SingleFluxoniumModel
from zcu_tools.simulators.single_fluxonium.config import parse_single_fluxonium
from zcu_tools.simulators.single_fluxonium.environment import runtime
from zcu_tools.simulators.six_fluxonium.config import parse_six_fluxonium
from zcu_tools.simulators.six_fluxonium.environment import six_fluxonium

from tests.program._profiles import profile_soccfg
from tests.program._timeline import compile_modules
from tests.simulators._sources import single_environment
from tests.simulators._sources import six_engines as six_engines
from tests.simulators.single_fluxonium.environment._inputs import settings
from tests.simulators.six_fluxonium.config._data import six_document

pytestmark = pytest.mark.sim


@pytest.fixture
def absorbing_readout(monkeypatch):
    build_source = SingleFluxoniumModel.model_source
    build_readout = runtime.readout_model

    def one_way_bath(model, *args, **kwargs):
        rates = np.array([[0.0, 0.0], [0.012, 0.0]])
        with closing(build_source(model, *args, **kwargs)) as source:
            dc = replace(
                source.model((0,)),
                rates_per_ns=rates,
                collapse_operators=(),
                coherence_groups=(),
            )
            return ModelSource(
                source.initial_density, lambda level: dc, history=kwargs["history"]
            )

    def resolved_cavity_tags(config, model, source):
        readout = build_readout(config, model, source)
        frequencies = readout.reference_frequency_ghz + np.array([[0.0], [0.057]])
        return replace(readout, frequencies_ghz=frequencies)

    # Settings cannot prescribe a one-way bath and known noiseless cavity tags.
    monkeypatch.setattr(SingleFluxoniumModel, "model_source", one_way_bath)
    monkeypatch.setattr(runtime, "readout_model", resolved_cavity_tags)


def readout_environment(
    preset: Literal["single_fluxonium", "integer_fluxonium", "six_fluxonium"],
):
    if preset == "six_fluxonium":
        document = six_document()
        for qubit in document["qubits"].values():
            qubit["numerics"]["truncation"] = {"native_cutoff": 12, "levels": 2}
            qubit["readout"]["adc"]["gain"] = 1e6
        config = parse_six_fluxonium(document)
        return (
            six_fluxonium(config, soccfg=profile_soccfg(preset)),
            config.pulse_gen_ch,
            config.pulse_ro_ch,
            6800,
        )
    values = settings().model_dump(mode="json")
    values["numerics"]["truncation"]["levels"] = 2
    values["numerics"]["time_scale"] = 0
    values["readout"]["adc"]["gain"] = 1e6
    return (
        single_environment(
            parse_single_fluxonium(values),
            soccfg=profile_soccfg("single_fluxonium"),
            readout_preset=preset,
        ),
        0,
        0,
        7000,
    )


@pytest.mark.parametrize(
    "preset", ["single_fluxonium", "integer_fluxonium", "six_fluxonium"]
)
@pytest.mark.usefixtures("absorbing_readout", "six_engines")
def test_acquire_carries_first_read_jumps_into_next_read(preset):
    env, gen, ro, freq = readout_environment(preset)
    reps = 1024
    readout = PulseReadoutCfg(
        gen_ch=gen,
        ro_ch=ro,
        nqz=1,
        freq=freq,
        gain=0.1,
        waveform=ConstWaveformCfg(length=0.044),
        ro_length=0.032,
        trig_offset=0.002,
    )
    with closing(env):
        program = compile_modules(
            env.soccfg,
            modules=(
                readout.build("first"),
                SoftDelay("interval", 0.064),
                readout.build("second"),
            ),
            reps=reps,
            initial_delay=0,
            relax_delay=0,
        )
        program.acquire(env.soc, progress=False)
        raw = program.get_raw()
        assert raw is not None
        first, second = np.asarray(raw[0]).reshape(reps, 2, 2).transpose(1, 0, 2)

    # With pure g initially, the no-jump signal is the modal first I/Q.
    # A different first I/Q implies a jump to the absorbing state e.
    centers, counts = np.unique(first, axis=0, return_counts=True)
    stayed = np.all(first == centers[np.argmax(counts)], axis=1)
    assert 0.5 < stayed.mean() < 0.9
    centers, counts = np.unique(second[~stayed], axis=0, return_counts=True)
    excited = centers[np.argmax(counts)]
    # Those shots already in e must yield the same noiseless terminal I/Q.
    assert counts.max() == np.count_nonzero(~stayed)
    # Many shots still in g in the first read do not reach e by the second read.
    assert np.mean(np.all(second[stayed] == excited, axis=1)) < 0.6
