"""FTF reports the dispersive photon limit at the acquire boundary."""

import warnings
from dataclasses import replace

import numpy as np
import pytest
from zcu_tools.device import DeviceManager
from zcu_tools.program.v2.simulation import SimulationBinding, SimulationCallbacks
from zcu_tools.simulate.evolution import EvolutionResult, PathDiagnostics
from zcu_tools.simulators.ftf.environment import FTFSource, runtime

from tests.program._profiles import profile_soccfg
from tests.simulators._engine import EngineDouble
from tests.simulators.ftf.environment._templates import (
    request,
    settings,
    snapshot,
    template,
)

pytestmark = pytest.mark.sim


@pytest.mark.parametrize("cavity", ["R1", "R2"])
def test_terminal_readout_reports_each_cavity_once(cavity, monkeypatch):
    monkeypatch.setattr(runtime, "READOUT_LIMIT_COEFFICIENT", 1e-10, raising=False)
    config = settings().with_telemetry(enabled=False)
    other = "r2" if cavity == "R1" else "r1"
    pair = config.readout.resonators
    disconnected = getattr(pair, other)
    disconnected = disconnected.model_copy(
        update={
            "charge_coefficients_ghz": disconnected.charge_coefficients_ghz.model_copy(
                update=dict.fromkeys(("f1", "coupler", "f2"), 0.0)
            )
        }
    )
    readout = config.readout.model_copy(
        update={"resonators": pair.model_copy(update={other: disconnected})}
    )
    state = np.array([[[0.0, 0.0], [0.0, 1.0]]] * 2, dtype=complex)
    engine = EngineDouble(
        result=EvolutionResult(np.arange(2), state, PathDiagnostics())
    )
    source = FTFSource(
        config.model_copy(update={"readout": readout}),
        DeviceManager(),
        soccfg=profile_soccfg("ftf"),
        engine=engine,
    )
    binding = SimulationBinding(
        snapshot,
        source.execute,
        backend_version="ftf-photon-limit-test",
        callbacks=SimulationCallbacks(
            on_begin=source.begin_acquire, on_end=source.finish_acquire
        ),
    )
    try:
        base = template()
        frequencies = source.model_facts(snapshot()).readout.frequencies_ghz
        frequency_mhz = 1000 * frequencies[1, 0 if cavity == "R1" else 1]
        terminal = replace(base.events[0], frequency_mhz=np.full(2, frequency_mhz))
        driven = replace(base, events=(terminal,))
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always", UserWarning)
            with binding.acquire() as sequence:
                inputs = replace(request(templates=(driven,)), sequence=sequence)
                for index in range(2):
                    binding.sample_round(inputs, index)
                    assert not captured, "diagnostics belong at acquire completion"
        assert len(captured) == 1
        assert captured[0].category is UserWarning
        message = str(captured[0].message)
        assert cavity in message
        assert "state 1" in message
        assert "n_max" in message
    finally:
        source.close()
