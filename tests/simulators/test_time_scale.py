"""Every physical environment's builder can replace the pacing in its settings."""

import time
from collections.abc import Callable
from contextlib import closing

import numpy as np
import pytest
from zcu_tools.program.v2.modules.readout import PulseReadoutCfg
from zcu_tools.program.v2.modules.waveform import ConstWaveformCfg
from zcu_tools.simulators.environment import SimulationEnvironment
from zcu_tools.simulators.ftf.config import parse_ftf
from zcu_tools.simulators.ftf.environment import FTFAcquisitionOptions
from zcu_tools.simulators.single_fluxonium.config import parse_single_fluxonium
from zcu_tools.simulators.six_fluxonium.config import parse_six_fluxonium
from zcu_tools.simulators.six_fluxonium.environment import six_fluxonium
from zcu_tools.utils.clock import ExperimentClock

from tests.program._profiles import profile_soccfg
from tests.program._timeline import compile_modules
from tests.simulators._sources import ftf_environment, single_environment
from tests.simulators._sources import six_engines as six_engines
from tests.simulators.ftf.config._data import ftf_document
from tests.simulators.single_fluxonium.environment._inputs import (
    settings as single_settings,
)
from tests.simulators.six_fluxonium.config._data import six_document

pytestmark = pytest.mark.sim


def _ftf(clock: ExperimentClock, **options) -> SimulationEnvironment:
    return ftf_environment(
        parse_ftf(ftf_document()).with_telemetry(enabled=False),
        soccfg=profile_soccfg("ftf"),
        acquisition=FTFAcquisitionOptions(clock=clock),
        **options,
    )


def _single(clock: ExperimentClock, **options) -> SimulationEnvironment:
    document = single_settings().model_dump(mode="json")
    document["numerics"]["time_scale"] = 1.0
    return single_environment(
        parse_single_fluxonium(document),
        soccfg=profile_soccfg("single_fluxonium"),
        clock=clock,
        **options,
    )


def _six(clock: ExperimentClock, **options) -> SimulationEnvironment:
    document = parse_six_fluxonium(six_document()).model_dump(mode="json")
    document["numerics"]["telemetry"] = {"enabled": False}
    # The other five ask for no pacing; the largest value paces the round.
    document["qubits"]["Q4"]["numerics"]["time_scale"] = 1.0
    return six_fluxonium(
        parse_six_fluxonium(document),
        soccfg=profile_soccfg("six_fluxonium"),
        clock=clock,
        **options,
    )


Builder = Callable[..., SimulationEnvironment]


@pytest.fixture(params=[_ftf, _single, _six], ids=["ftf", "single", "six"])
def build(request: pytest.FixtureRequest, six_engines) -> Builder:
    """Build an environment whose settings pace rounds at physical speed."""
    return request.param


def test_builder_time_scale_replaces_the_settings_and_keeps_results(
    build: Builder, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = [0.0]
    waits: list[float] = []

    def sleep(duration: float) -> None:
        waits.append(duration)
        now[0] += duration

    # The clock is injected below, but the binding offers no way to replace its sleep.
    monkeypatch.setattr(time, "sleep", sleep)
    gen_ch, ro_ch = (13, 6) if build is _six else (0, 0)
    readout = PulseReadoutCfg(
        gen_ch=gen_ch,
        ro_ch=ro_ch,
        nqz=1,
        freq=6000 if build is _ftf else 7000,
        gain=0.1,
        waveform=ConstWaveformCfg(length=0.04),
        ro_length=0.026,
    )

    def acquire(**options) -> tuple[float, bytes]:
        waits.clear()
        clock = ExperimentClock(monotonic=lambda: now[0])
        with closing(build(clock, **options)) as env:
            program = compile_modules(env.soccfg, [readout.build("ro")], reps=2)
            result = program.acquire(env.soc, progress=False)
        return sum(waits), np.asarray(result).tobytes()

    physical, expected = acquire()
    assert physical > 0
    for scale in (0, 0.5, 2.0):
        waited = pytest.approx(scale * physical, abs=1e-12)
        assert acquire(time_scale=scale) == (waited, expected)
    assert acquire(time_scale=None) == (pytest.approx(physical), expected)


@pytest.mark.parametrize("scale", [-1.0, float("nan"), float("inf")])
def test_builder_rejects_an_invalid_time_scale(build: Builder, scale: float) -> None:
    with pytest.raises(ValueError, match="time_scale"):
        build(ExperimentClock(), time_scale=scale)
