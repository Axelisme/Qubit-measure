"""Photon tables kept across acquires by every simulated environment.

Evolution is replaced by prescribed densities; tables and ADC sampling stay real.
"""

from collections.abc import Callable, Generator
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from zcu_tools.cfg_model import MuxReadoutTone
from zcu_tools.program.v2.modules import Module
from zcu_tools.program.v2.modules.readout import MuxReadoutCfg, PulseReadoutCfg
from zcu_tools.program.v2.modules.waveform import ConstWaveformCfg
from zcu_tools.program.v2.simulation import IntegratedRound
from zcu_tools.program.v2.simulation.compiled import build_compiled_request
from zcu_tools.simulate import photon_transitions
from zcu_tools.simulate.adc import ReadoutPulse
from zcu_tools.simulate.boundary import RoundRequest
from zcu_tools.simulate.numeric_cache import NumericCache
from zcu_tools.simulators.environment import SimulationEnvironment
from zcu_tools.simulators.ftf.config import parse_ftf
from zcu_tools.simulators.ftf.environment import FTFAcquisitionOptions, FTFSource, ftf
from zcu_tools.simulators.single_fluxonium.config import parse_single_fluxonium
from zcu_tools.simulators.single_fluxonium.environment import (
    SingleFluxoniumRuntimeOptions,
    SingleFluxoniumSource,
    single_fluxonium,
)
from zcu_tools.simulators.six_fluxonium.config import parse_six_fluxonium
from zcu_tools.simulators.six_fluxonium.environment import six_fluxonium
from zcu_tools.simulators.six_fluxonium.environment.runtime import SixFluxoniumSource

from tests.program._profiles import profile_soccfg
from tests.program._timeline import compile_modules
from tests.simulators._engine import EngineDouble
from tests.simulators._sources import six_engines as six_engines
from tests.simulators.ftf.config._data import ftf_document
from tests.simulators.single_fluxonium.environment._inputs import (
    settings as single_settings,
)
from tests.simulators.six_fluxonium.config._data import six_document

pytestmark = pytest.mark.sim


@dataclass(frozen=True)
class Reader:
    """Draw seeded shots of one bright readout from a source."""

    env: SimulationEnvironment
    source: FTFSource | SingleFluxoniumSource | SixFluxoniumSource
    readout: Callable[[float], Module]
    channels: tuple[int, ...] = (0,)

    @property
    def caches(self):
        """Preparation caches of the lit cavities."""
        if isinstance(self.source, SixFluxoniumSource):
            return tuple(
                self.source.sources[channel].preparation_cache
                for channel in self.channels
            )
        return (self.source.preparation_cache,)

    def draw(self, gain: float = 0.1, *, dc_shift: float = 0.0) -> dict[int, bytes]:
        """Return one round's shots by ADC. Equal arguments draw the same stream."""
        program = compile_modules(
            self.env.soccfg, [self.readout(gain)], reps=3, relax_delay=0
        )
        acquire = build_compiled_request(
            program,
            "integrated",
            self.env.soc.binding,
            0,
            routes=tuple((0, channel) for channel in self.channels),
        )
        startup = self.source.snapshot()
        shifted = tuple((name, value + dc_shift) for name, value in startup.values)
        result = self.source.execute(
            RoundRequest(acquire, replace(startup, values=shifted), 0)
        )
        if not isinstance(result, IntegratedRound):
            raise AssertionError("an integrated request must return integrated shots")
        shots = result.raw.materialize(acquire.reps, acquire.avg_level)
        return {channel: raw.tobytes() for channel, raw in shots.items()}


def _pulse(freq_mhz: float) -> Callable[[float], Module]:
    def build(gain: float) -> Module:
        return PulseReadoutCfg(
            gen_ch=0,
            ro_ch=0,
            nqz=1,
            freq=freq_mhz,
            gain=gain,
            waveform=ConstWaveformCfg(length=0.064),
            ro_length=0.026,
        ).build("readout")

    return build


def _mux(gain: float) -> Module:
    return MuxReadoutCfg(
        gen_ch=0,
        nqz=1,
        mixer_freq=6900,
        length=0.064,
        ro_length=0.026,
        tones=[
            MuxReadoutTone(ro_ch=ch, freq=6800 + 125 * ch, gain=gain) for ch in (0, 1)
        ],
    ).build("readout")


def _ftf_reader(truth_log: Path, *, drift: bool) -> Reader:
    document = ftf_document()
    chip, readout = document["chip"], document["readout"]
    assert isinstance(chip, dict) and isinstance(readout, dict)
    for loop in ("f1", "coupler", "f2"):
        chip[loop]["q_cap"] = 1e3
    readout["drive"]["input_per_gain"] = 60.0
    if drift:
        # Zero spread keeps the losses fixed, so only the policy differs.
        document["drift"] = {"f1": {"q_cap": {"sigma": 0.0, "tau_s": 10.0}}}
    settings = parse_ftf(document).with_telemetry(enabled=False)
    options = FTFAcquisitionOptions(truth_log=truth_log)
    soccfg = profile_soccfg("ftf")
    env = ftf(settings, soccfg=soccfg, acquisition=options)
    source = FTFSource(
        settings,
        env.devices,
        soccfg=soccfg,
        engine=EngineDouble(),
        acquisition=options,
    )
    return Reader(env, source, _pulse(6000))


def _single_reader(offset_phi0: float) -> Reader:
    values = single_settings().model_dump(mode="json")
    values["dc_bias"]["offset_phi0"] = offset_phi0
    values["chip"]["qubit"]["q_cap"] = 1e4
    values["readout"]["resonator"]["charge_coefficient_ghz"] = 0.05
    values["numerics"]["telemetry"] = {"enabled": False}
    settings = parse_single_fluxonium(values)
    env = single_fluxonium(settings, soccfg=profile_soccfg("single_fluxonium"))
    source = SingleFluxoniumSource(
        settings,
        env.devices,
        runtime=SingleFluxoniumRuntimeOptions(engine=EngineDouble()),
    )
    return Reader(env, source, _pulse(7000))


def _six_reader() -> Reader:
    document = six_document()
    for qubit in document["qubits"].values():
        qubit["chip"]["qubit"]["q_cap"] = 1e4
        qubit["readout"]["resonator"]["charge_coefficient_ghz"] = 0.05
    settings = parse_six_fluxonium(document)
    env = six_fluxonium(settings, soccfg=profile_soccfg("six_fluxonium"))
    return Reader(env, SixFluxoniumSource(settings, env.devices), _mux, (0, 1))


@pytest.fixture(params=["ftf", "drifting ftf", "half flux", "integer flux", "six"])
def reader(
    request, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, six_engines
) -> Generator[Reader]:
    monkeypatch.setenv("ZCU_TOOLS_CACHE_DIR", str(tmp_path))
    truth_log = tmp_path / "truth.jsonl"
    built = {
        "ftf": lambda: _ftf_reader(truth_log, drift=False),
        "drifting ftf": lambda: _ftf_reader(truth_log, drift=True),
        "half flux": lambda: _single_reader(0.5),
        "integer flux": lambda: _single_reader(0.0),
        "six": _six_reader,
    }[request.param]()
    with closing(built.env), closing(built.source):
        yield built


@pytest.fixture
def sidebands(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Count the sideband rates of each growth; equal shots cannot show reuse."""
    evaluated: list[int] = []
    spectrum = photon_transitions.bath_spectrum

    def record(gaps: NDArray[np.float64], temperature: float, channel):
        evaluated.append(gaps.size)
        return spectrum(gaps, temperature, channel)

    monkeypatch.setattr(photon_transitions, "bath_spectrum", record)
    return evaluated


def test_later_acquires_build_rows_only_for_new_dc_points(
    reader: Reader, sidebands: list[int]
) -> None:
    def builds(gain: float, dc_shift: float = 0.0) -> bool:
        sidebands.clear()
        reader.draw(gain, dc_shift=dc_shift)
        return bool(sidebands)

    assert builds(0.1)
    assert not builds(0.09)
    assert builds(0.1, 0.05)
    assert not builds(0.08)
    assert not builds(0.09, 0.05)
    # A brighter pulse needs more rows, and only then does the table grow.
    assert builds(0.2)
    assert not builds(0.19)


def test_byte_budget_never_changes_a_shot(reader: Reader) -> None:
    expected = reader.draw()
    assert all(cache.photon_tables.resident_bytes > 0 for cache in reader.caches)
    for cache in reader.caches:
        cache.clear()
    assert reader.draw() == expected
    for cache in reader.caches:
        # Leave no room for the last photon table.
        cache.max_bytes = cache.resident_bytes + cache.photon_tables.resident_bytes - 1
        cache.clear()
    assert reader.draw() == expected
    for cache in reader.caches:
        used = cache.resident_bytes + cache.photon_tables.resident_bytes
        assert 0 < used <= cache.max_bytes
        cache.max_bytes = 0
    assert reader.draw() == expected
    assert all(cache.photon_tables.resident_bytes == 0 for cache in reader.caches)


def test_photon_tables_take_space_before_adc_tables(
    reader: Reader, monkeypatch: pytest.MonkeyPatch
) -> None:
    pulses: list[ReadoutPulse] = []
    incident = ReadoutPulse.incident

    def record(pulse: ReadoutPulse, time_ns: float, reference_frequency_ghz: float):
        pulses.append(pulse)
        return incident(pulse, time_ns, reference_frequency_ghz)

    # Equal shots cannot show which tables were rebuilt.
    monkeypatch.setattr(ReadoutPulse, "incident", record)
    expected = reader.draw()
    pulses.clear()
    assert reader.draw() == expected
    assert not pulses

    retained = [cache.photon_tables.resident_bytes for cache in reader.caches]
    for cache, photon_bytes in zip(reader.caches, retained, strict=True):
        # Room for the preparation and photon tables, but for no ADC table.
        cache.max_bytes = cache.resident_bytes + photon_bytes
    assert reader.draw() == expected
    assert pulses
    assert [cache.photon_tables.resident_bytes for cache in reader.caches] == retained


def test_close_releases_every_table(reader: Reader) -> None:
    reader.draw()
    reader.source.close()
    for cache in reader.caches:
        assert cache.resident_bytes == cache.photon_tables.resident_bytes == 0


def test_only_ftf_with_fixed_losses_uses_the_disk(
    reader: Reader, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    reads: list[bytes] = []
    writes: list[bytes] = []
    # Shots are the same with and without a disk, so watch the storage itself.
    monkeypatch.setattr(NumericCache, "get", lambda _, key: reads.append(key))
    monkeypatch.setattr(NumericCache, "put", lambda _, key, payload: writes.append(key))
    reader.draw()
    if request.node.callspec.params["reader"] == "ftf":
        # Each lit table looks once, then publishes once at the end.
        assert reads and writes == reads
        assert len(set(reads)) == len(reads)
    else:
        assert not reads and not writes
