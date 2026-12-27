"""Acquire telemetry through tiny public program/Engine/ADC seams."""

import json
from collections.abc import Generator
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from numpy.typing import NDArray
from zcu_tools.device import DeviceManager, FakeDevice
from zcu_tools.experiment.scope import Scope
from zcu_tools.experiment.v2.runtime import Schedule, run_acquire_shots
from zcu_tools.program import acquisition as program_acquisition
from zcu_tools.program.v2.modules import Module
from zcu_tools.program.v2.modules.delay import SoftDelay
from zcu_tools.program.v2.modules.pulse import PulseCfg
from zcu_tools.program.v2.modules.readout import PulseReadoutCfg
from zcu_tools.program.v2.modules.waveform import ConstWaveformCfg
from zcu_tools.program.v2.simulation import AcquireOutcome, IntegratedRound
from zcu_tools.simulate import photon_transitions
from zcu_tools.simulate.boundary import RoundRequest
from zcu_tools.simulate.fluxonium import SingleFluxoniumModel
from zcu_tools.simulate.photon_transitions import PhotonTable
from zcu_tools.simulators.environment import SimulationEnvironment
from zcu_tools.simulators.single_fluxonium.config import parse_single_fluxonium
from zcu_tools.simulators.single_fluxonium.environment import (
    acquire as acquisition,
)
from zcu_tools.simulators.single_fluxonium.environment import (
    projection,
    readout,
    runtime,
    single_fluxonium,
)

from tests.program._profiles import profile_soccfg
from tests.program._timeline import compile_modules
from tests.simulators._controls import interval_drive
from tests.simulators._telemetry import TelemetryEngine, WorkClock
from tests.simulators.single_fluxonium.environment._inputs import settings

pytestmark = pytest.mark.sim


@pytest.fixture
def work_clock(monkeypatch):
    clock = WorkClock()
    # The environment clock controls physical pacing, not telemetry wall clocks.
    # No public telemetry timer injection exists; numeric observers keep real ADC work.
    for module in (runtime, projection, acquisition):
        monkeypatch.setattr(module, "monotonic", lambda: clock.now)
    monkeypatch.setattr(
        readout, "prepare_readout", clock.observe(readout.prepare_readout, 3.0)
    )
    for name in ("round_statistics", "sample_traces"):
        monkeypatch.setattr(
            acquisition, name, clock.observe(getattr(acquisition, name), 5.0)
        )
    # Charge both parts of a physical model where the environment obtains them.
    monkeypatch.setattr(
        runtime, "build_structure", clock.observe(runtime.build_structure, 13.0)
    )
    monkeypatch.setattr(
        SingleFluxoniumModel,
        "model_source",
        clock.observe(SingleFluxoniumModel.model_source, 17.0),
    )
    # Charge MIST at its numeric owners, however the environment obtains a table.
    monkeypatch.setattr(
        SingleFluxoniumModel,
        "photon_model",
        clock.observe(SingleFluxoniumModel.photon_model, 1.0),
    )
    monkeypatch.setattr(
        photon_transitions,
        "bath_spectrum",
        clock.observe(photon_transitions.bath_spectrum, 7.0, label="photon_table"),
    )
    monkeypatch.setattr(
        PhotonTable,
        "transfer",
        clock.observe(PhotonTable.transfer, 11.0, label="photon_lookup"),
    )
    monkeypatch.setattr(
        TelemetryEngine,
        "route",
        clock.observe(TelemetryEngine.route, 2.0, label="evolve"),
    )
    # The environment builder has no Engine injection; Source's public injection
    # is below this program/acquire seam. Replace only its constructor collaborator.
    monkeypatch.setattr(runtime, "Engine", TelemetryEngine)
    return clock


@pytest.fixture
def telemetry_settings(tmp_path: Path):
    values = settings().model_dump(mode="json")
    values["numerics"].update(
        truncation={"native_cutoff": 6, "levels": 2},
        time_scale=0,
        projection_prune_floor=0,
        telemetry={"directory": str(tmp_path)},
    )
    # Without coupling no read builds photon table rows.
    values["readout"]["resonator"]["charge_coefficient_ghz"] = 0.05
    return parse_single_fluxonium(values)


@pytest.fixture
def telemetry_environment(
    request: pytest.FixtureRequest, telemetry_settings, work_clock
) -> Generator[SimulationEnvironment]:
    """Single by default; parametrize indirectly with a readout preset."""
    env = single_fluxonium(
        telemetry_settings,
        soccfg=profile_soccfg("single_fluxonium"),
        readout_preset=getattr(request, "param", "single_fluxonium"),
    )
    try:
        yield env
    finally:
        env.close()


@pytest.mark.parametrize("complete", [False, True])
def test_finish_projects_original_binding_outcome(
    tmp_path, telemetry_settings, complete
):
    devices = DeviceManager()
    source = runtime.SingleFluxoniumSource(telemetry_settings, devices)
    try:
        outcome = AcquireOutcome((), 7.0, 2.0, complete, "fixture-acquire")
        source.finish_acquire(outcome)
        (record,) = [
            json.loads(line)
            for path in tmp_path.glob("routing-*.jsonl")
            for line in path.read_text().splitlines()
        ]
        assert record["wall_s"] == 7.0
        assert record["compile_wall_s"] == 2.0
        assert record["complete"] is complete
        assert (
            record["model_wall_s"]
            == record["evolve_wall_s"]
            == record["readout_wall_s"]
            == (0.0 if complete else None)
        )
    finally:
        source.close()
        devices.close_all_devices()


@pytest.mark.parametrize("mode", ["integrated", "decimated"])
@pytest.mark.parametrize("projective", [False, True], ids=["direct", "projective"])
def test_acquire_writes_one_layered_record(
    tmp_path: Path,
    projective: bool,
    mode: str,
    telemetry_environment: SimulationEnvironment,
    work_clock,
):
    env = telemetry_environment
    readout = PulseReadoutCfg(
        gen_ch=0,
        ro_ch=0,
        nqz=1,
        freq=7000,
        gain=0.1,
        waveform=ConstWaveformCfg(length=0.008),
        ro_length=0.008,
    )
    drive = PulseCfg(
        ch=1,
        nqz=1,
        freq=1000,
        gain=0.01,
        waveform=ConstWaveformCfg(length=0.008),
    )
    modules: list[Module] = [drive.build("mw"), readout.build("ro")]
    if projective:
        modules.extend(
            [
                drive.build("interval"),
                SoftDelay("wait", 0.016),
                readout.build("terminal"),
            ]
        )
    program = compile_modules(
        env.soccfg, modules=modules, reps=2, initial_delay=0, relax_delay=0
    )
    with patch.object(
        TelemetryEngine, "route", autospec=True, side_effect=TelemetryEngine.route
    ) as evolve:
        acquire = program.acquire_decimated if mode == "decimated" else program.acquire
        assert acquire(env.soc, progress=False) is not None
        assert all(call.kwargs["telemetry"] is True for call in evolve.call_args_list)
    records = [
        json.loads(line)
        for path in tmp_path.glob("routing-*.jsonl")
        for line in path.read_text().splitlines()
    ]
    assert len(records) == 1
    record = records[0]
    assert record["complete"] is True
    assert record["points"] == record["rounds"] == 1
    assert record["extras"] == {}
    # The scene must do every kind of readout work, or a lost stage goes unnoticed.
    assert work_clock.calls.keys() >= {
        "photon_model",
        "photon_table",
        "photon_lookup",
        "prepare_readout",
        "sample_traces" if mode == "decimated" else "round_statistics",
    }
    if projective:
        assert evolve.call_count > 1
    # Every charged second belongs to one stage, however many calls spent it.
    assert record["model_wall_s"] == 30.0
    assert record["evolve_wall_s"] == 2.0 * evolve.call_count
    assert (
        record["readout_wall_s"]
        == work_clock.now - record["model_wall_s"] - record["evolve_wall_s"]
    )
    assert record["families"]["fixture"]["rows"] == evolve.call_count


@pytest.fixture
def telemetry_program(telemetry_environment: SimulationEnvironment):
    readout = PulseReadoutCfg(
        gen_ch=0,
        ro_ch=0,
        nqz=1,
        freq=7000,
        gain=0.1,
        waveform=ConstWaveformCfg(length=0.008),
        ro_length=0.004,
    )
    return compile_modules(
        telemetry_environment.soccfg, modules=[readout.build("ro")], reps=2
    )


@pytest.mark.parametrize(
    "telemetry_environment", ["single_fluxonium", "integer_fluxonium"], indirect=True
)
def test_model_seconds_count_builds_and_not_reuse(
    tmp_path: Path,
    telemetry_environment: SimulationEnvironment,
    telemetry_program,
    telemetry_settings,
    work_clock,
):
    env = telemetry_environment
    for _ in range(2):
        telemetry_program.acquire(env.soc, progress=False)
    bias = env.devices.get_device(telemetry_settings.dc_bias.source.name)
    assert isinstance(bias, FakeDevice)
    bias.set_value(telemetry_settings.dc_bias.source.initial + 1e-6)
    telemetry_program.acquire(env.soc, progress=False)
    seconds = [record["model_wall_s"] for record in _routing_records(tmp_path)]
    assert seconds == [30.0, 0.0, 30.0]


@pytest.mark.parametrize(
    ("failure", "seconds"), [("build_structure", 13.0), ("model_source", 30.0)]
)
def test_failed_model_build_keeps_its_elapsed_seconds(
    tmp_path: Path,
    telemetry_environment: SimulationEnvironment,
    telemetry_program,
    work_clock,
    failure: str,
    seconds: float,
):
    work_clock.fail = failure
    with pytest.raises(RuntimeError, match="synthetic numeric failure"):
        telemetry_program.acquire(telemetry_environment.soc, progress=False)
    (record,) = _routing_records(tmp_path)
    assert record["complete"] is False
    assert record["model_wall_s"] == seconds
    assert record["evolve_wall_s"] is record["readout_wall_s"] is None


@pytest.mark.parametrize("raw_path", ["projection", "round_hook"])
def test_acquire_records_raw_materialization_only_when_needed(
    tmp_path: Path,
    telemetry_environment: SimulationEnvironment,
    telemetry_program,
    raw_path: str,
):
    env = telemetry_environment
    program = telemetry_program

    def raw_hook(*_: object) -> None:
        assert program.get_raw() is not None

    if raw_path == "round_hook":
        program.acquire(env.soc, round_hook=raw_hook, progress=False, rounds=2)
    else:
        program.acquire(env.soc, threshold=0.0, progress=False, rounds=2)
    program.acquire(env.soc, progress=False)

    raw, integrated = (
        json.loads(line)
        for path in tmp_path.glob("routing-*.jsonl")
        for line in path.read_text().splitlines()
    )
    assert raw["materialize_wall_s"] > 0.0
    assert integrated["materialize_wall_s"] == 0.0


def _routing_records(directory: Path):
    return [
        json.loads(line)
        for path in sorted(directory.glob("routing-*.jsonl"))
        for line in path.read_text().splitlines()
    ]


def test_schedule_attributes_deferred_raw_to_its_acquire(
    tmp_path: Path,
    telemetry_environment: SimulationEnvironment,
    telemetry_program,
):
    env = telemetry_environment
    program = telemetry_program
    program.acquire(env.soc, progress=False)
    with Schedule(scope=Scope("run")) as sched:
        shots = run_acquire_shots(sched, program, env.soc)
        assert shots is not None
        assert shots.shots[0].shape == (1, 2, 1, 2)
        program.get_raw()  # Reading the retained buffer must not publish again.

    first, last, supplement = _routing_records(tmp_path)
    assert first["materialize_wall_s"] == last["materialize_wall_s"] == 0.0
    assert last["complete"] is True
    assert supplement["event"] == "materialize"
    assert supplement["acquire_id"] == last["acquire_id"] != first["acquire_id"]
    assert supplement["materialize_wall_s"] > 0.0


def test_schedule_does_not_publish_materialization_when_raw_source_fails(
    tmp_path: Path,
    telemetry_environment: SimulationEnvironment,
    telemetry_program,
    monkeypatch: pytest.MonkeyPatch,
):
    soc = telemetry_environment.soc

    class FailingRaw:
        def materialize(
            self, reps: int, avg_level: int
        ) -> dict[int, NDArray[np.int64]]:
            raise RuntimeError("deferred raw source failed")

    execute = soc.binding.execute

    def execute_with_failed_raw(request: RoundRequest):
        result = execute(request)
        assert isinstance(result, IntegratedRound)
        return replace(result, raw=FailingRaw())

    # The physical environment builder exposes no raw source injection. Keep its
    # real round, Schedule and writer, and substitute only the returned raw source.
    monkeypatch.setattr(soc.binding, "execute", execute_with_failed_raw)
    with (
        Schedule(scope=Scope("run")) as sched,
        pytest.raises(RuntimeError, match="deferred raw source failed"),
    ):
        run_acquire_shots(sched, telemetry_program, soc)

    assert not any(
        row.get("event") == "materialize" for row in _routing_records(tmp_path)
    )


def test_schedule_does_not_publish_materialization_when_shot_result_construction_fails(
    tmp_path: Path,
    telemetry_environment: SimulationEnvironment,
    telemetry_program,
    monkeypatch: pytest.MonkeyPatch,
):
    def fail_result_construction(**_: object) -> None:
        raise MemoryError("shot result construction failed")

    # A valid simulated acquire offers no public way to fail allocation after
    # raw has been generated. Substitute only the final result construction.
    monkeypatch.setattr(program_acquisition, "ShotResult", fail_result_construction)
    with (
        Schedule(scope=Scope("run")) as sched,
        pytest.raises(MemoryError, match="shot result construction failed"),
    ):
        run_acquire_shots(sched, telemetry_program, telemetry_environment.soc)

    assert not any(
        row.get("event") == "materialize" for row in _routing_records(tmp_path)
    )


@pytest.mark.parametrize("seam", ["evolve", "continuation", "adc"])
def test_numeric_failure_still_writes_incomplete_record(
    tmp_path: Path,
    telemetry_environment: SimulationEnvironment,
    seam: str,
    work_clock,
):
    env = telemetry_environment
    readout = PulseReadoutCfg(
        gen_ch=0,
        ro_ch=0,
        nqz=1,
        freq=7000,
        gain=0.1,
        waveform=ConstWaveformCfg(length=0.008),
        ro_length=0.008,
    )
    modules: list[Module] = [readout.build("ro")]
    if seam == "continuation":
        modules.extend(
            [interval_drive(1), SoftDelay("wait", 0.016), readout.build("terminal")]
        )
    program = compile_modules(env.soccfg, modules=modules, reps=2)
    work_clock.fail = "round_statistics" if seam == "adc" else "evolve"
    work_clock.fail_on = 2 if seam == "continuation" else 1
    with pytest.raises(RuntimeError, match="synthetic numeric failure"):
        program.acquire(env.soc, progress=False)
    records = [
        json.loads(line)
        for path in tmp_path.glob("routing-*.jsonl")
        for line in path.read_text().splitlines()
    ]
    assert len(records) == 1
    record = records[0]
    assert record["complete"] is False
    assert record["rounds"] == 1
    assert record["evolve_wall_s"] == (4.0 if seam == "continuation" else 2.0)
    # Readout work done before the failure stays charged, even when evolution fails.
    assert record["model_wall_s"] == 30.0
    assert (
        record["readout_wall_s"]
        == work_clock.now - record["model_wall_s"] - record["evolve_wall_s"]
        > 0.0
    )
    assert record["materialize_wall_s"] is None
    assert record["families"].get("fixture", {}).get("rows", 0) == (
        0 if seam == "evolve" else 1
    )


def test_writer_failure_warns_once_without_changing_acquire(
    tmp_path: Path,
    telemetry_environment: SimulationEnvironment,
):
    env = telemetry_environment
    # Make the configured directory unusable without patching the writer.
    for path in tmp_path.iterdir():
        path.unlink()
    tmp_path.rmdir()
    tmp_path.write_text("not a directory")
    readout = PulseReadoutCfg(
        gen_ch=0,
        ro_ch=0,
        nqz=1,
        freq=7000,
        gain=0.1,
        waveform=ConstWaveformCfg(length=0.008),
        ro_length=0.004,
    )
    program = compile_modules(env.soccfg, modules=[readout.build("ro")], reps=2)
    with pytest.warns(
        RuntimeWarning, match="routing telemetry could not be written"
    ) as warnings:
        assert program.acquire(env.soc, progress=False) is not None
        assert program.acquire(env.soc, progress=False) is not None
    # Cold dependency imports can also emit unrelated warnings during acquire.
    routing_warnings = [
        warning
        for warning in warnings
        if issubclass(warning.category, RuntimeWarning)
        and str(warning.message).startswith("routing telemetry could not be written")
    ]
    assert len(routing_warnings) == 1
