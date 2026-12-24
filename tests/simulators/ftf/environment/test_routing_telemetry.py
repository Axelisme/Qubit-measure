"""One bounded, best-effort routing record per admitted FTF acquisition."""

import json
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from zcu_tools.device import DeviceManager
from zcu_tools.program.v2.modules.readout import PulseReadoutCfg
from zcu_tools.program.v2.modules.waveform import ConstWaveformCfg
from zcu_tools.program.v2.simulation import (
    AcquireOutcome,
    SimulationBinding,
    SimulationCallbacks,
)
from zcu_tools.simulate import photon_transitions
from zcu_tools.simulate.adc import ConditionalReadout, PreparedStatistics
from zcu_tools.simulate.numeric_cache import NumericCache
from zcu_tools.simulators.ftf.config import parse_ftf
from zcu_tools.simulators.ftf.environment import FTFAcquisitionOptions, ftf, runtime
from zcu_tools.simulators.ftf.environment import template as environment_template
from zcu_tools.simulators.ftf.environment.runtime import FTFSource
from zcu_tools.simulators.ftf.physics import CavityDrive
from zcu_tools.simulators.telemetry import RoutingTelemetry

from tests.core._simulation import tick_array
from tests.program._profiles import profile_soccfg
from tests.program._timeline import compile_modules
from tests.simulators._telemetry import TelemetryEngine
from tests.simulators.ftf.environment._templates import (
    drift_settings,
    herald_template,
    request,
    settings,
    snapshot,
    template,
)


@pytest.fixture(autouse=True)
def non_evolving_builder(monkeypatch):
    # ftf() has no public Engine injection; direct FTFSource callers use engine=.
    # Replace only the builder's numerical collaborator, not environment logic.
    monkeypatch.setattr(runtime, "Engine", TelemetryEngine)


@pytest.fixture
def work_clock(monkeypatch):
    clock = SimpleNamespace(
        now=0.0, model=0.0, evolve=0.0, readout=0.0, fail=None, fail_on=1, calls={}
    )
    # No public telemetry clock injection exists. Only public numeric collaborators
    # advance synthetic time; ADC work and the environment stay unchanged.
    # Evolution uses prescribed densities, not a solver.
    monkeypatch.setattr(time, "monotonic", lambda: clock.now)

    def observe(method, stage, seconds, *, label=None):
        name = method.__name__ if label is None else label

        def run(*args, **kwargs):
            clock.calls[name] = clock.calls.get(name, 0) + 1
            try:
                result = method(*args, **kwargs)
                if clock.fail == name and clock.calls[name] == clock.fail_on:
                    raise RuntimeError("synthetic numeric failure")
                return result
            finally:
                clock.now += seconds
                setattr(clock, stage, getattr(clock, stage) + seconds)

        return run

    monkeypatch.setattr(
        environment_template,
        "model_source",
        observe(environment_template.model_source, "model", 17.0),
    )
    monkeypatch.setattr(
        TelemetryEngine,
        "route",
        observe(TelemetryEngine.route, "evolve", 2.0, label="evolve"),
    )
    monkeypatch.setattr(
        CavityDrive, "advance", observe(CavityDrive.advance, "readout", 3.0)
    )
    monkeypatch.setattr(
        ConditionalReadout,
        "responses",
        observe(ConditionalReadout.responses, "readout", 5.0),
    )
    monkeypatch.setattr(
        PreparedStatistics, "draw", observe(PreparedStatistics.draw, "readout", 7.0)
    )
    # There is no trace-sampler injection point; replace the environment's bound
    # public ADC function with a delegating observer, not its private logic.
    monkeypatch.setattr(
        runtime, "sample_traces", observe(runtime.sample_traces, "readout", 11.0)
    )
    # Photon tables have no injection point either. Charge their model, growth
    # and disk where the numeric owners do that work.
    for owner, name in (
        (environment_template, "photon_model"),
        (photon_transitions, "bath_spectrum"),
        (NumericCache, "get"),
        (NumericCache, "put"),
    ):
        monkeypatch.setattr(owner, name, observe(getattr(owner, name), "readout", 13.0))
    return clock


def bright_settings():
    """Use enough light and loss that every read needs its photon table."""
    document = settings().model_dump(mode="json")
    for loop in ("f1", "coupler", "f2"):
        document["chip"][loop]["q_cap"] = 1e3
    document["readout"]["drive"]["input_per_gain"] = 300.0
    return parse_ftf(document)


@pytest.fixture
def bound_source(tmp_path, monkeypatch):
    # Tables that another test saved would hide this one's growth.
    monkeypatch.setenv("ZCU_TOOLS_CACHE_DIR", str(tmp_path / "cache"))
    devices = DeviceManager()
    sources = []

    def build(*, readout=None):
        source = FTFSource(
            bright_settings(),
            devices,
            soccfg=profile_soccfg("ftf"),
            readout=readout,
            engine=TelemetryEngine(),
            telemetry=RoutingTelemetry(tmp_path),
        )
        sources.append(source)
        snapshots = iter((snapshot(0.2), snapshot(0.3), snapshot(0.3)))
        binding = SimulationBinding(
            lambda: next(snapshots),
            source.execute,
            backend_version="synthetic",
            callbacks=SimulationCallbacks(
                on_begin=source.begin_acquire, on_end=source.finish_acquire
            ),
        )
        return source, binding

    yield build
    for source in sources:
        source.close()
    devices.close_all_devices()


def routing_rows(directory):
    return [
        json.loads(line)
        for path in directory.glob("routing-*.jsonl")
        for line in path.read_text().splitlines()
    ]


def acquire_rounds(binding, acquire, rounds):
    with binding.acquire() as sequence:
        acquire = replace(acquire, sequence=sequence)
        for index in range(rounds):
            binding.sample_round(acquire, index)


@pytest.mark.sim
@pytest.mark.parametrize("path", ["direct", "cavity", "projective"])
@pytest.mark.parametrize("mode", ["integrated", "decimated"])
def test_layer_walls_sum_public_work_across_rounds_and_continuations(
    tmp_path, bound_source, work_clock, path, mode
):
    readout = None
    if path == "projective":
        plan, readout = herald_template(controlled=True)
        assert readout.mux is not None
        readout = replace(readout, mux=replace(readout.mux, input_per_gain=60.0))
    else:
        plan = template()
        if path == "cavity":
            earlier = replace(
                plan.events[0],
                start_ticks=tick_array(np.zeros(2)),
                duration_ticks=tick_array(np.full(2, 0.002)),
            )
            plan = replace(plan, events=(earlier, *plan.events))
    _, binding = bound_source(readout=readout)
    acquire_rounds(binding, request(mode, templates=(plan,)), 3)
    (record,) = routing_rows(tmp_path)
    assert record["rounds"] == 3
    assert record["complete"] is True
    assert record["compile_wall_s"] == 0.0
    assert record["materialize_wall_s"] == 0.0
    # Rounds one and two have different DC values; round three reuses the second model.
    assert record["model_wall_s"] == work_clock.model == 34.0
    assert record["evolve_wall_s"] == work_clock.evolve
    assert record["readout_wall_s"] == work_clock.readout
    assert record["wall_s"] == work_clock.now
    # The scene must do every kind of photon work, or a lost second goes unnoticed.
    assert work_clock.calls.keys() >= {"photon_model", "bath_spectrum", "get", "put"}
    with binding.acquire():
        pass
    _, empty = routing_rows(tmp_path)
    assert empty["complete"] is True
    assert empty["model_wall_s"] == 0.0
    assert empty["evolve_wall_s"] == 0.0
    assert empty["readout_wall_s"] == 0.0


@pytest.mark.sim
@pytest.mark.parametrize(
    ("failure", "mode"),
    [
        ("evolve", "integrated"),
        ("responses", "integrated"),
        ("draw", "integrated"),
        ("sample_traces", "decimated"),
    ],
)
@pytest.mark.parametrize("rounds", [1, 2])
def test_failed_numeric_stage_keeps_elapsed_work_and_writes_one_false_row(
    tmp_path, bound_source, work_clock, failure, mode, rounds
):
    _, binding = bound_source()
    work_clock.fail = failure
    work_clock.fail_on = rounds
    with pytest.raises(RuntimeError, match="synthetic numeric failure"):
        acquire_rounds(binding, request(mode), rounds)
    (record,) = routing_rows(tmp_path)
    assert record["complete"] is False
    assert record["rounds"] == rounds
    assert record["compile_wall_s"] is None
    assert record["materialize_wall_s"] is None
    assert record["evolve_wall_s"] == work_clock.evolve
    if failure == "evolve" and rounds == 1:
        assert record["readout_wall_s"] is None
    else:
        assert record["readout_wall_s"] == work_clock.readout


def test_failed_model_build_keeps_its_elapsed_seconds(
    tmp_path, bound_source, work_clock
):
    _, binding = bound_source()
    work_clock.fail = "model_source"
    with pytest.raises(RuntimeError, match="synthetic numeric failure"):
        acquire_rounds(binding, request(), 1)
    (record,) = routing_rows(tmp_path)
    assert record["complete"] is False
    assert record["model_wall_s"] == 17.0
    assert record["evolve_wall_s"] is record["readout_wall_s"] is None


def test_failed_acquire_retains_measured_zero(tmp_path, bound_source, work_clock):
    _, binding = bound_source()
    with (
        pytest.raises(RuntimeError, match="compile failed"),
        binding.acquire(),
        binding.compiling(),
    ):
        raise RuntimeError("compile failed")
    (record,) = routing_rows(tmp_path)
    assert record["complete"] is False
    assert record["compile_wall_s"] == 0.0
    assert record["evolve_wall_s"] is None
    assert record["materialize_wall_s"] is None


@pytest.mark.sim
@pytest.mark.parametrize("failure", ["advance", "evolve"])
def test_projective_continuation_failure_keeps_prior_and_failed_span_work(
    tmp_path, bound_source, work_clock, failure
):
    plan, readout = herald_template(controlled=True)
    _, binding = bound_source(readout=readout)
    work_clock.fail = failure
    work_clock.fail_on = 2
    with pytest.raises(RuntimeError, match="synthetic numeric failure"):
        acquire_rounds(binding, request(templates=(plan,)), 1)
    (record,) = routing_rows(tmp_path)
    assert record["complete"] is False
    assert record["evolve_wall_s"] == work_clock.evolve
    assert record["readout_wall_s"] == work_clock.readout


@pytest.mark.parametrize("complete", [False, True])
def test_finish_acquire_projects_binding_outcome_without_numeric_work(
    tmp_path, complete
):
    devices = DeviceManager()
    source = FTFSource(
        settings(),
        devices,
        soccfg=profile_soccfg("ftf"),
        telemetry=RoutingTelemetry(tmp_path),
    )
    try:
        source.finish_acquire(AcquireOutcome((), 7.0, 2.0, complete, "fixture-acquire"))
        files = list(tmp_path.glob("routing-*.jsonl"))
        assert len(files) == 1
        rows = [json.loads(line) for line in files[0].read_text().splitlines()]
        assert len(rows) == 1
        assert rows[0]["wall_s"] == 7.0
        assert rows[0]["compile_wall_s"] == 2.0
        assert rows[0]["complete"] is complete
        assert rows[0]["points"] == 0
        assert rows[0]["rounds"] == 0
        assert rows[0]["families"] == {}
        assert rows[0]["model_wall_s"] == (0.0 if complete else None)
        assert rows[0]["evolve_wall_s"] == (0.0 if complete else None)
        assert rows[0]["readout_wall_s"] == (0.0 if complete else None)
    finally:
        source.close()
        devices.close_all_devices()


@pytest.mark.sim
def test_acquire_writes_one_line_for_all_rounds_and_opt_out_is_bitwise(tmp_path: Path):
    directory = tmp_path / "enabled"
    observed = ftf(
        settings().with_telemetry(
            enabled=True, directory=directory, commit="fixture-commit", dirty=False
        ),
        soccfg=profile_soccfg("ftf"),
        time_scale=0,
    )
    plain_directory = tmp_path / "disabled"
    plain = ftf(
        settings().with_telemetry(enabled=False, directory=plain_directory),
        soccfg=profile_soccfg("ftf"),
        time_scale=0,
    )
    try:
        program = compile_modules(
            observed.soccfg,
            modules=[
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
                ).build("ro")
            ],
            reps=2,
        )
        expected = program.acquire(
            observed.soc,
            progress=False,
            rounds=3,
        )
        from zcu_tools.simulate.rebuild import RebuildTrace, current_trace

        outer = RebuildTrace()
        outer.batch = 17
        token = current_trace.set(outer)
        try:
            actual = program.acquire(plain.soc, progress=False, rounds=3)
            assert current_trace.get() is outer
            assert (outer.batch, outer.events) == (17, [])
        finally:
            current_trace.reset(token)
        assert np.asarray(expected).tobytes() == np.asarray(actual).tobytes()
        assert not plain_directory.exists()
        files = list(directory.glob("routing-*.jsonl"))
        assert len(files) == 1
        lines = files[0].read_text().splitlines()
        assert len(lines) == 1
        record = json.loads(lines[0])
        assert record["points"] == 1
        assert record["rounds"] == 3
        assert record["complete"] is True
        assert record["commit"] == "fixture-commit"
        assert record["dirty"] is False
        for stage in ("compile_wall_s", "evolve_wall_s", "readout_wall_s"):
            assert type(record[stage]) is float
            assert record[stage] >= 0.0
        assert type(record["wall_s"]) is float
        assert datetime.fromisoformat(record["timestamp"]).tzinfo is not None
        assert (
            "experiment" not in record
        )  # Numeric templates carry no program identifier.
        assert sum(f["rows"] for f in record["families"].values()) == 3
        assert sum(f["cache_hits"] for f in record["families"].values()) == 2
        assert record["estimated_cost_unit"] == "relative scheduling units"
        program.acquire(
            observed.soc,
            progress=False,
            rounds=3,
        )
        records = [json.loads(line) for line in files[0].read_text().splitlines()]
        assert len(records) == 2
        assert sum(f["cache_hits"] for f in records[1]["families"].values()) == 3
        assert sum(f["actual_cpu_s"] for f in records[1]["families"].values()) == 0.0
        assert records[1]["evolve_wall_s"] == 0.0
        assert records[1]["readout_wall_s"] >= 0.0
    finally:
        observed.devices.close_all_devices()
        plain.devices.close_all_devices()


@pytest.mark.sim
@pytest.mark.parametrize("drifting", [False, True])
def test_only_fixed_loss_acquires_share_adc_coupling(tmp_path: Path, drifting: bool):
    from zcu_tools.simulators.telemetry import TelemetrySettings

    base = drift_settings() if drifting else settings()
    policy = TelemetrySettings(directory=tmp_path, rebuild_trace=True)
    numeric = base.numerics.model_copy(update={"telemetry": policy})
    env = ftf(
        base.model_copy(update={"numerics": numeric}),
        soccfg=profile_soccfg("ftf"),
        time_scale=0,
        acquisition=FTFAcquisitionOptions(truth_log=tmp_path / "truth.jsonl"),
    )
    try:
        readout = PulseReadoutCfg(
            gen_ch=0,
            ro_ch=0,
            nqz=1,
            freq=6000.0,
            gain=0.1,
            pre_delay=0.01,
            trig_offset=0.02,
            waveform=ConstWaveformCfg(length=0.04),
            ro_length=0.04,
        )
        program = compile_modules(
            env.soccfg, modules=[readout.build("herald"), readout.build("ro")], reps=2
        )
        for _ in range(2):
            program.acquire(
                env.soc, rounds=1, threshold=0.0, remove_offset=False, progress=False
            )
    finally:
        env.close()

    path = next((tmp_path / "rebuild").glob("*.jsonl"))
    rows = [json.loads(row) for row in path.read_text().splitlines()]
    assert len(rows) == 2
    for row, first in zip(
        rows, ("solve", "solve" if drifting else "shared"), strict=True
    ):
        assert not row["truncated"]
        assert [
            event["stage"] for event in row["events"] if event["product"] == "coupling"
        ] == [first, "line"]


def test_acquire_trace_links_preparation_reuse(tmp_path: Path):
    from zcu_tools.simulators.telemetry import TelemetrySettings

    base = settings()
    policy = TelemetrySettings(directory=tmp_path, rebuild_trace=True)
    numeric = base.numerics.model_copy(update={"telemetry": policy})
    env = ftf(
        base.model_copy(update={"numerics": numeric}),
        soccfg=profile_soccfg("ftf"),
        time_scale=0,
    )
    try:
        readout = PulseReadoutCfg(
            gen_ch=0,
            ro_ch=0,
            nqz=1,
            freq=6000.0,
            gain=0.1,
            pre_delay=0.01,
            trig_offset=0.02,
            waveform=ConstWaveformCfg(length=0.04),
            ro_length=0.04,
        )
        program = compile_modules(env.soccfg, modules=[readout.build("ro")], reps=2)
        for _ in range(4):
            program.acquire(env.soc, rounds=1, progress=False)
    finally:
        env.close()

    rows = [
        json.loads(line)
        for file in (tmp_path / "rebuild").glob("*.jsonl")
        for line in file.read_text().splitlines()
    ]
    assert len(rows) == 4
    routing = next(tmp_path.glob("routing-*.jsonl"))
    assert [row["acquire_id"] for row in rows] == [
        json.loads(line)["acquire_id"] for line in routing.read_text().splitlines()
    ]
    preparations = [
        event
        for row in rows
        for event in row["events"]
        if event["product"] == "preparation"
    ]
    assert [event["built_by"] for event in preparations] == [rows[0]["acquire_id"]] * 4
    assert [event["batch"] for event in preparations] == [0] * 4
    assert not any(row["truncated"] for row in rows)
    responses = [
        event
        for row in rows
        for event in row["events"]
        if event["product"] == "response"
    ]
    assert len(responses) == 1
    assert responses[0]["points"] == [0]
    assert responses[0]["seconds"] >= 0
    assert responses[0]["inputs"]["events"]
    assert [event["status"] for event in preparations] == [
        "build",
        "hit",
        "hit",
        "hit",
    ]


@pytest.mark.sim
def test_response_trace_keeps_acquire_points_across_templates(bound_source):
    from zcu_tools.simulate.rebuild import RebuildTrace, current_trace

    _, binding = bound_source()
    plans = tuple(replace(template(), points=np.array(ids)) for ids in ([2, 0], [3, 1]))
    acquire = replace(request(templates=plans), point_dims=(4,), loop_dims=(3, 4))
    trace = RebuildTrace()
    token = current_trace.set(trace)
    try:
        acquire_rounds(binding, acquire, 1)
    finally:
        current_trace.reset(token)
    responses = [e for e in trace.events if e["product"] == "response"]
    assert [e.get("points") for e in responses] == [[2, 0], [3, 1]]
    assert [e.get("channel") for e in responses] == [0, 0]
    assert all("inputs" in e and e["inputs"]["events"] is not None for e in responses)
