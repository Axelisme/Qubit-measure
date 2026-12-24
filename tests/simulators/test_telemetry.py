"""Public acquire telemetry JSONL contract shared by physical environments."""

import json
import os
import warnings
from datetime import datetime, timezone
from pathlib import Path

import pytest


def test_rebuild_trace_requires_enabled_telemetry():
    from zcu_tools.simulators.telemetry import TelemetrySettings

    with pytest.raises(ValueError, match="requires enabled telemetry"):
        TelemetrySettings(enabled=False, rebuild_trace=True)


def test_detail_writer_marks_overflow_and_restores_outer_scope(tmp_path: Path):
    from zcu_tools.simulate.rebuild import RebuildTrace, current_trace
    from zcu_tools.simulators._rebuild import RebuildWriter

    outer = RebuildTrace()
    token = current_trace.set(outer)
    try:
        writer = RebuildWriter(tmp_path, max_bytes=256)
        writer.begin()
        trace = current_trace.get()
        assert trace is not None
        trace.record("response", "build", inputs={"events": "x" * 512})
        with pytest.warns(UserWarning, match="truncated"):
            writer.finish("large", complete=True)
        assert current_trace.get() is outer
        path = next((tmp_path / "rebuild").glob("*.jsonl"))
        assert json.loads(path.read_bytes()) == {
            "acquire_id": "large",
            "truncated": True,
        }
        assert path.read_bytes().endswith(b"}\n")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            second = RebuildWriter(tmp_path, max_bytes=256)
            second.begin()
            other = current_trace.get()
            assert other is not None
            other.record("response", "build", inputs={"events": "x" * 512})
            with pytest.raises(UserWarning, match="truncated"):
                second.finish("second", complete=False)
        assert any(
            json.loads(p.read_bytes())["acquire_id"] == "second"
            for p in path.parent.glob("*.jsonl")
        )
        assert path.stat().st_size <= 256
    finally:
        current_trace.reset(token)


def test_writer_serializes_common_spans_completion_and_namespaced_extras(
    tmp_path: Path,
):
    try:
        from zcu_tools.simulators.telemetry import AcquireTelemetry, RoutingTelemetry
    except ImportError as error:
        raise AssertionError("Writer must accept a complete acquire summary") from error

    from zcu_tools.simulate.evolution import FamilyRouting, PathDiagnostics

    class CallerSummary(AcquireTelemetry):
        caller_context: str

    summary: CallerSummary = {
        "acquire_id": "fixture-acquire",
        "points": 2,
        "rounds": 3,
        "wall_s": 1.0,
        "compile_wall_s": 0.1,
        "model_wall_s": 0.05,
        "evolve_wall_s": 0.5,
        "readout_wall_s": 0.2,
        "materialize_wall_s": 0.15,
        "complete": False,
        "extras": {
            "ftf.projection_outcomes": [4, 2],
            "ftf.projection_pruned_weight": [0.0, 0.01],
        },
        "capture_file": "capture-example.json.gz",
        "caller_context": "not part of the wire contract",
    }
    before = json.dumps(summary, sort_keys=True)
    writer = RoutingTelemetry(tmp_path)
    paths = tuple(
        PathDiagnostics(
            {"dop853": family.rows},
            routing={"dop853": family},
            duration_ns_by_kernel={"dop853": family.duration_ns},
        )
        for family in (
            FamilyRouting(
                rows=3,
                opencl_rows=3,
                dop853_rows=3,
                duration_ns=300,
                apply_cpu_s=0.25,
                estimated_cost=7.0,
                estimated_cpu_s=0.5,
            ),
            FamilyRouting(
                rows=2,
                dp54_rows=1,
                cache_hits=1,
                rejected_rows=2,
                opencl_detection_error="self-test failed",
                duration_ns=125,
                prepare_cpu_s=0.125,
                apply_cpu_s=0.5,
                estimated_cost=2.0,
                estimated_cpu_s=0.25,
            ),
            FamilyRouting(
                rows=1,
                dop853_rows=1,
                opencl_detection_error="no device",
                duration_ns=100,
                estimated_cost=1.0,
            ),
        )
    ) + (
        PathDiagnostics(
            {"common_frame": 2},
            routing={
                "common_frame": FamilyRouting(
                    rows=2,
                    duration_ns=80,
                    prepare_cpu_s=0.25,
                    apply_cpu_s=0.125,
                    estimated_cost=3.0,
                    estimated_cpu_s=0.125,
                    prepare_builds=1,
                    admission_rows=2,
                )
            },
            duration_ns_by_kernel={"common_frame": 80},
            guard_failed_by_family={"common_frame": 1},
            guard_unchecked_by_family={"common_frame": 1},
        ),
        PathDiagnostics(
            {"common_frame": 2, "t4": 1},
            duration_ns_by_kernel={"common_frame": 80, "t4": 40},
            guard_failed_by_family={"common_frame": 2},
            guard_unchecked_by_family={"t4": 1},
        ),
    )
    writer.write(summary, paths=paths)
    assert json.dumps(summary, sort_keys=True) == before
    records = [
        json.loads(line)
        for path in tmp_path.glob("routing-*.jsonl")
        for line in path.read_text().splitlines()
    ]
    assert len(records) == 1
    record = records[0]
    assert record["guard_failed_by_family"] == {"common_frame": 3}
    assert record["guard_unchecked_by_family"] == {"common_frame": 1, "t4": 1}
    assert set(record) == {
        "acquire_id",
        "points",
        "rounds",
        "wall_s",
        "compile_wall_s",
        "model_wall_s",
        "evolve_wall_s",
        "readout_wall_s",
        "materialize_wall_s",
        "complete",
        "extras",
        "capture_file",
        "timestamp",
        "commit",
        "dirty",
        "frontend_cpu_s",
        "estimated_cost_unit",
        "families",
        "guard_failed_by_family",
        "guard_unchecked_by_family",
    }
    assert {
        key: record[key]
        for key in (
            "acquire_id",
            "points",
            "rounds",
            "wall_s",
            "compile_wall_s",
            "model_wall_s",
            "evolve_wall_s",
            "readout_wall_s",
            "materialize_wall_s",
            "complete",
            "capture_file",
            "extras",
        )
    } == {
        "acquire_id": "fixture-acquire",
        "points": 2,
        "rounds": 3,
        "wall_s": 1.0,
        "compile_wall_s": 0.1,
        "model_wall_s": 0.05,
        "evolve_wall_s": 0.5,
        "readout_wall_s": 0.2,
        "materialize_wall_s": 0.15,
        "complete": False,
        "capture_file": "capture-example.json.gz",
        "extras": {
            "ftf.projection_outcomes": [4, 2],
            "ftf.projection_pruned_weight": [0.0, 0.01],
        },
    }
    assert record["commit"] is None
    assert record["dirty"] is None
    assert record["families"] == {
        "dop853": {
            "rows": 6,
            "prepare_cpu_s": 0.125,
            "apply_cpu_s": 0.75,
            "cache_hits": 1,
            "rejected_rows": 2,
            "estimated_cost": 10.0,
            "estimated_cpu_s": None,
            "prepare_builds": 0,
            "admission_rows": 0,
            "duration_ns": 525.0,
            "opencl_rows": 3,
            "dp54_rows": 1,
            "dop853_rows": 4,
            "opencl_detection_error": "self-test failed",
            "actual_cpu_s": 0.875,
        },
        "common_frame": {
            "rows": 2,
            "prepare_cpu_s": 0.25,
            "apply_cpu_s": 0.125,
            "cache_hits": 0,
            "rejected_rows": 0,
            "estimated_cost": 3.0,
            "estimated_cpu_s": 0.125,
            "prepare_builds": 1,
            "admission_rows": 2,
            "duration_ns": 80.0,
            "opencl_rows": 0,
            "dp54_rows": 0,
            "dop853_rows": 0,
            "opencl_detection_error": None,
            "actual_cpu_s": 0.375,
        },
    }


def test_deferred_row_retains_caller_provenance(tmp_path: Path):
    from zcu_tools.simulators.telemetry import RoutingTelemetry

    writer = RoutingTelemetry(tmp_path, commit="fixture-commit", dirty=False)
    writer.write_materialize("fixture-acquire", 0.0)
    (path,) = tmp_path.glob("routing-*.jsonl")
    record = json.loads(path.read_text())
    assert record["event"] == "materialize"
    assert record["commit"] == "fixture-commit"
    assert record["dirty"] is False
    assert record["materialize_wall_s"] == 0.0


def test_writer_removes_oldest_routing_files_and_warns_only_once(tmp_path: Path):
    try:
        from zcu_tools.simulators.telemetry import RoutingTelemetry
    except ImportError as error:
        raise AssertionError(
            "Simulators must provide a bounded best-effort routing writer"
        ) from error

    directory = tmp_path / "bounded"
    directory.mkdir()
    oldest = directory / "routing-20000101.jsonl"
    newer = directory / "routing-20000102.jsonl"
    oldest.write_text("x" * 400)
    newer.write_text("y" * 400)
    os.utime(oldest, (1, 1))
    os.utime(newer, (2, 2))
    unrelated = directory / "keep.txt"
    unrelated.write_text("owned by the caller")
    writer = RoutingTelemetry(directory, max_bytes=1000)
    writer.write(
        {
            "acquire_id": "fixture-acquire",
            "points": 2,
            "rounds": 1,
            "wall_s": 0.1,
            "compile_wall_s": 0.0,
            "model_wall_s": 0.0,
            "evolve_wall_s": 0.0,
            "readout_wall_s": 0.0,
            "materialize_wall_s": 0.0,
            "complete": True,
            "extras": {},
            "capture_file": None,
        },
        paths=(),
    )
    assert not oldest.exists()
    assert newer.exists()
    assert unrelated.read_text() == "owned by the caller"
    assert sum(p.stat().st_size for p in directory.glob("routing-*.jsonl")) <= 1000
    current = directory / f"routing-{datetime.now(timezone.utc):%Y%m%d}.jsonl"
    assert json.loads(current.read_text())["points"] == 2

    blocked = tmp_path / "not-a-directory"
    blocked.write_text("file")
    failing = RoutingTelemetry(blocked)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(3):
            failing.write(
                {
                    "acquire_id": "fixture-acquire",
                    "points": 1,
                    "rounds": 1,
                    "wall_s": 0.0,
                    "compile_wall_s": 0.0,
                    "model_wall_s": 0.0,
                    "evolve_wall_s": 0.0,
                    "readout_wall_s": 0.0,
                    "materialize_wall_s": 0.0,
                    "complete": False,
                    "extras": {},
                    "capture_file": None,
                },
                paths=(),
            )
    assert len(caught) == 1
    assert "routing telemetry" in str(caught[0].message)


def test_only_ftf_accepts_rebuild_trace_and_keeps_it_when_retargeted(tmp_path):
    from zcu_tools.simulators.ftf.config import parse_ftf
    from zcu_tools.simulators.single_fluxonium.config import parse_single_fluxonium
    from zcu_tools.simulators.six_fluxonium.config import parse_six_fluxonium

    from tests.simulators.ftf.config._data import ftf_document
    from tests.simulators.single_fluxonium.environment._inputs import settings
    from tests.simulators.six_fluxonium.config._data import six_document

    document = parse_ftf(ftf_document()).model_dump(mode="json")
    document["numerics"]["telemetry"]["rebuild_trace"] = True
    ftf = parse_ftf(document)
    assert ftf.with_telemetry(
        enabled=True, directory=tmp_path
    ).numerics.telemetry.rebuild_trace
    assert not ftf.with_telemetry(enabled=False).numerics.telemetry.rebuild_trace
    single = settings().model_dump(mode="json")
    single["numerics"]["telemetry"]["rebuild_trace"] = True
    with pytest.raises(ValueError, match="rebuild_trace"):
        parse_single_fluxonium(single)
    six = parse_six_fluxonium(six_document()).model_dump(mode="json")
    six["numerics"]["telemetry"]["rebuild_trace"] = True
    with pytest.raises(ValueError, match="rebuild_trace"):
        parse_six_fluxonium(six)


def test_opaque_callable_values_cannot_establish_equal_inputs():
    from dataclasses import dataclass

    from zcu_tools.simulate.rebuild import fingerprint

    @dataclass
    class Envelope:
        def __call__(self, time: float) -> float:
            return time

    assert fingerprint((Envelope(),)) is None
