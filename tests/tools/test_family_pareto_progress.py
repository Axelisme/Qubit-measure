"""Partial-run progress preserves completed samples without replacing reports."""

import json
import os
import subprocess
from collections.abc import Callable, Generator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from itertools import count
from multiprocessing import active_children
from pathlib import Path
from threading import Event

import numpy as np
import pytest
from numpy.typing import NDArray
from zcu_tools.simulate.evolution import (
    EvolutionResult,
    PathDiagnostics,
    ReferenceResult,
)

from tests.tools.family_pareto_support import (
    PARETO_TESTED_STATE,
    make_scene,
    static_density,
    write_static_reference,
    write_test_index,
)
from tools import family_pareto, family_pareto_cli
from tools.family_pareto import EngineSession, main, measure_family, run_table
from tools.family_pareto_inputs import Input
from tools.family_pareto_reference import ReferenceCache, load_references
from tools.family_pareto_results import InputResult, Sample


def test_observer_keeps_first_slow_sample_when_the_next_evolve_fails() -> None:
    observed: list[tuple[str, Sample | None]] = []
    ticks = count()
    calls = 0
    density = np.eye(2, dtype=np.complex128)[None] / 2

    @contextmanager
    def session() -> Generator[EngineSession]:
        def evolve() -> EvolutionResult:
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("second evolve failed")
            return EvolutionResult(np.array([0]), density, PathDiagnostics())

        yield EngineSession(
            evolve, lambda: None, lambda mode, sample: observed.append((mode, sample))
        )

    with pytest.raises(RuntimeError, match="second evolve failed"):
        measure_family(
            session,
            ReferenceResult(density, 0.0),
            wall_clock=lambda: float(next(ticks)) * 61,
            cpu_clock=lambda: 0.0,
        )
    assert [mode for mode, _ in observed] == ["first_evolve", "warm_clear_history"]
    assert observed[0][1] is not None
    assert observed[1][1] is None


@dataclass
class _InterruptEvolve:
    density: NDArray[np.complex128]
    parent_pid: int
    blocked_pid: Path | None
    calls: int = 0

    @contextmanager
    def __call__(self, item: Input, family: str) -> Generator[EngineSession]:
        def evolve() -> EvolutionResult:
            if os.getpid() == self.parent_pid:
                raise AssertionError("policy ran in the table process")
            self.calls += 1
            if family == "t4":
                if self.blocked_pid is not None and self.calls == 6:
                    self.blocked_pid.write_text(str(os.getpid()))
                    # No producer can signal this event; only killing the worker ends it.
                    Event().wait()
                if self.blocked_pid is None and self.calls == 3:
                    raise EOFError("Engine collaborator failed")
            paths = PathDiagnostics(
                segments_by_kernel={family: 1}, duration_ns_by_kernel={family: 1.0}
            )
            return EvolutionResult(np.arange(len(self.density)), self.density, paths)

        yield EngineSession(evolve, lambda: None)


@pytest.mark.parametrize("block", [True, False], ids=["timeout", "failure"])
def test_table_keeps_progress_on_an_interrupted_evolve(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    block: bool,
) -> None:
    inputs = [Input("good", lambda: make_scene("idle_coherence"), "small collaborator")]
    manifest, output, summary, journal = (
        tmp_path / name
        for name in ("inputs.json", "matrix.json", "summary.md", "attempt.jsonl")
    )
    write_test_index(inputs, manifest)
    cache = tmp_path / "cache"
    write_static_reference(inputs[0], cache)
    # The prepared run has no session injection; delegate to the real runner with a
    # session opener that blocks the first warmup or raises on the third sample.
    with closing((scene := inputs[0].build()).source):
        density = static_density(scene)
    blocked_pid = tmp_path / "blocked.pid"
    opener = _InterruptEvolve(density, os.getpid(), blocked_pid if block else None)

    def measure(
        items: list[Input],
        families: tuple[str, ...],
        *,
        reference_cache: ReferenceCache,
        progress: Callable[[dict[str, object]], None] | None,
        evolve_timeout: float,
    ) -> list[InputResult]:
        assert evolve_timeout == 0.5
        return run_table(
            items,
            families,
            reference_cache=reference_cache,
            progress=progress,
            evolve_timeout=evolve_timeout,
            opener=opener,
        )

    monkeypatch.setattr(family_pareto, "run_table", measure)
    output.write_text("previous complete output")
    summary.write_text("previous complete summary")
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "no-git"))
    request = family_pareto.prepare_pareto(
        [
            "--index",
            str(manifest),
            "--scenario",
            "good",
            "--families",
            "t4,dop853",
            "--evolve-timeout",
            "0.5",
            "--scene-cache",
            str(tmp_path / "scenes"),
            "--reference-cache",
            str(cache),
            "--output",
            str(output),
            "--summary",
            str(summary),
            "--partial-output",
            str(journal),
        ]
    )
    if block:
        family_pareto.run_pareto(request, tested_state=PARETO_TESTED_STATE)
    else:
        with pytest.raises(EOFError, match="Engine collaborator failed"):
            family_pareto.run_pareto(request, tested_state=PARETO_TESTED_STATE)
    assert journal.exists(), "partial progress must survive a later input failure"
    events = [json.loads(line) for line in journal.read_text().splitlines()]
    assert events[0]["event"] == "run_start"
    assert events[0]["status"] == "partial"
    assert sum(
        event["event"] == "sample" and event["family"] == "t4" for event in events
    ) == (5 if block else 2)
    if not block:
        assert output.read_text() == "previous complete output"
        assert summary.read_text() == "previous complete summary"
        assert events[-1]["event"] == "run_failed"
        assert events[-1]["error_type"] == "EOFError"
        assert events[-1]["error"] == "Engine collaborator failed"
        assert not any(event.get("family") == "dop853" for event in events)
        return
    assert int(blocked_pid.read_text()) not in {
        child.pid for child in active_children()
    }
    (row,) = json.loads(output.read_text())["inputs"]
    timed_out, following = row["policies"]
    assert timed_out["status"] == "timeout"
    assert timed_out["timeout"] == {"seconds": 0.5, "evolve_number": 6}
    assert timed_out["error"] is None and timed_out["modes"] == []
    assert timed_out["unavailable"] is None
    assert following["family"] == "dop853" and following["status"] == "qualified"
    assert any(
        event["event"] == "policy_result" and event["result"] == timed_out
        for event in events
    )
    assert events[-1]["event"] == "run_complete"
    assert "timeout" in summary.read_text()
    policy = json.loads((tmp_path / "summary.json").read_text())["policies"]["t4"]
    assert policy["status"] == "timeout" and policy["timeout"] == timed_out["timeout"]
    assert all(mode["sample_count"] == 0 for mode in policy["modes"].values())


@pytest.mark.parametrize("check_only", [True, False], ids=["check", "measure"])
def test_default_library_cli_runs_with_no_path_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, check_only: bool
) -> None:
    data = tmp_path / "local-data"
    item = Input("synthetic-idle", lambda: make_scene("idle_coherence"), "fixture")
    manifest = tmp_path / "index.json"
    write_test_index([item], manifest)
    key = write_static_reference(item, data / "references")

    # Redirect checkout inputs and Git-based storage so the test uses no repo data
    # or subprocess. The scene selection still decodes the synthetic index.
    select = family_pareto.select_inputs
    monkeypatch.setattr(
        family_pareto,
        "select_inputs",
        lambda index, scenario, *, scene_cache: select(
            index or manifest, scenario, scene_cache=scene_cache or tmp_path / "scenes"
        ),
    )
    monkeypatch.setattr(family_pareto_cli, "local_data_directory", lambda: data)

    def measure(
        items: list[Input],
        families: tuple[str, ...],
        *,
        reference_cache: ReferenceCache,
        progress: Callable[[dict[str, object]], None] | None,
        evolve_timeout: float,
    ) -> list[InputResult]:
        return [
            InputResult(
                ready.name,
                ready.physical_sha256,
                ready.oracle_sha256,
                ready.reference.convergence_error,
                [],
                {},
                {},
            )
            for ready in load_references(items, reference_cache)
        ]

    # The CLI has no worker injection; substitute measurement, not cache loading
    # or the complete and partial file writers. This must not spawn any workers.
    monkeypatch.setattr(family_pareto, "run_table", measure)
    argv = ["--check-references"] if check_only else []
    request = family_pareto.prepare_pareto(argv)
    family_pareto.run_pareto(request, tested_state=PARETO_TESTED_STATE)

    run_dir = request.output.parent
    assert run_dir != data and run_dir.is_relative_to(data)
    assert family_pareto.prepare_pareto(argv).output.parent != run_dir
    (row,) = json.loads(request.output.read_text())["inputs"]
    assert row["name"] == item.name
    if check_only:
        assert row["key"] == key
        assert list(run_dir.iterdir()) == [request.output]
    else:
        assert request.report is not None and request.report.parent == run_dir
        assert item.name in request.report.read_text()
        assert (
            request.partial_output is not None
            and request.partial_output.parent == run_dir
        )
        events = [
            json.loads(line) for line in request.partial_output.read_text().splitlines()
        ]
        assert [e["event"] for e in events] == ["run_start", "run_complete"]


def test_prepared_reference_check_records_supplied_state_without_measurement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inputs = [
        Input("idle", lambda: make_scene("idle_coherence"), "small check collaborator"),
        Input("alias", lambda: make_scene("idle_coherence"), "same reference"),
    ]
    manifest, output, cache, report_path, journal = (
        tmp_path / name
        for name in (
            "inputs.json",
            "references.json",
            "cache",
            "report.md",
            "run.jsonl",
        )
    )
    write_test_index(inputs, manifest)
    journal.write_text("previous attempt")
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "no-git"))
    engine_constructions = 0

    def observe_engine[**P, R](create: Callable[P, R]) -> Callable[P, R]:
        def call(*args: P.args, **kwargs: P.kwargs) -> R:
            nonlocal engine_constructions
            engine_constructions += 1
            return create(*args, **kwargs)

        return call

    # The report cannot reveal an unused Engine, and this seam does not inject one.
    monkeypatch.setattr(family_pareto, "Engine", observe_engine(family_pareto.Engine))
    request = family_pareto.prepare_pareto(
        [
            "--index",
            str(manifest),
            "--scene-cache",
            str(tmp_path / "scenes"),
            "--check-references",
            "--reference-cache",
            str(cache),
            "--output",
            str(output),
            "--summary",
            str(report_path),
            "--partial-output",
            str(journal),
        ]
    )
    assert not output.exists()
    key = write_static_reference(inputs[0], cache)
    family_pareto.run_pareto(request, tested_state=PARETO_TESTED_STATE)
    assert engine_constructions == 0, "reference checks must not construct an Engine"
    assert not report_path.exists()
    assert journal.read_text() == "previous attempt"
    report = json.loads(output.read_text())
    assert report["tested_state"] == {
        "head": "fixture-head",
        "tree": "fixture-tree",
        "dirty": True,
        "cwd": "/fixture/checkout",
    }
    entries = report["inputs"]
    assert [entry["name"] for entry in entries] == ["idle", "alias"]
    assert [entry["key"] for entry in entries] == [key, key]
    assert [entry["convergence_error"] for entry in entries] == [0.0, 0.0]
    assert all(
        entry["wall_seconds"] >= 0 and entry["cpu_seconds"] >= 0 for entry in entries
    )


@pytest.mark.requires_subprocess
def test_cli_reference_check_records_the_callers_checkout(
    tmp_path: Path,
    snapshot_checkout: tuple[Path, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkout, commit = snapshot_checkout
    cwd = checkout / "subdir"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    item = Input("idle", lambda: make_scene("idle_coherence"), "frozen check")
    manifest, output, cache = (
        tmp_path / name for name in ("inputs.json.gz", "references.json", "cache")
    )
    write_test_index([item], manifest)
    write_static_reference(item, cache)

    assert (
        main(
            [
                "--index",
                str(manifest),
                "--scene-cache",
                str(tmp_path / "scenes"),
                "--scenario",
                "idle",
                "--check-references",
                "--reference-cache",
                str(cache),
                "--output",
                str(output),
            ]
        )
        == 0
    )
    report = json.loads(output.read_text())
    assert [entry["name"] for entry in report["inputs"]] == ["idle"]
    assert report["inputs"][0]["convergence_error"] == 0.0
    assert report["tested_state"]["head"] == commit
    assert report["tested_state"]["cwd"] == str(cwd)
    assert report["tested_state"]["dirty"] is False


@pytest.mark.requires_subprocess
def test_cli_validates_before_git_and_reads_git_before_checking_references(
    tmp_path: Path,
    snapshot_checkout: tuple[Path, str],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    checkout, _ = snapshot_checkout
    monkeypatch.chdir(checkout)
    manifest = tmp_path / "index.json"
    cache = tmp_path / "no-cache"
    output = tmp_path / "references.json"
    write_test_index(
        [Input("idle", lambda: make_scene("idle_coherence"), "frozen check")], manifest
    )
    argv = [
        "--index",
        str(manifest),
        "--scene-cache",
        str(tmp_path / "scenes"),
        "--reference-cache",
        str(cache),
        "--check-references",
    ]
    with_output = [*argv, "--output", str(output)]
    assert main(with_output) == 1
    assert "reference cache miss" in caplog.text
    assert not output.exists()

    previous = b'{"previous": "complete report"}\r\n'
    output.write_bytes(previous)
    caplog.clear()
    assert main(with_output) == 1
    assert "reference cache miss" in caplog.text
    assert output.read_bytes() == previous

    subprocess.run(
        ["git", "symbolic-ref", "HEAD", "refs/heads/unborn"], cwd=checkout, check=True
    )
    caplog.clear()
    assert main(argv) == 1
    assert "requires --output" in caplog.text
    assert "CalledProcessError" not in caplog.text

    caplog.clear()
    assert main(with_output) == 1
    assert "CalledProcessError" in caplog.text
    assert "reference cache miss" not in caplog.text
    assert output.read_bytes() == previous
    assert not cache.exists()


def test_retry_uses_a_new_attempt_and_never_reuses_an_old_journal(
    tmp_path: Path,
) -> None:
    inputs = [Input("idle", lambda: make_scene("idle_coherence"), "small collaborator")]
    manifest, output, summary, journal, retry_journal = (
        tmp_path / name
        for name in (
            "inputs.json",
            "matrix.json",
            "summary.md",
            "attempt.jsonl",
            "retry.jsonl",
        )
    )
    write_test_index(inputs, manifest)
    argv = [
        "--index",
        str(manifest),
        "--scene-cache",
        str(tmp_path / "scenes"),
        "--reference-cache",
        str(tmp_path / "no-cache"),
        "--output",
        str(output),
        "--summary",
        str(summary),
        "--partial-output",
    ]
    output.write_text("previous matrix")
    summary.write_text("previous report")
    first = family_pareto.prepare_pareto([*argv, str(journal)])
    with pytest.raises(FileNotFoundError, match="reference cache miss"):
        family_pareto.run_pareto(first, tested_state=PARETO_TESTED_STATE)
    earlier = journal.read_text()

    same_path = family_pareto.prepare_pareto([*argv, str(journal)])
    with pytest.raises(FileExistsError):
        family_pareto.run_pareto(same_path, tested_state=PARETO_TESTED_STATE)
    retry = family_pareto.prepare_pareto([*argv, str(retry_journal)])
    with pytest.raises(FileNotFoundError, match="reference cache miss"):
        family_pareto.run_pareto(retry, tested_state=PARETO_TESTED_STATE)

    assert journal.read_text() == earlier
    first_start, first_failure = map(json.loads, earlier.splitlines())
    retry_start, retry_failure = map(json.loads, retry_journal.read_text().splitlines())
    assert first_start["event"] == retry_start["event"] == "run_start"
    assert first_start["run_id"] != retry_start["run_id"]
    assert first_failure["event"] == retry_failure["event"] == "run_failed"
    assert output.read_text() == "previous matrix"
    assert summary.read_text() == "previous report"
