"""Partial-run progress preserves completed samples without replacing reports."""

import json
import subprocess
from collections.abc import Callable, Generator
from contextlib import closing, contextmanager
from itertools import count
from pathlib import Path

import numpy as np
import pytest
from zcu_tools.simulate import routing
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
    write_test_cache,
    write_test_index,
)
from tools import family_pareto
from tools.family_pareto import EngineSession, main, measure_family
from tools.family_pareto_inputs import Input
from tools.family_pareto_results import Sample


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


def test_partial_run_retains_samples_and_leaves_old_complete_outputs_untouched(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def fail_later[**P, R](evolve: Callable[P, R]) -> Callable[P, R]:
        def call(*args: P.args, **kwargs: P.kwargs) -> R:
            nonlocal calls
            calls += 1
            if calls == 3:
                raise RuntimeError("Engine collaborator failed")
            return evolve(*args, **kwargs)

        return call

    inputs = [Input("good", lambda: make_scene("idle_coherence"), "small collaborator")]
    manifest, output, summary, journal = (
        tmp_path / name
        for name in ("inputs.json", "matrix.json", "summary.md", "attempt.jsonl")
    )
    write_test_index(inputs, manifest)
    cache = tmp_path / "cache"
    write_test_cache(inputs, cache)
    # The run seam does not inject sessions. Delegate routing calls and fail
    # only after earlier samples have reached the public progress journal.
    monkeypatch.setattr(routing, "evolve", fail_later(routing.evolve))
    output.write_text("previous complete output")
    summary.write_text("previous complete summary")
    request = family_pareto.prepare_pareto(
        [
            "--index",
            str(manifest),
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
    with pytest.raises(RuntimeError, match="Engine collaborator failed"):
        family_pareto.run_pareto(request, tested_state=PARETO_TESTED_STATE)
    assert output.read_text() == "previous complete output"
    assert summary.read_text() == "previous complete summary"
    assert journal.exists(), "partial progress must survive a later input failure"
    events = [json.loads(line) for line in journal.read_text().splitlines()]
    assert events[0]["event"] == "run_start"
    assert events[0]["status"] == "partial"
    assert any(
        event["event"] == "sample" and event["input"] == "good" for event in events
    )
    assert events[-1]["event"] == "run_failed"
    assert events[-1]["error"] == "Engine collaborator failed"


def test_prepared_reference_check_records_supplied_state_without_measurement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inputs = [
        Input("idle", lambda: make_scene("idle_coherence"), "small check collaborator"),
        Input("alias", lambda: make_scene("idle_coherence"), "same reference"),
    ]
    manifest, output, cache = (
        tmp_path / name for name in ("inputs.json", "references.json", "cache")
    )
    write_test_index(inputs, manifest)

    def forbidden_measurement(*args: object, **kwargs: object) -> None:
        raise AssertionError("check must not construct an Engine")

    # run_pareto does not inject an Engine; trap its construction at the boundary.
    monkeypatch.setattr(family_pareto, "Engine", forbidden_measurement)
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "no-git"))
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
        ]
    )
    assert not output.exists()
    key = write_static_reference(inputs[0], cache)
    family_pareto.run_pareto(request, tested_state=PARETO_TESTED_STATE)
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


def test_prepared_measurement_records_one_state_in_matrix_journal_and_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    item = Input("idle", lambda: make_scene("idle_coherence"), "synthetic measurement")
    manifest, matrix, report, journal, summary, cache = (
        tmp_path / name
        for name in (
            "inputs.json",
            "matrix.json",
            "report.md",
            "run.jsonl",
            "summary.json",
            "cache",
        )
    )
    write_test_index([item], manifest)
    write_static_reference(item, cache)

    @contextmanager
    def synthetic_session(item: Input, family: str) -> Generator[EngineSession]:
        case = item.build()
        with closing(case.source):
            yield EngineSession(
                lambda: EvolutionResult(
                    case.batch.points,
                    static_density(case),
                    PathDiagnostics({"t4": 1}, duration_ns_by_kernel={"t4": 1.5}),
                ),
                case.source.history.clear,
            )

    # The orchestration seam accepts provenance, not Engine sessions. Replace
    # only the simulation boundary; keep measurement and all artifact writers.
    monkeypatch.setattr(family_pareto, "engine_session", synthetic_session)

    def forbidden_engine(*args: object, **kwargs: object) -> None:
        raise AssertionError("synthetic measurement must not construct a real Engine")

    monkeypatch.setattr(family_pareto, "Engine", forbidden_engine)
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "no-git"))
    request = family_pareto.prepare_pareto(
        [
            "--index",
            str(manifest),
            "--scene-cache",
            str(tmp_path / "scenes"),
            "--scenario",
            "idle",
            "--families",
            "t4",
            "--reference-cache",
            str(cache),
            "--output",
            str(matrix),
            "--summary",
            str(report),
            "--summary-output",
            str(summary),
            "--partial-output",
            str(journal),
        ]
    )
    family_pareto.run_pareto(request, tested_state=PARETO_TESTED_STATE)

    saved = json.loads(matrix.read_text())
    events = [json.loads(line) for line in journal.read_text().splitlines()]
    assert (
        saved["tested_state"]
        == events[0]["tested_state"]
        == {
            "head": "fixture-head",
            "tree": "fixture-tree",
            "dirty": True,
            "cwd": "/fixture/checkout",
        }
    )
    assert events[0]["run_id"] == events[-1]["run_id"] == saved["run_id"]
    assert events[-1]["event"] == "run_complete"
    assert json.loads(summary.read_text())["provenance"] == {
        "head": "fixture-head",
        "tree": "fixture-tree",
        "dirty": True,
        "started_at_utc": saved["started_at_utc"],
        "exclusive": False,
    }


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
    assert not output.exists()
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
