"""One version's process: classify an evolve and compare it with its reference."""

import io
import json
from contextlib import closing
from pathlib import Path

import pytest

from tests.tools.family_pareto_support import (
    make_scene,
    static_density,
    write_test_cache,
    write_test_index,
)
from tools._compare_child import (
    ChildJob,
    Evolve,
    Evolved,
    Open,
    Refused,
    check_moved,
    serve,
)
from tools.family_pareto_inputs import Input


def _job(tmp_path: Path) -> ChildJob:
    return ChildJob(
        index=tmp_path / "index.json",
        scenes=tmp_path / "scenes",
        references=tmp_path / "references",
        backend="cpu",
        workers=1,
        budget=1e-3,
    )


def _publish(tmp_path: Path, scene: str) -> ChildJob:
    items = [Input(scene, lambda: make_scene(scene), "synthetic")]
    write_test_index(items, tmp_path / "index.json")
    write_test_cache(items, tmp_path / "references")
    return _job(tmp_path)


def _serve(job: ChildJob, *requests: Open | Evolve) -> list[dict[str, object]]:
    commands = io.StringIO(
        "".join(line.model_dump_json() + "\n" for line in (job, *requests))
    )
    replies = io.StringIO()
    serve(commands, replies)
    return [json.loads(line) for line in replies.getvalue().splitlines()]


def test_an_admitted_family_reports_error_work_and_density(tmp_path: Path) -> None:
    job = _publish(tmp_path, "idle_coherence")
    opened = Open(scene="idle_coherence", family="t4")
    _, _, first, again = _serve(
        job, opened, Evolve(telemetry=True), Evolve(telemetry=False)
    )
    measured = Evolved.model_validate(first)
    assert measured.error <= 1e-6
    assert set(measured.work) == {"t4"} and measured.work["t4"].rows > 0
    assert measured.decoded_density().shape == (2, 3, 3)
    # Later evolves are the timed ones, so they carry no route facts or density.
    repeated = Evolved.model_validate(again)
    assert repeated.work == {} and repeated.density is None


@pytest.mark.parametrize("family", ["dyson", "multitone_rwa"])
def test_a_family_without_candidates_is_not_applicable(
    tmp_path: Path, family: str
) -> None:
    job = _publish(tmp_path, "idle_coherence")
    *_, reply = _serve(
        job, Open(scene="idle_coherence", family=family), Evolve(telemetry=True)
    )
    assert Refused.model_validate(reply).status == "not_candidate"


@pytest.mark.parametrize("family", ["single_tone_rwa", "dyson"])
def test_an_accuracy_refusal_is_not_measured(tmp_path: Path, family: str) -> None:
    # The first runs and then reports a failed guard; the second never runs.
    job = _publish(tmp_path, "strong_plateau")
    *_, reply = _serve(
        job, Open(scene="strong_plateau", family=family), Evolve(telemetry=True)
    )
    assert Refused.model_validate(reply).status == "guard_or_precondition"


def test_an_algorithm_that_this_version_lacks_is_not_applicable(tmp_path: Path) -> None:
    job = _publish(tmp_path, "idle_coherence")
    *_, reply = _serve(
        job, Open(scene="idle_coherence", family="newer"), Evolve(telemetry=True)
    )
    assert Refused.model_validate(reply).status == "not_candidate"


def test_a_result_that_never_left_the_initial_density_is_an_error() -> None:
    scene = make_scene("idle_coherence")
    with closing(scene.source):
        start = scene.source.initial_density
        still = static_density(scene)
    moved = still.copy()
    moved[:, 0, 0] += 0.5
    with pytest.raises(RuntimeError, match="initial density"):
        check_moved(still, moved, start)
    check_moved(moved, moved, start)
