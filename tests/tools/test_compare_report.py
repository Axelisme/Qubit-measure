"""Comparison tables are derived from the event file alone."""

from pathlib import Path
from typing import Literal

import pytest

from tools._compare_report import (
    FirstEvolve,
    Record,
    RefusalStatus,
    RunEnded,
    RunStarted,
    Sample,
    Stopped,
    Version,
    read_run,
    render,
)


def _start(versions: list[str], scenes: list[str], families: list[str]) -> RunStarted:
    return RunStarted(
        started_at="2026-12-30T00:00:00+00:00",
        versions=[
            Version(name=n, checkout=Path("/v") / n, commit="0" * 40, dirty=False)
            for n in versions
        ],
        scenes=scenes,
        families=families,
        rounds=1,
        timeout_s=300,
        workers=1,
        budget=1e-3,
        thread_settings={},
        argv=[],
    )


def _measured(
    scene: str,
    version: str,
    family: str,
    wall_s: float,
    *,
    error: float = 1e-5,
    difference: float | None = None,
    count: int = 2,
) -> list[Record]:
    first = FirstEvolve(
        scene=scene,
        version=version,
        family=family,
        wall_s=9.0,
        cpu_s=9.0,
        error=error,
        work={},
        guard_failed={},
        difference=difference,
    )
    sample = Sample(
        scene=scene,
        version=version,
        family=family,
        round=0,
        wall_s=wall_s,
        cpu_s=wall_s,
        error=error,
    )
    return [first, *[sample] * count]


def _row(text: str, *names: str) -> list[str]:
    """Return the cells of the only table row whose first cells are names."""
    rows = [
        [cell.strip() for cell in line.strip("|").split("|")]
        for line in text.splitlines()
        if line.startswith("|")
    ]
    (match,) = [row for row in rows if row[: len(names)] == list(names)]
    return match


def test_one_table_joins_accuracy_speed_rank_and_version_difference() -> None:
    text = render(
        [
            _start(["now", "new"], ["s"], ["t6", "dyson"]),
            *_measured("s", "now", "t6", 0.2),
            *_measured("s", "new", "t6", 0.4, difference=0.0),
            *_measured("s", "now", "dyson", 0.1),
            *_measured("s", "new", "dyson", 0.1, error=5e-3, difference=5e-3),
            RunEnded(),
        ]
    )
    # Columns: version, family, status, error, warm wall, CPU, rank, ratio, difference.
    assert _row(text, "now", "t6")[2:9] == [
        "合格",
        "1.0e-05",
        "200",
        "200",
        "×2.00",
        "",
        "",
    ]
    assert _row(text, "new", "t6")[6:9] == ["最快", "×2.00", "0"]
    # An inaccurate family keeps its numbers but never sets the pace.
    assert _row(text, "new", "dyson")[2:9] == [
        "超過上限",
        "5.0e-03",
        "100",
        "100",
        "",
        "×1.00",
        "5.0e-03",
    ]
    assert "未完成" not in text


@pytest.mark.parametrize(
    ("candidate_s", "hinted"), [(1.09, True), (0.92, True), (1.2, False), (0.8, False)]
)
def test_small_version_differences_ask_for_a_same_version_check(
    candidate_s: float, hinted: bool
) -> None:
    text = render(
        [
            _start(["now", "new"], ["s"], ["t6"]),
            *_measured("s", "now", "t6", 1.0),
            *_measured("s", "new", "t6", candidate_s, difference=0.0),
            RunEnded(),
        ]
    )
    assert ("同一版給兩次" in text) is hinted


def test_single_version_has_no_version_columns_or_hint() -> None:
    text = render(
        [
            _start(["now"], ["s"], ["t6"]),
            *_measured("s", "now", "t6", 1.0, count=1),
            RunEnded(),
        ]
    )
    assert "數值差" not in text and "同一版給兩次" not in text


def test_unmeasured_families_show_why() -> None:
    stops: list[tuple[str, RefusalStatus | Literal["timeout"], str]] = [
        ("t4", "not_candidate", "no domain"),
        ("dyson", "guard_or_precondition", "r too large"),
        ("t6", "timeout", "over 300 s"),
    ]
    text = render(
        [
            _start(["now"], ["s"], ["t4", "dyson", "t6", "floquet"]),
            *(
                Stopped(scene="s", version="now", family=f, status=status, reason=why)
                for f, status, why in stops
            ),
        ]
    )
    # Inapplicable families are only listed, so they do not crowd the table.
    assert "不適用：t4" in text
    assert _row(text, "now", "dyson")[2] == "精度檢查或前提不符"
    assert "r too large" in text
    assert _row(text, "now", "t6")[2] == "逾時"
    assert _row(text, "now", "floquet")[2] == "未量"
    assert "未完成" in text


def test_cross_scene_tables_name_the_slowest_scene_and_each_family_strengths() -> None:
    text = render(
        [
            _start(["now"], ["quick", "slow"], ["t6", "dop853"]),
            *_measured("quick", "now", "t6", 0.1, count=1),
            *_measured("quick", "now", "dop853", 1.0, count=1),
            *_measured("slow", "now", "t6", 9.0, error=1.0, count=1),
            *_measured("slow", "now", "dop853", 5.0, count=1),
            RunEnded(),
        ]
    )
    scenes = [
        line for line in text.splitlines() if line.startswith(("| slow", "| quick"))
    ]
    assert [line.split("|")[1].strip() for line in scenes] == ["slow", "quick"]
    assert _row(text, "slow", "now")[2:] == ["dop853", "5000", "無", "t6"]
    assert _row(text, "quick", "now")[2:] == ["t6", "100", "dop853 ×10.0", "無"]
    assert _row(text, "dop853", "now")[2:] == [
        "2",
        "1：slow",
        "×10.0 quick",
        "×10.0 quick",
    ]
    assert _row(text, "t6", "now")[2:] == ["1", "1：quick", "無", "無"]


def test_a_killed_run_is_shown_without_its_torn_last_line(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    events = [
        _start(["now"], ["s"], ["t6", "dyson"]),
        *_measured("s", "now", "t6", 1.0, count=1),
    ]
    complete = "".join(event.model_dump_json() + "\n" for event in events)
    path.write_text(complete + '{"event": "sam', encoding="utf-8")

    assert read_run(path) == events
    text = render(read_run(path))
    assert "未完成" in text
    assert _row(text, "now", "t6")[4] == "1000"


def test_a_file_without_a_run_start_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "other.jsonl"
    path.write_text(RunEnded().model_dump_json() + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="start"):
        read_run(path)
