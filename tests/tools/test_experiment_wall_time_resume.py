"""A stopped batch finishes in place, and py-spy can record the same batch."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from zcu_tools.gui.form import FormErrors

from tests.tools.wall_time_support import (
    ADAPTERS,
    FREQUENCY,
    CompletedRun,
    FailedRun,
    LostRun,
    make_inventory,
    write_inputs,
    write_scenes,
)
from tools.experiment_wall_time import (
    Inventory,
    Run,
    RunObservation,
    WallTimeCase,
    main,
)


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    return write_inputs(tmp_path)


def _stop_hard_in_the_second_scene(output: Path, data_dir: Path, *args: str) -> None:
    """Leave one finished, one half-run and one untouched scene, with no report."""

    def measure(
        case: WallTimeCase,
        _data_dir: Path,
        telemetry: Path,
        attempt: Callable[[Run | FormErrors], None],
    ) -> None:
        if case.adapter == "fake/frequency":
            attempt(CompletedRun(6.0))
            return
        (telemetry / "routing-lost.jsonl").write_text("half a rec")
        attempt(LostRun(0.0))

    with pytest.raises(OSError, match="batch vanished"):
        main(
            ["--output", str(output), *args],
            data_dir=data_dir,
            discover=lambda: Inventory(ADAPTERS, measure),
            read_commit=lambda: "abc",
        )


def test_resume_finishes_the_batch_in_its_own_directory_after_a_hard_stop(
    tmp_path: Path, data_dir: Path
) -> None:
    output = tmp_path / "batch"
    _stop_hard_in_the_second_scene(
        output, data_dir, "--workers", "3", "--row-timeout", "200"
    )
    kept = (output / "cases/001/row.json").read_bytes()
    ran: list[str] = []
    deadlines: list[float] = []

    class TimedRun(CompletedRun):
        def wait_until(
            self,
            deadline: float,
            interrupted: Callable[[], bool],
            *,
            idle: bool = False,
        ) -> RunObservation:
            deadlines.append(deadline)
            return super().wait_until(deadline, interrupted, idle=idle)

    def measure(
        case: WallTimeCase,
        _data_dir: Path,
        telemetry: Path,
        attempt: Callable[[Run | FormErrors], None],
    ) -> None:
        ran.append(case.adapter)
        assert not list(telemetry.iterdir()), "the half-run records must be gone"
        attempt(TimedRun(2.0))

    assert (
        main(
            ["--resume", str(output)],
            data_dir=data_dir,
            discover=lambda: Inventory(ADAPTERS, measure),
            read_commit=lambda: "abc",
        )
        == 0
    )
    assert ran == ["fake/power", "other"]
    assert deadlines == [200.0, 200.0]
    assert (output / "cases/001/row.json").read_bytes() == kept
    assert list(tmp_path.rglob("report.json")) == [output / "report.json"]
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert [(row["adapter"], row["wall_s"]) for row in report["rows"]] == [
        ("fake/frequency", 6.0),
        ("fake/power", 2.0),
        ("other", 2.0),
    ]
    assert [row["cold_start"] for row in report["rows"]] == [True, True, False]
    assert report["coverage"] == {"resolved": 3, "selected": 3, "manifest": 3}


@pytest.mark.parametrize(
    "change",
    [
        "commit",
        "case-inputs.json",
        "board-profile.yaml",
        "ftf-settings.yaml",
        "fixture/result/demo/points/initial/library.yaml",
        "fixture/result/demo/points/initial/added.yaml",
    ],
)
def test_resume_refuses_a_changed_checkout_and_names_what_differs(
    tmp_path: Path, data_dir: Path, change: str, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "batch"
    _stop_hard_in_the_second_scene(output, data_dir)
    if change != "commit":
        with (data_dir / change).open("ab") as stream:
            stream.write(b"\n")
    before = {path: path.stat().st_mtime_ns for path in output.rglob("*")}

    with pytest.raises(SystemExit) as raised:
        main(
            ["--resume", str(output)],
            data_dir=data_dir,
            discover=lambda: pytest.fail("a refused batch must not load the lab"),
            read_commit=lambda: "def" if change == "commit" else "abc",
        )

    assert raised.value.code == 2
    message = capsys.readouterr().err
    assert change in message
    assert ("board-profile.yaml" in message) == (change == "board-profile.yaml")
    assert {path: path.stat().st_mtime_ns for path in output.rglob("*")} == before


@pytest.mark.parametrize(
    "option",
    [
        ["--select", "fake"],
        ["--workers", "1"],
        ["--row-timeout", "360"],
        ["--output", "elsewhere"],
        ["--report-only"],
    ],
    ids=lambda option: option[0],
)
def test_resume_takes_every_setting_from_the_batch(
    tmp_path: Path, option: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as raised:
        main(["--resume", str(tmp_path), *option])
    assert raised.value.code == 2
    assert option[0] in capsys.readouterr().err


_FAKE_PY_SPY = """#!{python}
import json, sys
from pathlib import Path

command = sys.argv[sys.argv.index("--") + 1 :]
output = Path(command[command.index("--resume") + 1])
for case in {finished!r}:
    row = json.loads(Path({row!r}).read_text())
    scene = json.loads((output / "batch.json").read_text())["scenes"][case]
    row |= {{"scene_id": case, "adapter": case}}
    location = output / scene["directory"]
    location.mkdir(parents=True)
    (location / "row.json").write_text(json.dumps(row))
if {draws!r}:
    Path(sys.argv[sys.argv.index("--output") + 1]).write_text("<svg/>")
"""


@pytest.mark.parametrize(
    ("finished", "draws", "expected"),
    [
        pytest.param(["fake/frequency", "fake/power"], True, 0, id="complete"),
        pytest.param(["fake/frequency"], True, 3, id="stopped-early"),
        pytest.param(["fake/frequency", "fake/power"], False, 1, id="no-graph"),
    ],
)
def test_flame_records_the_same_batch_and_judges_it_from_the_report(
    tmp_path: Path,
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    finished: list[str],
    expected: int,
    *,
    draws: bool,
) -> None:
    plain = tmp_path / "plain"
    main(
        ["--output", str(plain), "--select", "fake/frequency"],
        data_dir=data_dir,
        discover=lambda: make_inventory(ADAPTERS, lambda *_: 2.0),
        read_commit=lambda: "abc",
    )
    tools = tmp_path / "bin"
    tools.mkdir()
    script = tools / "py-spy"
    script.write_text(
        _FAKE_PY_SPY.format(
            python=sys.executable,
            finished=finished,
            row=str(plain / "cases/001/row.json"),
            draws=draws,
        )
    )
    script.chmod(0o755)
    monkeypatch.setenv("PATH", str(tools))
    output, graph = tmp_path / "batch", tmp_path / "graphs" / "run.svg"

    code = main(
        ["--select", "fake", "--output", str(output), "--flame", str(graph)]
        + ["--workers", "3"],
        data_dir=data_dir,
        discover=lambda: pytest.fail("the profiled process loads the lab, not this"),
        read_commit=lambda: "abc",
    )

    assert code == expected
    assert graph.exists() is draws
    report = json.loads((output / "report.json").read_text())
    assert report["coverage"]["resolved"] == len(finished)
    assert json.loads((output / "batch.json").read_text())["workers"] == 3


def test_flame_without_py_spy_starts_nothing_and_names_the_install_command(
    tmp_path: Path,
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    output = tmp_path / "batch"
    code = main(
        ["--output", str(output), "--flame", str(tmp_path / "run.svg")],
        data_dir=data_dir,
        discover=lambda: pytest.fail("nothing may start without py-spy"),
        read_commit=lambda: "abc",
    )
    assert code == 1
    assert "uv tool install py-spy" in capsys.readouterr().err
    assert not output.exists()


def test_flame_never_replaces_an_existing_file(
    tmp_path: Path, data_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    graph = tmp_path / "run.svg"
    graph.write_text("an earlier graph")
    with pytest.raises(SystemExit) as raised:
        main(
            ["--output", str(tmp_path / "batch"), "--flame", str(graph)],
            data_dir=data_dir,
            read_commit=lambda: "abc",
        )
    assert raised.value.code == 2
    assert "run.svg" in capsys.readouterr().err
    assert graph.read_text() == "an earlier graph"
    assert not (tmp_path / "batch").exists()


def test_resume_keeps_a_failed_run_and_its_diagnostic_without_retrying(
    tmp_path: Path, data_dir: Path
) -> None:
    output = tmp_path / "batch"

    def measure(
        _case: WallTimeCase,
        _data_dir: Path,
        _telemetry: Path,
        attempt: Callable[[Run | FormErrors], None],
    ) -> None:
        attempt(FailedRun("ValueError('bad pulse')", lambda: True))

    def run(discover: Callable[[], Inventory], *options: str) -> int:
        return main(
            list(options),
            data_dir=data_dir,
            discover=discover,
            read_commit=lambda: "abc",
        )

    first = ("--output", str(output), "--select", "fake/frequency")
    assert run(lambda: Inventory(FREQUENCY, measure), *first) == 0

    def no_retry(*_args: object) -> None:
        pytest.fail("an already resolved Run must not be prepared")

    assert run(lambda: Inventory(FREQUENCY, no_retry), "--resume", str(output)) == 0
    [row] = json.loads((output / "report.json").read_text())["rows"]
    assert row["status"] == "run_failed"
    diagnostic = output / row["case_directory"] / row["failure_record"]
    assert json.loads(diagnostic.read_text())["reason"] == "ValueError('bad pulse')"


def test_stale_scene_is_unmeasured_and_resume_retries_it_after_adapter_returns(
    tmp_path: Path, data_dir: Path
) -> None:
    stale, active = "old-scout", "second-scout"
    write_scenes(
        data_dir,
        {"scene_id": stale, "adapter": "scan/retired", "basis": "kept workload"},
        {"scene_id": active, "adapter": "scan/current", "basis": "live workload"},
    )
    seen: list[str] = []

    def measure(case: WallTimeCase, _inputs: Path, _telemetry: Path) -> float:
        seen.append(case.adapter)
        return 2.0

    source = tmp_path / "source"

    def run(adapters: tuple[str, ...], *args: str) -> int:
        return main(
            list(args),
            data_dir=data_dir,
            discover=lambda: make_inventory(dict.fromkeys(adapters), measure),
            read_commit=lambda: "abc",
        )

    assert run(("scan/current",), "--output", str(source), "--select", "scan") == 3
    assert seen == ["scan/current"]
    report_path = source / "report.json"
    report = json.loads(report_path.read_text())
    missing, measured = report["rows"]
    assert (missing["scene_id"], missing["adapter"], missing["status"]) == (
        stale,
        "scan/retired",
        "missing_adapter",
    )
    assert "scan/retired" in missing["reason"] and "manifest" in missing["reason"]
    assert missing["started_at"] is None and missing["wall_s"] is None
    assert missing["wall_s_lower_bound"] is None and missing["case_directory"] is None
    assert measured["wall_s"] == 2.0
    assert report["coverage"] == {"resolved": 1, "selected": 2, "manifest": 2}
    report_path.unlink()
    assert (
        main(
            ["--report-only", "--output", str(source)],
            data_dir=tmp_path / "absent",
            discover=lambda: pytest.fail("report-only must not load the registry"),
        )
        == 3
    )
    assert json.loads(report_path.read_text()) == report

    assert run(("scan/current", "scan/retired"), "--resume", str(source)) == 0
    assert seen == ["scan/current", "scan/retired"]
    retried, kept = json.loads(report_path.read_text())["rows"]
    assert (retried["scene_id"], retried["wall_s"]) == (stale, 2.0)
    assert kept == measured
