"""The wall-time CLI reports Run facts without executing a real experiment."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest
from pydantic import ValidationError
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


def test_main_keeps_committed_rows_when_interrupted_before_the_next_run(
    tmp_path: Path, data_dir: Path
) -> None:
    output = tmp_path / "output"

    def measure(case: WallTimeCase, _data_dir: Path, telemetry: Path) -> float:
        if case.adapter == "fake/power":
            committed = telemetry.parent.parent / "001" / "row.json"
            assert committed.is_file(), "previous row must already be on disk"
            raise KeyboardInterrupt
        assert case.adapter == "fake/frequency"
        return 5.0

    assert (
        main(
            ["--output", str(output)],
            data_dir=data_dir,
            discover=lambda: make_inventory(ADAPTERS, measure),
            read_commit=lambda: "abc",
        )
        == 3
    )
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert [(row["adapter"], row["status"]) for row in report["rows"]] == [
        ("fake/frequency", "missing_breakdown"),
        ("fake/power", "not_run"),
        ("other", "not_run"),
    ]
    assert report["coverage"]["resolved"] == 1
    assert report["coverage"]["selected"] == 3


def test_interrupted_run_has_a_persisted_start_but_no_measured_time(
    tmp_path: Path, data_dir: Path
) -> None:
    write_scenes(data_dir, *sorted(FREQUENCY))
    output = tmp_path / "output"
    cancelled = False

    class InterruptedRun:
        def start(self) -> RunObservation:
            start = json.loads((output / "cases/001/start.json").read_text())
            assert start["started_at"]
            return RunObservation(start["monotonic_s"], start["started_at"])

        def wait_until(
            self,
            _deadline: float,
            _interrupted: Callable[[], bool],
            *,
            idle: bool = False,
        ) -> RunObservation | None:
            raise KeyboardInterrupt

        def cancel(self) -> None:
            nonlocal cancelled
            cancelled = True

        def failure(self) -> str | None:
            pytest.fail("interruption cannot publish a terminal outcome")

        def result(self) -> object:
            pytest.fail("interruption cannot publish a result")

        def is_idle(self) -> bool:
            return False

    def measure(
        _case: WallTimeCase,
        _data_dir: Path,
        _telemetry: Path,
        attempt: Callable[[Run | FormErrors], None] | None = None,
    ) -> None:
        if attempt is None:
            raise KeyboardInterrupt
        attempt(InterruptedRun())

    assert (
        main(
            ["--output", str(output)],
            data_dir=data_dir,
            discover=lambda: Inventory(FREQUENCY, measure),
            read_commit=lambda: "abc",
        )
        == 3
    )
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    [row] = report["rows"]
    assert row["status"] == "incomplete"
    assert row["wall_s"] is None
    assert row["wall_s_lower_bound"] is None
    assert cancelled
    assert report["coverage"]["resolved"] == 0


def test_report_only_recovers_from_persisted_facts_after_a_hard_stop(
    tmp_path: Path, data_dir: Path
) -> None:
    output = tmp_path / "output"

    def measure(
        case: WallTimeCase,
        _data_dir: Path,
        _telemetry: Path,
        attempt: Callable[[Run | FormErrors], None],
    ) -> None:
        attempt(LostRun(6.0) if case.adapter == "fake/power" else CompletedRun(6.0))

    with pytest.raises(OSError, match="batch vanished"):
        main(
            ["--output", str(output)],
            data_dir=data_dir,
            discover=lambda: Inventory(ADAPTERS, measure),
            read_commit=lambda: "abc",
        )
    assert not (output / "report.json").exists()
    start = json.loads((output / "cases/002/start.json").read_text(encoding="utf-8"))

    assert (
        main(
            ["--report-only", "--output", str(output)],
            discover=lambda: pytest.fail("report-only must not discover experiments"),
            read_commit=lambda: pytest.fail(
                "report-only must use the batch's revision"
            ),
        )
        == 3
    )
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert report["commit"] == "abc"
    done, incomplete, unstarted = report["rows"]
    assert done["wall_s"] == 6.0
    assert incomplete["status"] == "incomplete"
    assert incomplete["started_at"] == start["started_at"]
    assert unstarted["status"] == "not_run"
    for row in (incomplete, unstarted):
        assert row["wall_s"] is None
        assert row["wall_s_lower_bound"] is None
    assert report["coverage"] == {"resolved": 1, "selected": 3, "manifest": 3}
    summary = (output / "summary.md").read_text(encoding="utf-8")
    assert "| fake/power | fake/power | — |" in summary
    assert "| other | other | — |" in summary


@pytest.mark.parametrize("recover", ["report-only", "resume"])
@pytest.mark.parametrize(
    ("corruption", "diagnostic"),
    [
        (None, "Invalid JSON"),
        ({"adapter": "other"}, "adapter"),
        ({"scene_id": "wrong-scout"}, "expected scene"),
        ({"status": "ok", "wall_s": None}, "wall_s"),
        ({"status": "missing_breakdown", "wall_s": None}, "wall_s"),
        ({"wall_s": -1.0}, "wall_s"),
        ({"wall_s": float("inf")}, "wall_s"),
        ({"wall_s": True}, "wall_s"),
    ]
    + [
        pytest.param({field: value}, field, id=f"{field}-{type(value).__name__}")
        for field in ("materialize_s", "core_s", "core_s_lower_bound")
        for value in ("181", True)
    ],
)
def test_invalid_row_journal_is_a_tool_error_not_a_usage_error(
    tmp_path: Path,
    data_dir: Path,
    recover: str,
    corruption: dict[str, object] | None,
    diagnostic: str,
) -> None:
    write_scenes(data_dir, *sorted(FREQUENCY))
    source = tmp_path / "original"

    def measure(_case: WallTimeCase, _data_dir: Path, _telemetry: Path) -> float:
        return 2.0

    def discover() -> Inventory:
        return make_inventory(FREQUENCY, measure)

    assert (
        main(
            ["--output", str(source)],
            data_dir=data_dir,
            discover=discover,
            read_commit=lambda: "abc",
        )
        == 0
    )
    journal = source / "cases/001/row.json"
    row = json.loads(journal.read_text(encoding="utf-8"))
    journal.write_text(
        "not JSON" if corruption is None else json.dumps(row | corruption),
        encoding="utf-8",
    )
    (source / "report.json").unlink()
    argv = (
        ["--report-only", "--output", str(source)]
        if recover == "report-only"
        else ["--resume", str(source)]
    )
    with pytest.raises(ValueError, match=diagnostic):
        main(
            argv,
            data_dir=data_dir,
            discover=discover,
            read_commit=lambda: "abc",
        )
    assert not (source / "report.json").exists()


@pytest.mark.parametrize("version", [{}, {"format_version": 4}], ids=["cases", "v4"])
def test_report_only_tells_legacy_batches_to_use_their_original_commit(
    tmp_path: Path, version: dict[str, int]
) -> None:
    (tmp_path / "batch.json").write_text(
        json.dumps(
            {
                **version,
                "commit": "prior-revision",
                "inputs": {},
                "cases": {"fake/power": "cases/001"},
                "adapters": {"fake/power": None},
                "guides": [],
            }
        )
    )
    with pytest.raises(ValueError, match=r"Legacy.*--report-only.*prior-revision"):
        main(["--report-only", "--output", str(tmp_path)], data_dir=tmp_path / "absent")
    assert not (tmp_path / "report.json").exists()


def test_report_only_rejects_a_journal_without_core_fields(
    tmp_path: Path,
    data_dir: Path,
) -> None:
    write_scenes(data_dir, *sorted(FREQUENCY))
    output = tmp_path / "original"
    assert (
        main(
            ["--output", str(output)],
            data_dir=data_dir,
            discover=lambda: make_inventory(FREQUENCY, lambda *_: 2.0),
            read_commit=lambda: "abc",
        )
        == 0
    )
    journal = output / "cases/001/row.json"
    row = json.loads(journal.read_text())
    for field in ("materialize_s", "core_s", "core_s_lower_bound"):
        row.pop(field, None)
    journal.write_text(json.dumps(row))
    (output / "report.json").unlink()
    (output / "summary.md").unlink()

    with pytest.raises(ValidationError, match="core_s_lower_bound"):
        main(["--report-only", "--output", str(output)])
    assert not (output / "report.json").exists()
    assert not (output / "summary.md").exists()


@pytest.mark.parametrize(
    ("selection", "settled_idle", "expected_exit"),
    [("fake", True, 0), ("fake", False, 3), ("fake/frequency", False, 0)],
)
def test_failed_run_is_journaled_before_idle_check_and_never_timed(
    tmp_path: Path,
    data_dir: Path,
    selection: str,
    expected_exit: int,
    *,
    settled_idle: bool,
) -> None:
    output = tmp_path / "output"
    reason = "ValueError('envelope upload exceeded the buffer')"
    failed_at = "2026-11-21T00:00:07+00:00"
    dispatched: list[str] = []

    def check_idle(location: Path) -> bool:
        committed = json.loads((location / "row.json").read_text())
        assert committed["status"] == "run_failed"
        diagnostic = location / committed["failure_record"]
        assert json.loads(diagnostic.read_text())["reason"] == reason
        return settled_idle

    def measure(
        case: WallTimeCase,
        _data_dir: Path,
        telemetry: Path,
        attempt: Callable[[Run | FormErrors], None],
    ) -> None:
        dispatched.append(case.adapter)
        if case.adapter == "fake/frequency":
            attempt(FailedRun(reason, lambda: check_idle(telemetry.parent)))
        else:
            attempt(CompletedRun(2.0))

    code = main(
        ["--output", str(output), "--select", selection],
        data_dir=data_dir,
        discover=lambda: Inventory(ADAPTERS, measure),
        read_commit=lambda: "abc",
    )

    assert code == expected_exit
    assert dispatched == (
        ["fake/frequency", "fake/power"] if settled_idle else ["fake/frequency"]
    )
    report = json.loads((output / "report.json").read_text())
    failed, *following = report["rows"]
    assert failed["status"] == "run_failed"
    assert failed["reason"] == reason
    assert failed["started_at"] == "2026-11-21T00:00:00+00:00"
    assert failed["finished_at"] == failed_at
    assert failed["wall_s"] is None and failed["wall_s_lower_bound"] is None
    assert [row["status"] for row in following] == (
        ["missing_breakdown" if settled_idle else "not_run"]
        if selection == "fake"
        else []
    )
    assert report["coverage"]["resolved"] == (2 if settled_idle else 1)
    summary = (output / "summary.md").read_text()
    assert f"Runs: {int(settled_idle)} timed, 0 timeout, 1 run_failed." in summary
    assert "Core 超標（實測）: —" in summary


def test_summary_groups_identical_diagnostics_and_lists_each_failure_record(
    tmp_path: Path, data_dir: Path
) -> None:
    output = tmp_path / "output"
    shared = "ValueError('upload limit | 8')"
    distinct = "ValueError('upload limit | 16')"

    def measure(
        case: WallTimeCase,
        _data_dir: Path,
        _telemetry: Path,
        attempt: Callable[[Run | FormErrors], None],
    ) -> None:
        reason = distinct if case.adapter == "fake/power" else shared
        attempt(FailedRun(reason, lambda: True))

    assert (
        main(
            ["--output", str(output)],
            data_dir=data_dir,
            discover=lambda: Inventory(ADAPTERS, measure),
            read_commit=lambda: "abc",
        )
        == 0
    )

    summary = (output / "summary.md").read_text()
    failures = summary.split("Run failures:\n", 1)[1]
    assert failures.count(shared) == 1
    assert failures.count(distinct) == 1
    groups = ("\n" + failures).split("\n- ")[1:]
    rows = json.loads((output / "report.json").read_text())["rows"]
    for row in rows:
        [group] = [group for group in groups if row["reason"] in group]
        record = Path(row["case_directory"]) / row["failure_record"]
        assert f"`{row['adapter']}`" in group
        assert f"`{record.as_posix()}`" in group
        assert json.loads((output / record).read_text())["reason"] == row["reason"]


@pytest.mark.parametrize("seconds", ["179.9", "nan", "inf", "-inf", "2147483.648"])
def test_main_rejects_an_invalid_row_deadline_before_discovery(seconds: str) -> None:
    def unexpected_discovery() -> Inventory:
        pytest.fail("invalid deadline must fail before experiment discovery or Run")

    with pytest.raises(SystemExit) as raised:
        main([f"--row-timeout={seconds}"], discover=unexpected_discovery)
    assert raised.value.code == 2


def test_main_rejects_zero_workers_before_discovery() -> None:
    def unexpected_discovery() -> Inventory:
        pytest.fail("invalid worker count must fail before experiment discovery or Run")

    with pytest.raises(SystemExit) as raised:
        main(["--workers", "0"], discover=unexpected_discovery)
    assert raised.value.code == 2


def test_main_selects_exact_experiment(tmp_path: Path, data_dir: Path) -> None:
    output = tmp_path / "output"

    def measure(case: WallTimeCase, _data_dir: Path, _telemetry: Path) -> float:
        assert case.adapter == "fake/frequency"
        return 5.0

    assert (
        main(
            [
                "--select",
                "fake/frequency",
                "--row-timeout",
                "180",
                "--output",
                str(output),
            ],
            data_dir=data_dir,
            discover=lambda: make_inventory(ADAPTERS, measure),
            read_commit=lambda: "abc",
        )
        == 0
    )
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert [row["adapter"] for row in report["rows"]] == ["fake/frequency"]


def test_main_selects_scenes_before_adapter_families_and_keeps_same_adapter_runs(
    tmp_path: Path, data_dir: Path
) -> None:
    write_scenes(
        data_dir,
        {
            "scene_id": "fake",
            "adapter": "fake/frequency",
            "basis": "narrow scout",
            "overrides": [{"path": ["freq", "n"], "value": 3, "basis": "short scan"}],
        },
        {
            "scene_id": "wide",
            "adapter": "fake/frequency",
            "basis": "wide scout",
            "overrides": [{"path": ["freq", "n"], "value": 9, "basis": "longer scan"}],
        },
    )
    seen: list[object] = []

    def measure(case: WallTimeCase, _inputs: Path, _telemetry: Path) -> float:
        seen.append((case.adapter, case.overrides.get(("freq", "n"))))
        return 2.0

    def run(output: Path, *args: str) -> list[tuple[str, str]]:
        assert (
            main(
                ["--output", str(output), *args],
                data_dir=data_dir,
                discover=lambda: make_inventory(ADAPTERS, measure),
                read_commit=lambda: "abc",
            )
            == 0
        )
        report = json.loads((output / "report.json").read_text())
        return [(row["scene_id"], row["adapter"]) for row in report["rows"]]

    assert run(tmp_path / "exact", "--select", "fake") == [("fake", "fake/frequency")]
    assert run(tmp_path / "all") == [
        ("fake", "fake/frequency"),
        ("wide", "fake/frequency"),
    ]
    assert seen == [("fake/frequency", 3), ("fake/frequency", 3), ("fake/frequency", 9)]


def test_select_merges_family_with_overlapping_exact_scene(
    tmp_path: Path, data_dir: Path
) -> None:
    write_scenes(
        data_dir,
        "narrow",
        {
            "scene_id": "wide",
            "adapter": "scan/frequency",
            "basis": "wide scout",
        },
        {
            "scene_id": "survey",
            "adapter": "scan/power",
            "basis": "power map",
        },
    )
    ran: list[str] = []

    def measure(case: WallTimeCase, _inputs: Path, _telemetry: Path) -> float:
        ran.append(case.scene_id)
        return 4.0

    output = tmp_path / "output"
    assert (
        main(
            ["--select", "wide", "--select", "scan", "--output", str(output)],
            data_dir=data_dir,
            discover=lambda: make_inventory(
                {"scan/frequency", "scan/power", "narrow"}, measure
            ),
            read_commit=lambda: "abc",
        )
        == 0
    )
    assert ran == ["survey", "wide"]


def test_main_retains_unresolved_form_fields_and_slots_in_their_row(
    tmp_path: Path, data_dir: Path
) -> None:
    write_scenes(data_dir, "fake/blocked", "fake/frequency")

    def measure(
        case: WallTimeCase, _data_dir: Path, _telemetry: Path
    ) -> float | FormErrors:
        if case.adapter == "fake/blocked":
            return FormErrors(
                {
                    ("drive",): "Missing slot $q.module.drive",
                    ("scan", "stop"): "Field required",
                }
            )
        return 4.0

    output = tmp_path / "output"
    assert (
        main(
            ["--output", str(output)],
            data_dir=data_dir,
            discover=lambda: make_inventory(FREQUENCY | {"fake/blocked"}, measure),
            read_commit=lambda: "abc",
        )
        == 0
    )
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    blocked, measured = report["rows"]
    assert blocked["status"] == "missing_defaults"
    assert (
        blocked["reason"]
        == "drive: Missing slot $q.module.drive; scan.stop: Field required"
    )
    assert blocked["wall_s"] is None and blocked["evolve_s"] is None
    assert measured["wall_s"] == 4.0


@pytest.mark.parametrize(
    ("failure", "expected"),
    [("setup", OSError), ("read", FileNotFoundError), ("telemetry", ValidationError)],
)
def test_main_propagates_non_experiment_failures(
    tmp_path: Path, data_dir: Path, failure: str, expected: type[Exception]
) -> None:
    write_scenes(data_dir, *sorted(FREQUENCY))

    def measure(_case: WallTimeCase, _data_dir: Path, telemetry: Path) -> float:
        if failure == "setup":
            raise OSError("simulation setup failed")
        if failure == "read":
            telemetry.rmdir()
        else:
            (telemetry / "routing-broken.jsonl").write_text(
                "not a record", encoding="utf-8"
            )
        return 4.0

    output = tmp_path / "output"
    with pytest.raises(expected):
        main(
            ["--output", str(output)],
            data_dir=data_dir,
            discover=lambda: make_inventory(FREQUENCY, measure),
            read_commit=lambda: "abc",
        )
    assert not (output / "report.json").exists()


def test_main_keeps_run_wall_when_telemetry_is_missing(
    tmp_path: Path, data_dir: Path
) -> None:
    write_scenes(data_dir, *sorted(FREQUENCY))
    output = tmp_path / "output"

    def measure(_case: WallTimeCase, _data_dir: Path, _telemetry: Path) -> float:
        return 3.0

    assert (
        main(
            ["--output", str(output)],
            data_dir=data_dir,
            discover=lambda: make_inventory(FREQUENCY, measure),
            read_commit=lambda: "abc",
        )
        == 0
    )

    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    [row] = report["rows"]
    assert row["status"] == "missing_breakdown"
    assert row["wall_s"] == 3.0
    assert row["acquires"] == 0
    assert all(
        row[key] is None
        for key in (
            "compile_s",
            "model_s",
            "evolve_s",
            "readout_s",
            "materialize_s",
            "core_s",
            "core_s_lower_bound",
            "remainder_s",
        )
    )
    assert "| fake/frequency | 3.000 | — | — | — | — | — | — | — | 0 | 分項缺 |" in (
        output / "summary.md"
    ).read_text(encoding="utf-8")
