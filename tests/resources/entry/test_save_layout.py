"""SaveLayout destinations and validation through the public entry facade."""

import re
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from zcu_tools.resources.entry import (
    ResultEntry,
    SaveContext,
    SaveLayout,
    WorkflowRoots,
    default_save_stem,
    new_run_id,
    workflow_roots,
)

from tests._filesystem import symlink_or_skip

MEASURED_AT = datetime(2026, 10, 6, 0, 30, tzinfo=timezone(timedelta(hours=8)))


def layout(database: Path, *, stem: str = "mux.t1_Q1+Q2 名稱", run_id: str = "run%id"):
    return SaveLayout.for_run(
        database, stem=stem, run_id=run_id, measured_at=MEASURED_AT
    )


def tree_bytes(root: Path) -> dict[Path, bytes]:
    """Snapshot synthetic published files to observe writes, not implementation state."""
    return {
        path.relative_to(root): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }


def test_run_files_have_fixed_places_under_the_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    saving = layout(Path("Database/entry"))
    name = "mux.t1_Q1+Q2 名稱_run%id"
    run = tmp_path / "Database/entry/runs" / name
    assert saving.data == run / "data.h5"
    assert saving.figure("analysis", "fit") == run / "figures/analysis_results_fit.png"
    assert saving.analysis("post_analysis") == run / "analysis/post_analysis.json"
    day = f"{MEASURED_AT.astimezone():%Y/%m/Data_%m%d}"
    assert saving.labber == tmp_path / f"Database/entry/Labber/{day}/{name}.hdf5"
    assert list(tmp_path.iterdir()) == []


def test_two_runs_with_one_stem_share_no_file(tmp_path: Path) -> None:
    first, second = layout(tmp_path, run_id="run-1"), layout(tmp_path, run_id="run-2")
    assert first.data != second.data
    assert first.labber != second.labber


UNSAFE = [
    "",
    ".",
    "..",
    "a/b",
    "a\\b",
    "a\x00b",
    "/absolute",
    "C:\\absolute",
    "C:drive",
    "\\anchor",
]


@pytest.mark.parametrize("value", UNSAFE)
def test_unsafe_names_are_rejected(tmp_path: Path, value: str) -> None:
    saving = layout(tmp_path)
    with pytest.raises(ValueError, match="stem"):
        layout(tmp_path, stem=value)
    with pytest.raises(ValueError, match="run_id"):
        layout(tmp_path, run_id=value)
    with pytest.raises(ValueError, match="artifact"):
        saving.figure(value, "fit")
    with pytest.raises(ValueError, match="figure name"):
        saving.figure("analysis", value)
    with pytest.raises(ValueError, match="analysis name"):
        saving.analysis(value)


def test_naive_measurement_time_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="measured_at"):
        SaveLayout.for_run(
            tmp_path, stem="t1", run_id="run", measured_at=datetime(2026, 10, 6, 2, 0)
        )


@pytest.mark.parametrize("offset", [0, 8, -5])
def test_run_id_converts_aware_time_to_utc(offset: int) -> None:
    at = datetime(2026, 10, 6, 2, 0, tzinfo=timezone(timedelta(hours=offset)))
    prefix = {0: "20261006T020000Z", 8: "20261005T180000Z", -5: "20261006T070000Z"}[
        offset
    ]
    assert re.fullmatch(prefix + r"-[0-9a-f]{6}", new_run_id(at=at))


def test_run_id_keeps_four_digit_years_for_early_aware_times() -> None:
    assert re.fullmatch(
        r"00010101T000000Z-[0-9a-f]{6}",
        new_run_id(at=datetime(1, 1, 1, tzinfo=timezone.utc)),
    )


def test_default_run_id_uses_current_utc_second() -> None:
    before = datetime.now(timezone.utc).replace(microsecond=0)
    run_id = new_run_id()
    after = datetime.now(timezone.utc).replace(microsecond=0)
    assert re.fullmatch(r"[0-9]{8}T[0-9]{6}Z-[0-9a-f]{6}", run_id)
    assert (
        before
        <= datetime.strptime(run_id[:16], "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
        <= after
    )


def test_naive_run_id_time_is_rejected() -> None:
    with pytest.raises(ValueError, match="at"):
        new_run_id(at=datetime(2026, 10, 6, 2, 0))


@pytest.mark.parametrize("reopen", [False, True])
def test_result_entry_exposes_readonly_exact_paths(
    entry: ResultEntry, entry_roots: tuple[Path, Path], reopen: bool
) -> None:
    results, database = entry_roots
    if reopen:
        entry = ResultEntry.open("entry", result_root=results, database_root=database)
    before = tree_bytes(results.parent)
    assert entry.result_path == results / "entry"
    assert entry.database_path == database / "entry"
    for attribute in ("result_path", "database_path"):
        with pytest.raises(AttributeError):
            setattr(entry, attribute, results / "elsewhere")
    assert tree_bytes(results.parent) == before


def test_workflow_roots_are_exact_and_do_not_publish(tmp_path: Path) -> None:
    roots = workflow_roots(
        result_path=tmp_path / "results" / "entry",
        database_path=tmp_path / "Database" / "entry",
        run_id="opaque_run%id",
        workflow="Synthetic/Workflow",
    )
    assert roots == WorkflowRoots(
        result=tmp_path
        / "results"
        / "entry"
        / "workflows"
        / "Synthetic_Workflow_opaque_run%id",
        database=tmp_path
        / "Database"
        / "entry"
        / "workflows"
        / "Synthetic_Workflow_opaque_run%id",
    )
    assert list(tmp_path.iterdir()) == []


def test_workflow_roots_resolve_relative_entry_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    roots = workflow_roots(
        result_path=Path("results/entry"),
        database_path=Path("Database/entry"),
        run_id="run",
        workflow="Synthetic/Workflow",
    )
    assert (
        roots.result
        == tmp_path / "results" / "entry" / "workflows" / "Synthetic_Workflow_run"
    )
    assert (
        roots.database
        == tmp_path / "Database" / "entry" / "workflows" / "Synthetic_Workflow_run"
    )
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "workflow", ["", ".", "..", "bad\\name", "bad\x00name", "C:drive"]
)
def test_workflow_roots_reject_unsafe_workflow_names(
    tmp_path: Path, workflow: str
) -> None:
    with pytest.raises(ValueError, match="workflow"):
        workflow_roots(
            result_path=tmp_path / "results/entry",
            database_path=tmp_path / "Database/entry",
            workflow=workflow,
            run_id="run",
        )
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("run_id", UNSAFE)
def test_workflow_roots_reject_unsafe_run_identity(tmp_path: Path, run_id: str) -> None:
    with pytest.raises(ValueError, match="run_id"):
        workflow_roots(
            result_path=tmp_path / "results" / "entry",
            database_path=tmp_path / "Database" / "entry",
            run_id=run_id,
            workflow="Synthetic/Workflow",
        )
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("root", ["results", "Database"])
@pytest.mark.parametrize(
    "relative_link", ["workflows", "workflows/Synthetic_Workflow_run"]
)
def test_workflow_roots_reject_symlink_escape_without_publishing(
    tmp_path: Path, root: str, relative_link: str
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "evidence").write_bytes(b"untouched")
    link = tmp_path / root / "entry" / relative_link
    link.parent.mkdir(parents=True)
    symlink_or_skip(link, outside, target_is_directory=True)
    before_names = {path.relative_to(tmp_path) for path in tmp_path.rglob("*")}
    before_contents = tree_bytes(tmp_path)
    with pytest.raises(ValueError, match="escapes"):
        workflow_roots(
            result_path=tmp_path / "results" / "entry",
            database_path=tmp_path / "Database" / "entry",
            run_id="run",
            workflow="Synthetic/Workflow",
        )
    assert {path.relative_to(tmp_path) for path in tmp_path.rglob("*")} == before_names
    assert tree_bytes(tmp_path) == before_contents


def test_a_default_file_name_joins_the_experiment_and_its_roles() -> None:
    roles = {"qubit": "Q1", "couplers": ["C1", "C2"], "unbound": ""}
    context = SaveContext(name="twotone/t1", point="p", roles=roles, cfg={})
    assert default_save_stem(context) == "twotone.t1_Q1-C1-C2"
    assert default_save_stem(replace(context, roles={})) == "twotone.t1"
