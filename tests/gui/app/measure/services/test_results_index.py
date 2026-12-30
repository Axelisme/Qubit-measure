"""Which saved runs the index lists, what it reads from them, and what it refuses."""

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from threading import Event

import h5py
import pytest
from qtpy.QtCore import QTimer
from qtpy.QtWidgets import QApplication
from zcu_tools.datafile import JsonObject
from zcu_tools.gui.app.measure.services.results_index import (
    ResultEntryBatch,
    ResultsIndex,
    ResultsScanCancelled,
    scan_results,
)
from zcu_tools.gui.app.measure.services.results_index_owner import (
    ResultsIndexOwner,
    ResultsScanState,
)
from zcu_tools.gui.session.adapters.manual_owner_scheduler import ManualOwnerScheduler

from tests.gui._qt_waits import qt_until
from tests.gui.app.measure._directory_link import link_directory, unlink_directory_link
from tests.gui.app.measure._offline_app import offline_controller
from tests.gui.app.measure._saved_runs import CFG, SUMMARY, save_run, write_native

from ._workflow_harness import DeferredBackground

_FIGURE = {"plot.png": b"saved picture"}
_ANALYSIS = {"summary": SUMMARY, "parameters": {"n_iter": 12}}


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """Entries alpha and beta with runs one and two, and one run with a figure only."""
    for entry in ("alpha", "beta"):
        save_run(tmp_path, entry, "one", point="p1", figures=_FIGURE)
        save_run(tmp_path, entry, "two", point="p2", figures=_FIGURE)
    figures = tmp_path / "Database/orphan/runs/bare/figures"
    figures.mkdir(parents=True)
    (figures / "only.png").write_bytes(b"orphan picture")
    return tmp_path


def _redirect(source: Path, target: Path) -> None:
    """Move source to target and leave a link to it behind."""
    source.rename(target)
    link_directory(source, target)


def _reads(index: ResultsIndex, key: str) -> dict[str, Callable[[], object]]:
    return {
        "figure": lambda: index.read_figure(key, "plot.png"),
        "status": lambda: index.stat_figure(key, "plot.png"),
        "analysis": lambda: index.read_analysis(key, "analysis.json"),
        "metadata": lambda: index.read_metadata(key),
        "cfg": lambda: index.read_cfg(key),
        "data": lambda: index.checked_data_path(key),
    }


def test_a_run_is_described_by_its_own_file(tmp_path: Path) -> None:
    run = save_run(tmp_path, "alpha", "directory-name", point="p1", figures=_FIGURE)
    saved: JsonObject = {
        "run_id": "saved-id",
        "experiment": "deleted/experiment",
        "started_at": "2026-10-21T01:00:00+00:00",
        "snapshot": {"entry_name": "elsewhere", "point": "old", "roles": {"r": "Q9"}},
        "field_from_the_future": True,
    }
    write_native(run, metadata=saved, cfg=CFG)
    before = {path: path.stat().st_mtime_ns for path in tmp_path.rglob("*")}
    index = scan_results(tmp_path)
    [row] = index.runs
    assert (row.key, row.entry) == ("alpha/directory-name", "alpha")
    assert (row.run_id, row.experiment) == ("saved-id", "deleted/experiment")
    assert (row.point, row.roles) == ("old", {"r": "Q9"})
    assert row.at == datetime(2026, 10, 21, 1, tzinfo=UTC)
    assert (row.run_path, row.data_path) == (run, run / "data.h5")
    assert row.figure_paths == (run / "figures/plot.png",)
    assert row.analysis_paths == (run / "analysis/analysis.json",)
    assert not row.issues and not index.issues
    assert index.read_metadata(row.key) == saved
    assert index.read_cfg(row.key) == CFG
    assert index.read_analysis(row.key, "analysis.json") == _ANALYSIS
    assert index.read_figure(row.key, "plot.png") == b"saved picture"
    # Identity, roles, cfg and analysis can all be searched; the directory cannot.
    for text in ("ALPHA", "saved-id", "deleted/", "q9", "ReadoutCfg", " q2 ", "n_iter"):
        assert row.matches_search(text), text
    assert not row.matches_search("directory-name")
    after = {path: path.stat().st_mtime_ns for path in tmp_path.rglob("*")}
    assert after == before, "Browsing writes nothing"


def _other_format(run: Path) -> None:
    with h5py.File(run / "data.h5", "r+") as file:
        file.attrs["format_version"] = "3.0"


@pytest.mark.parametrize(
    ("damage", "experiment", "issues", "searchable"),
    [
        (lambda run: (run / "data.h5").unlink(), None, [], False),
        (
            lambda run: (run / "data.h5").write_bytes(b"broken"),
            None,
            ["data.h5: ", "data.h5: cfg: "],
            False,
        ),
        (_other_format, None, ["format_version", "format_version"], False),
        (lambda run: write_native(run, cfg=CFG), None, ["'metadata' not found"], True),
        (
            lambda run: write_native(run, metadata={"experiment": "t1"}),
            "t1",
            ["cfg: "],
            False,
        ),
        (
            lambda run: write_native(run, metadata={"experiment": ["t1"]}, cfg=CFG),
            None,
            ["experiment"],
            True,
        ),
        (lambda run: write_native(run, metadata={}, cfg=CFG), None, [], True),
    ],
    ids=[
        "no data.h5",
        "broken data.h5",
        "other format",
        "no metadata",
        "no cfg",
        "wrong metadata",
        "empty metadata",
    ],
)
def test_damaged_files_hide_only_what_they_held(
    project: Path,
    damage: Callable[[Path], object],
    experiment: str | None,
    issues: list[str],
    searchable: bool,
) -> None:
    data = project / "Database/alpha/runs/one/data.h5"
    damage(data.parent)
    bad = data.parent / "analysis/bad.json"
    bad.write_text("{", encoding="utf-8")
    index = scan_results(project)
    row = index.get_run("alpha/one")
    assert (row.experiment, row.run_id, row.point, row.at) == (experiment, *[None] * 3)
    assert row.data_path == (data if data.exists() else None)
    expected = [*issues, f"{bad}: "]
    assert len(row.issues) == len(expected)
    assert all(part in issue for part, issue in zip(expected, row.issues, strict=True))
    assert row.matches_search("ReadoutCfg") is searchable
    assert row.matches_search("n_iter")
    assert index.read_figure(row.key, "plot.png") == b"saved picture"
    assert index.read_analysis(row.key, "analysis.json") == _ANALYSIS
    with pytest.raises(ValueError, match="bad.json"):
        index.read_analysis(row.key, "bad.json")
    assert len(index.runs) == 5
    assert not any(other.issues for other in index.runs if other != row)


@pytest.mark.parametrize("fault", ["missing", "dangling", "file", "unreadable"])
def test_a_missing_database_is_empty_and_a_broken_one_says_why(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    root = tmp_path / "Database"
    if fault == "dangling":
        target = tmp_path / "target"
        target.mkdir()
        link_directory(root, target)
        target.rmdir()
    elif fault == "file":
        root.write_text("not a directory", encoding="utf-8")
    elif fault == "unreadable":
        root.mkdir()

        def deny(path: Path) -> None:
            raise PermissionError(f"cannot list {path}")

        monkeypatch.setattr("os.scandir", deny)
    # A scoped scan must not turn an inaccessible directory into an empty one.
    index = scan_results(tmp_path, entries=("alpha",))
    assert not index.runs
    assert [(issue.entry, issue.path) for issue in index.issues] == (
        [] if fault == "missing" else [(None, root)]
    )
    reason = {"dangling": "directory target", "file": "Not a directory"}
    if fault != "missing":
        assert reason.get(fault, "cannot list") in index.issues[0].reason


@pytest.mark.parametrize("place", ["alpha", "alpha/runs", "alpha/runs/one"])
def test_a_directory_linked_outside_is_reported_and_not_followed(
    project: Path, place: str
) -> None:
    source = project / "Database" / place
    _redirect(source, project / "outside")
    index = scan_results(project)
    [issue] = index.issues
    assert (issue.entry, issue.path) == ("alpha", source)
    assert "escapes indexed root" in issue.reason
    kept = {"alpha/two"} if place.endswith("one") else set()
    others = {"beta/one", "beta/two", "orphan/bare"}
    assert {run.key for run in index.runs} == kept | others
    assert not any(run.issues for run in index.runs)


@pytest.mark.parametrize(
    "member", ["data.h5", "figures", "analysis", "figures/plot.png"]
)
@pytest.mark.parametrize("fault", ["outside", "wrong kind"])
def test_an_unusable_member_is_left_out_of_a_run_that_stays_listed(
    project: Path, member: str, fault: str
) -> None:
    source = project / "Database/alpha/runs/one" / member
    source.rename(project / "outside")
    if fault == "outside":
        source.symlink_to(project / "outside")
    elif source.suffix:
        source.mkdir()
    else:
        source.write_text("not a directory", encoding="utf-8")
    index = scan_results(project)
    row = index.get_run("alpha/one")
    assert (row.data_path is None) == (member == "data.h5")
    assert (not row.figure_paths) == member.startswith("figures")
    assert (not row.analysis_paths) == (member == "analysis")
    if fault == "outside" or not source.suffix:
        [issue] = row.issues
        assert issue.startswith(f"{source}: ")
        assert ("escapes indexed root" in issue) == (fault == "outside")
    assert len(index.runs) == 5 and not index.issues


def test_links_inside_a_run_are_followed(project: Path) -> None:
    figures = project / "Database/alpha/runs/one/figures"
    figures.rename(figures.with_name("saved"))
    (figures.with_name("saved") / "alias.png").symlink_to("plot.png")
    figures.symlink_to("saved", target_is_directory=True)
    index = scan_results(project)
    row = index.get_run("alpha/one")
    assert [path.name for path in row.figure_paths] == ["alias.png", "plot.png"]
    assert index.read_figure(row.key, "alias.png") == b"saved picture"
    assert not row.issues


@pytest.mark.parametrize(
    ("place", "reason"),
    [
        ("Database", "Database source changed.*Restart Measure GUI"),
        ("Database/alpha", "escapes indexed root"),
        ("Database/alpha/runs", "escapes indexed root"),
        ("Database/alpha/runs/one", "escapes indexed root"),
    ],
)
def test_an_index_refuses_every_read_after_its_folders_were_swapped(
    project: Path, place: str, reason: str
) -> None:
    index = scan_results(project)
    _redirect(project / place, project / "outside")
    for name, read in _reads(index, "alpha/one").items():
        with pytest.raises(ValueError, match=reason):
            pytest.fail(f"{name}: {read()}")


def test_an_index_refuses_members_it_did_not_list_or_that_moved(project: Path) -> None:
    index = scan_results(project)
    run = project / "Database/alpha/runs/one"
    (run / "figures/late.png").write_bytes(b"saved after the scan")
    for selector in ("../data.h5", str(run / "figures/plot.png"), "late.png"):
        with pytest.raises(KeyError, match="unknown figure selector"):
            index.read_figure("alpha/one", selector)
        with pytest.raises(KeyError, match="unknown analysis selector"):
            index.read_analysis("alpha/one", selector)
    with pytest.raises(KeyError, match="unknown run key"):
        index.get_run("alpha/../alpha/one")
    with pytest.raises(FileNotFoundError):
        index.checked_data_path("orphan/bare")
    for member in ("figures/plot.png", "analysis/analysis.json", "data.h5"):
        (run / member).rename(project / "outside")
        (run / member).symlink_to(project / "outside")
    for name, read in _reads(index, "alpha/one").items():
        with pytest.raises(ValueError, match="escapes indexed root"):
            pytest.fail(f"{name}: {read()}")
    with pytest.raises(ValueError, match="bound Database"):
        ResultsIndex(index.project_root, index.runs)


def test_a_linked_database_stays_bound_while_the_link_moves(project: Path) -> None:
    checkout = project / "checkout"
    checkout.mkdir()
    link = checkout / "Database"
    link_directory(link, project / "Database")
    save_run(project / "other", "alpha", "one", figures={"plot.png": b"other"})

    def retarget(batch: ResultEntryBatch) -> None:
        if batch.entry == "alpha":
            unlink_directory_link(link)
            link_directory(link, project / "other/Database")

    index = scan_results(checkout, on_entry=retarget)
    assert index.runs == scan_results(project).runs and not index.issues
    with pytest.raises(ValueError, match="Database source changed"):
        index.read_figure("alpha/one", "plot.png")
    assert scan_results(checkout).read_figure("alpha/one", "plot.png") == b"other"


def test_each_entry_is_delivered_before_the_next_is_scanned(project: Path) -> None:
    database = project / "Database"
    (database / "loose.txt").write_text("not an entry", encoding="utf-8")
    _redirect(database / "orphan", project / "outside")
    batches: list[ResultEntryBatch] = []

    def record(batch: ResultEntryBatch) -> None:
        batches.append(batch)
        (database / "beta/runs/late").mkdir(exist_ok=True)

    index = scan_results(project, on_entry=record)
    assert [(b.entry, b.completed_entries, b.total_entries) for b in batches] == [
        ("alpha", 1, 3),
        ("beta", 2, 3),
        ("orphan", 3, 3),
    ]
    assert index.runs == tuple(run for batch in batches for run in batch.runs)
    assert "beta/late" in {run.key for run in batches[1].runs}
    assert index.issues == batches[2].issues and len(index.issues) == 1
    scoped = scan_results(project, entries=("beta", "loose.txt", "absent"))
    assert {run.entry for run in scoped.runs} == {"beta"}
    assert not scoped.issues
    with pytest.raises(ValueError, match="entry"):
        scan_results(project, entries=("../elsewhere",))


def test_a_folder_swapped_during_the_scan_ends_reads_below_it(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs = project / "Database/alpha/runs"
    opened: list[Path] = []
    open_file = h5py.File

    def swap_after_first(path: Path, mode: str) -> h5py.File:
        file = open_file(path, mode)
        if not opened:
            _redirect(runs, project / "outside")
        opened.append(path)
        return file

    # Entry callbacks cannot act between two reads of the same entry.
    monkeypatch.setattr(h5py, "File", swap_after_first)
    index = scan_results(project, entries=("alpha",))
    assert opened == [runs / "one/data.h5"]
    [row] = index.runs
    assert row.analysis_paths == () and row.figure_paths == ()
    assert [issue.path for issue in index.issues] == [runs / "two"]


def test_watchers_see_each_entry_and_then_the_whole_index(project: Path) -> None:
    background, scheduler = DeferredBackground(), ManualOwnerScheduler()
    owner = ResultsIndexOwner(project, background, scheduler)
    states: list[ResultsScanState] = []
    owner.watch(states.append)
    background.execute()
    assert scheduler.pump_once()
    late: list[ResultsScanState] = []
    owner.watch(late.append)()
    first = states[-1].index
    assert first.read_figure("alpha/one", "plot.png") == b"saved picture"
    scheduler.pump_all()
    assert [(s.phase, s.completed_entries, s.total_entries) for s in states] == [
        ("indexing", 0, None),
        ("indexing", 1, 3),
        ("indexing", 2, 3),
        ("indexing", 3, 3),
        ("ready", 3, 3),
    ]
    assert states[-1].index.runs[:2] == first.runs
    assert late == [states[1]], "An ended watch hears nothing more"


def test_closing_the_app_stops_the_scan_after_the_read_in_flight(
    qapp: QApplication, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    held, release = Event(), Event()
    opened: list[Path] = []
    open_file = h5py.File

    def hold_third(path: Path, mode: str) -> h5py.File:
        opened.append(path)
        if len(opened) == 3:
            held.set()
            assert release.wait(timeout=15)
        return open_file(path, mode)

    monkeypatch.setattr(h5py, "File", hold_third)
    ctrl = offline_controller(project)
    states: list[ResultsScanState] = []
    ctrl.watch_results_index(states.append)
    try:
        qt_until(held.is_set, label="scan paused inside the second entry")
        assert ctrl.active_operation_count() == 0
        # Only the drain inside close() runs this, after it asked the scan to stop.
        QTimer.singleShot(0, release.set)
    finally:
        ctrl.close()
    assert release.is_set() and len(opened) == 3
    assert states[-1].phase in ("indexing", "cancelled")
    assert {run.entry for run in states[-1].index.runs} <= {"alpha"}


def test_a_cancelled_scan_never_publishes_a_partial_entry(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stop = Event()
    batches: list[ResultEntryBatch] = []
    open_file = h5py.File

    def stop_in_beta(path: Path, mode: str) -> h5py.File:
        if "beta" in path.parts:
            stop.set()
        return open_file(path, mode)

    monkeypatch.setattr(h5py, "File", stop_in_beta)
    with pytest.raises(ResultsScanCancelled):
        scan_results(project, on_entry=batches.append, cancelled=stop.is_set)
    assert [batch.entry for batch in batches] == ["alpha"]
