"""Project result queries preserve historical facts and restrict file access."""

from datetime import datetime, timezone
from pathlib import Path
from threading import Event
from uuid import uuid4

import h5py
import pytest
from zcu_tools.datafile import ContainerAttrs, ContainerV4, JsonObject, save_v4
from zcu_tools.experiment.metadata import RunMetadata, RunSnapshot, SoftwareProvenance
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
from zcu_tools.resources.entry import (
    AcquiredPayload,
    LedgerEvent,
    ResultEntry,
    SavedOutput,
    SavedPayload,
    SaveLayout,
)

from tests.gui.app.measure._directory_link import link_directory, unlink_directory_link

from ._workflow_harness import DeferredBackground

_RUN1 = "20261023T010000Z-aaaaaa"
_RUN2 = "20261023T020000Z-bbbbbb"
_RUN3 = "20261023T030000Z-cccccc"
_AT = "2026-10-23T01:05:00Z"
_CFG: JsonObject = {
    "values": {"readout": {"tones": [{"label": "Q1"}, {"label": "Q2"}]}},
    "cfg_type": "SyntheticCfg",
    "schema_version": "1.0",
}
_ANALYSIS: JsonObject = {
    "format": "zcu.analysis-result",
    "format_version": "1.0",
    "pane": "analysis",
    "parameters": {},
    "summary": {"Q2": {"frequency": 5100.0}},
}


def _layout(root: Path, entry: str, experiment: str, run_id: str) -> SaveLayout:
    return SaveLayout(
        result_path=root / "result" / entry,
        database_path=root / "Database" / entry,
        stem=experiment.replace("/", "_") + "_" + run_id,
        point=None,
        saved_at=datetime(2026, 10, 23, tzinfo=timezone.utc),
    )


def _native(run: Path, entry: str, run_id: str, point: str) -> None:
    metadata = RunMetadata(
        run_id=run_id,
        experiment="mux/readout",
        started_at="2026-10-23T01:00:00Z",
        finished_at=None,
        completion="unknown",
        snapshot=RunSnapshot(entry_name=entry, point=point, roles={"qubit": "Q1"}),
        provenance=SoftwareProvenance(
            software_versions={},
            git_commit=None,
            git_dirty=None,
            qick_version=None,
            soc_fingerprint=None,
            hostname=None,
        ),
    )
    save_v4(
        run / "data.h5",
        ContainerV4(
            vars={},
            docs={"metadata": metadata.model_dump(mode="json"), "cfg": _CFG},
            groups={},
            attrs=ContainerAttrs("4.0", "synthetic-results", None, {}),
        ),
    )


def _acquired(entry: ResultEntry, run_id: str) -> None:
    entry.ledger.append(
        LedgerEvent(
            id=str(uuid4()),
            kind="acquired",
            at=_AT,
            origin="notebook",
            payload=AcquiredPayload(
                run_id=run_id,
                experiment="ledger/readout",
                point="ledger-point",
                roles={"qubit": "Q9"},
            ),
        )
    )


def _saved_figure(entry: ResultEntry, run: Path, run_id: str) -> None:
    entry.ledger.append(
        LedgerEvent(
            id=str(uuid4()),
            kind="saved",
            at=_AT,
            origin="notebook",
            payload=SavedPayload(
                run_id=run_id,
                outputs=(
                    SavedOutput(
                        artifact="results",
                        member="figure",
                        format="png",
                        path=str(run / "figures/readout.png"),
                        status="saved",
                    ),
                ),
            ),
        )
    )


@pytest.fixture
def project(tmp_path: Path) -> Path:
    for name in ("alpha", "beta"):
        for run_id, point in ((_RUN1, "p1"), (_RUN2, "p2")):
            run = _layout(tmp_path, name, "mux/readout", run_id).run_path
            (run / "figures").mkdir(parents=True)
            (run / "figures" / "readout.png").write_bytes(b"\x89PNG\r\n\x1a\nsynthetic")
            (run / "analysis").mkdir()
            (run / "analysis" / "analysis.json").write_text(
                '{"format":"zcu.analysis-result","format_version":"1.0",'
                '"pane":"analysis","parameters":{},'
                '"summary":{"Q2":{"frequency":5100.0}}}',
                encoding="utf-8",
            )
            _native(run, name, run_id, point)
    orphan = _layout(tmp_path, "orphan", "unknown", _RUN3).run_path
    (orphan / "figures").mkdir(parents=True)
    (orphan / "figures" / "only.png").write_bytes(b"orphan PNG")
    # Browsing must not recreate sidecars left by fixture writes.
    for lock in tmp_path.rglob("*.lock"):
        lock.unlink()
    return tmp_path


@pytest.fixture
def project_with_ledger(project: Path) -> Path:
    entry = ResultEntry.create(
        "alpha", result_root=project / "result", database_root=project / "Database"
    )
    _acquired(entry, _RUN1)
    _saved_figure(
        entry, _layout(project, "alpha", "mux/readout", _RUN1).run_path, _RUN1
    )
    return project


def test_linked_database_matches_a_physical_project_without_writes(
    project: Path,
) -> None:
    database = project / "Database"
    physical = scan_results(project)
    checkout = project / "checkout"
    checkout.mkdir()
    link_directory(checkout / "Database", database)

    def saved_files() -> dict[Path, bytes | None]:
        return {
            path: path.read_bytes() if path.is_file() else None
            for path in database.rglob("*")
        }

    before = saved_files()
    linked = scan_results(checkout)
    assert not linked.issues
    assert linked.runs == physical.runs
    for run in linked.runs:
        if run.data_path is not None:
            assert linked.read_cfg(run.key) == _CFG
        for figure in run.figure_paths:
            assert linked.read_figure(run.key, figure.name) == physical.read_figure(
                run.key, figure.name
            )
        for analysis in run.analysis_paths:
            assert linked.read_analysis(run.key, analysis.name) == _ANALYSIS
    assert saved_files() == before
    assert set(p.name for p in checkout.iterdir()) == {"Database"}


def test_first_background_batch_can_read_linked_contents(project: Path) -> None:
    checkout = project / "checkout"
    checkout.mkdir()
    link_directory(checkout / "Database", project / "Database")
    background = DeferredBackground()
    scheduler = ManualOwnerScheduler()
    owner = ResultsIndexOwner(checkout, background, scheduler)
    delivered: list[ResultsScanState] = []
    unsubscribe = owner.watch(delivered.append)
    try:
        background.execute()
        assert scheduler.pump_once()
        first = delivered[-1]
        assert (first.phase, first.completed_entries, first.total_entries) == (
            "indexing",
            1,
            3,
        )
        key = f"alpha/mux_readout_{_RUN1}"
        assert first.index.read_cfg(key) == _CFG
        assert first.index.read_figure(key, "readout.png").startswith(b"\x89PNG")
        assert first.index.read_analysis(key, "analysis.json") == _ANALYSIS
        scheduler.pump_all()
        background.deliver()
        complete = delivered[-1]
        assert complete.phase == "ready"
        assert complete.index.get_run(key) == first.index.get_run(key)
        assert complete.index.read_cfg(key) == first.index.read_cfg(key)
    finally:
        unsubscribe()
        owner.cancel()


def test_scan_keeps_bound_database_when_link_is_retargeted(project: Path) -> None:
    checkout = project / "checkout"
    checkout.mkdir()
    alternate = project / "alternate"
    expected = scan_results(project)
    key = f"beta/mux_readout_{_RUN1}"
    run = expected.get_run(key)
    replacement = (
        alternate / "Database" / run.run_path.relative_to(project / "Database")
    )
    figure = replacement / "figures/readout.png"
    figure.parent.mkdir(parents=True)
    figure.write_bytes(b"different source")
    link = checkout / "Database"
    link_directory(link, project / "Database")

    def retarget(batch: ResultEntryBatch) -> None:
        if batch.entry == "alpha":
            unlink_directory_link(link)
            link_directory(link, alternate / "Database")

    retained = scan_results(checkout, on_entry=retarget)
    assert retained.runs == expected.runs
    assert not retained.issues
    # Published rows still describe A, but their files cannot be opened once
    # the configured Database points elsewhere. A new query can index B.
    for read in (
        lambda: retained.read_figure(key, "readout.png"),
        lambda: retained.read_analysis(key, "analysis.json"),
        lambda: retained.read_metadata(key),
        lambda: retained.read_cfg(key),
    ):
        with pytest.raises(
            ValueError, match="Database source changed.*Restart Measure GUI"
        ):
            read()
    fresh = scan_results(checkout)
    other = fresh.get_run(key)
    assert other.run_path == replacement
    assert other.run_id is None
    assert fresh.read_figure(key, "readout.png") == b"different source"
    assert retained.get_run(key).figure_paths == run.figure_paths


def test_old_metadata_and_cfg_are_browsed_without_current_experiment_schema(
    tmp_path: Path,
) -> None:
    cfg: JsonObject = {
        "cfg_type": "DeletedCfg",
        "schema_version": "2.0",
        "values": {"old_key": 123},
    }
    samples: tuple[tuple[str, JsonObject], ...] = (
        (
            "old",
            {
                "experiment": "deleted/experiment",
                "snapshot": {"point": "legacy", "roles": {"qubit": "Q9"}},
                "unknown_future_field": True,
            },
        ),
        ("broken", {"experiment": ["not a string"]}),
        ("missing", {}),
    )
    for name, metadata in samples:
        run = tmp_path / "Database" / "entry" / "runs" / name
        run.mkdir(parents=True)
        save_v4(
            run / "data.h5",
            ContainerV4(
                vars={},
                docs={"metadata": metadata, "cfg": cfg},
                groups={},
                attrs=ContainerAttrs("4.0", "synthetic", None, {}),
            ),
        )
        (run / "figures").mkdir()
        (run / "figures" / "saved.png").write_bytes(b"saved raster")
    index = scan_results(tmp_path)
    old = index.get_run("entry/old")
    assert (old.experiment, old.point, old.roles) == (
        "deleted/experiment",
        "legacy",
        {"qubit": "Q9"},
    )
    assert old.at is None and old.run_id is None
    assert index.read_cfg(old.key) == cfg
    assert index.read_metadata(old.key)["unknown_future_field"] is True
    assert not old.issues
    broken = index.get_run("entry/broken")
    assert broken.issues and "experiment" in broken.issues[0]
    assert index.read_figure(broken.key, "saved.png") == b"saved raster"
    assert index.get_run("entry/missing").experiment is None
    assert len(index.runs) == 3


def test_entry_batches_arrive_before_scanning_the_next_entry(project: Path) -> None:
    # An unenumerable entry still contributes progress and its item issue.
    broken = project / "Database" / "broken"
    outside = project / "outside"
    outside.mkdir()
    broken.symlink_to(outside, target_is_directory=True)
    new_run = project / "Database/beta/runs/late"
    batches: list[ResultEntryBatch] = []

    def publish(batch: ResultEntryBatch) -> None:
        batches.append(batch)
        if batch.entry == "alpha":
            new_run.mkdir()

    index = scan_results(project, on_entry=publish)

    assert [(b.entry, b.completed_entries, b.total_entries) for b in batches] == [
        ("alpha", 1, 4),
        ("beta", 2, 4),
        ("broken", 3, 4),
        ("orphan", 4, 4),
    ]
    assert [row.entry for row in batches[0].runs] == ["alpha", "alpha"]
    assert index.get_run("beta/late").run_path == new_run
    assert index.runs == tuple(row for batch in batches for row in batch.runs)
    assert not batches[2].runs
    assert [issue.path for issue in batches[2].issues] == [broken]
    assert index.issues == tuple(issue for batch in batches for issue in batch.issues)


@pytest.mark.parametrize("scoped", [False, True], ids=["all", "selected"])
def test_entry_progress_excludes_loose_files_and_missing_names(
    tmp_path: Path, scoped: bool
) -> None:
    database = tmp_path / "Database"
    (database / "empty").mkdir(parents=True)
    (database / "record.bak/runs/old").mkdir(parents=True)
    (database / "loose.txt").write_text("not a Database entry", encoding="utf-8")
    escaped = database / "unsafe"
    escaped.symlink_to(tmp_path, target_is_directory=True)
    entries = ("empty", "record.bak", "loose.txt", "unsafe", "absent")
    batches: list[ResultEntryBatch] = []

    index = scan_results(
        tmp_path, entries=entries if scoped else None, on_entry=batches.append
    )

    assert [(b.entry, b.completed_entries, b.total_entries) for b in batches] == [
        ("empty", 1, 3),
        ("record.bak", 2, 3),
        ("unsafe", 3, 3),
    ]
    assert not batches[0].runs
    assert [run.key for run in index.runs] == ["record.bak/old"]
    assert [issue.path for issue in batches[-1].issues] == [escaped]
    assert index.issues == batches[-1].issues


def test_cancel_discards_an_unfinished_entry_without_reading_later_runs(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    beta_first = _layout(project, "beta", "mux/readout", _RUN1).run_path / "data.h5"
    beta_second = _layout(project, "beta", "mux/readout", _RUN2).run_path / "data.h5"
    cancelled = Event()
    opened: list[Path] = []
    batches: list[ResultEntryBatch] = []
    open_file = h5py.File

    def request_cancel(path: Path, mode: str) -> h5py.File:
        handle = open_file(path, mode)
        opened.append(path)
        if path == beta_first:
            cancelled.set()
        return handle

    # Entry callbacks cannot request cancellation between reads of the same entry.
    monkeypatch.setattr(h5py, "File", request_cancel)
    with pytest.raises(ResultsScanCancelled):
        scan_results(project, on_entry=batches.append, cancelled=cancelled.is_set)

    assert [batch.entry for batch in batches] == ["alpha"]
    assert len(batches[0].runs) == 2
    assert beta_first in opened
    assert beta_second not in opened


def test_index_uses_native_identity_and_start_time_across_entries(
    project_with_ledger: Path,
) -> None:
    index = scan_results(project_with_ledger)
    assert [run.entry for run in index.runs] == [
        "alpha",
        "alpha",
        "beta",
        "beta",
        "orphan",
    ]
    first = index.runs[0]
    assert (first.at, first.run_id, first.experiment, first.point, first.roles) == (
        "2026-10-23T01:00:00Z",
        _RUN1,
        "mux/readout",
        "p1",
        {"qubit": "Q1"},
    )
    assert [run.point for run in index.runs] == ["p1", "p2", "p1", "p2", None]
    assert index.runs[1].at == "2026-10-23T01:00:00Z"
    assert index.runs[-1].run_id is None
    assert index.runs[-1].at is None


def test_indexed_documents_and_search_include_tones_missing_from_roles(
    project: Path,
) -> None:
    index = scan_results(project, entries=("alpha",))
    assert len(index.runs) == 2
    run = index.runs[0]
    assert "q2" in run.search_text
    assert index.get_run(run.key) == run
    assert run.run_path == _layout(project, "alpha", "mux/readout", _RUN1).run_path
    assert run.data_path == run.run_path / "data.h5"
    assert run.figure_paths == (run.run_path / "figures" / "readout.png",)
    assert run.analysis_paths == (run.run_path / "analysis" / "analysis.json",)
    assert index.read_cfg(run.key) == _CFG
    assert index.read_analysis(run.key, "analysis.json") == _ANALYSIS
    assert index.read_figure(run.key, "readout.png") == b"\x89PNG\r\n\x1a\nsynthetic"


def test_scan_opens_each_native_file_once(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths: list[Path] = []
    open_file = h5py.File

    def count_open(path: Path, mode: str) -> h5py.File:
        paths.append(Path(path))
        return open_file(path, mode)

    # Public batches and the final snapshot describe rows, not how often HDF5 opens.
    monkeypatch.setattr(h5py, "File", count_open)
    index = scan_results(project)

    assert sorted(paths) == sorted(run.data_path for run in index.runs if run.data_path)
    assert len(paths) == 4
    assert not index.issues
    assert all(not run.issues for run in index.runs)


@pytest.mark.parametrize("missing", ["cfg", "metadata"])
def test_missing_document_does_not_hide_the_other_from_search(
    tmp_path: Path, missing: str
) -> None:
    run = tmp_path / "Database/legacy-Axel.bak/runs/synthetic"
    run.mkdir(parents=True)
    data = run / "data.h5"
    docs: dict[str, JsonObject] = {
        "cfg": {"label": "Searchable-Tone"},
        "metadata": {"experiment": "historical/pulse"},
    }
    del docs[missing]
    save_v4(
        data, ContainerV4({}, docs, {}, ContainerAttrs("4.0", "synthetic", None, {}))
    )

    index = scan_results(tmp_path)

    row = index.get_run("legacy-Axel.bak/synthetic")
    if missing == "cfg":
        assert row.experiment == "historical/pulse"
        assert "historical/pulse" in row.search_text
    else:
        assert row.experiment is None
        assert "searchable-tone" in row.search_text
    assert row.issues == (
        f"{data}: {'cfg: ' if missing == 'cfg' else ''}"
        f"\"{data}: document '{missing}' not found\"",
    )


def test_index_rejects_other_headers_without_hiding_saved_artifacts(
    project: Path,
) -> None:
    directory = _layout(project, "alpha", "mux/readout", _RUN1).run_path
    with h5py.File(directory / "data.h5", "r+") as file:
        file.attrs["format_version"] = "3.0"

    index = scan_results(project, entries=("alpha",))
    run = index.get_run(f"alpha/{directory.name}")
    assert run.experiment is None
    assert any("format_version" in issue for issue in run.issues)
    with pytest.raises(ValueError, match="format_version"):
        index.read_metadata(run.key)
    with pytest.raises(ValueError, match="format_version"):
        index.read_cfg(run.key)
    assert index.read_analysis(run.key, "analysis.json") == _ANALYSIS


@pytest.mark.parametrize("native_state", ["missing", "unreadable"])
def test_runs_without_readable_metadata_have_unknown_identity_but_keep_artifacts(
    project_with_ledger: Path, native_state: str
) -> None:
    directory = _layout(project_with_ledger, "alpha", "mux/readout", _RUN1).run_path
    data = directory / "data.h5"
    if native_state == "missing":
        data.unlink()
    else:
        data.write_bytes(b"broken native data")

    index = scan_results(project_with_ledger, entries=("alpha",))
    run = index.get_run(f"alpha/{directory.name}")
    assert (run.run_id, run.experiment, run.point, run.at) == (None, None, None, None)
    assert not run.roles
    assert run.data_path == (data if native_state == "unreadable" else None)
    if native_state == "unreadable":
        assert any(str(data) in issue for issue in run.issues)
    else:
        assert not run.issues
    assert index.read_figure(run.key, "readout.png").startswith(b"\x89PNG")
    assert index.read_analysis(run.key, "analysis.json") == _ANALYSIS
    assert "q2" in run.search_text


def test_browsing_is_read_only(project: Path) -> None:
    before = {
        p.relative_to(project): p.read_bytes()
        for p in project.rglob("*")
        if p.is_file()
    }
    index = scan_results(project)
    assert len(index.runs) == 5
    for run in index.runs:
        for figure in run.figure_paths:
            index.read_figure(run.key, figure.name)
        if run.data_path is not None:
            index.read_cfg(run.key)
        for analysis in run.analysis_paths:
            index.read_analysis(run.key, analysis.name)
    after = {
        p.relative_to(project): p.read_bytes()
        for p in project.rglob("*")
        if p.is_file()
    }
    assert after == before


def test_selectors_do_not_open_arbitrary_paths(project: Path) -> None:
    index = scan_results(project)
    assert index.runs, "the index must expose a run to select"
    run = index.runs[0]
    for selector in ("../data.h5", str(run.figure_paths[0]), "absent.png"):
        with pytest.raises(KeyError, match="figure"):
            index.read_figure(run.key, selector)
    with pytest.raises(KeyError, match="analysis"):
        index.read_analysis(run.key, "../../parameters.yaml")
    with pytest.raises(KeyError, match="run"):
        index.get_run("../escape")


def test_member_symlink_escape_is_rejected_on_scan_and_read(project: Path) -> None:
    index = scan_results(project)
    assert index.runs, "the index must expose a run to select"
    run = index.runs[0]
    outside = project / "outside.png"
    outside.write_bytes(b"outside")
    figure = run.figure_paths[0]
    figure.unlink()
    figure.symlink_to(outside)
    with pytest.raises(ValueError, match="escapes"):
        index.read_figure(run.key, figure.name)
    refreshed = scan_results(project)
    affected = refreshed.get_run(run.key)
    assert figure not in affected.figure_paths
    assert any(str(figure) in issue and "escapes" in issue for issue in affected.issues)
    assert len(refreshed.runs) == 5
    assert all(not row.issues for row in refreshed.runs if row.entry != run.entry)


def test_scan_preserves_in_run_symlink_members(project: Path) -> None:
    run = _layout(project, "alpha", "mux/readout", _RUN1).run_path
    figures = run / "figures"
    archive = run / "saved-figures"
    figures.rename(archive)
    (archive / "alias.png").symlink_to("readout.png")
    figures.symlink_to(archive.name, target_is_directory=True)

    index = scan_results(project, entries=("alpha",))

    row = index.get_run(f"alpha/{run.name}")
    assert row.figure_paths == (figures / "alias.png", figures / "readout.png")
    assert index.read_figure(row.key, "alias.png") == b"\x89PNG\r\n\x1a\nsynthetic"
    assert not row.issues


def test_scan_rechecks_ancestor_before_more_reads(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = _layout(project, "alpha", "mux/readout", _RUN1).run_path
    second = _layout(project, "alpha", "mux/readout", _RUN2).run_path
    runs = first.parent
    detached = project / "detached"
    opened: list[Path] = []
    open_file = h5py.File

    def open_and_replace_runs(path: Path, mode: str) -> h5py.File:
        file = open_file(path, mode)
        if path == first / "data.h5" and not opened:
            runs.rename(detached)
            runs.symlink_to(detached, target_is_directory=True)
        opened.append(path)
        return file

    # Entry snapshots cannot interleave a path replacement just after the first open.
    monkeypatch.setattr(h5py, "File", open_and_replace_runs)
    index = scan_results(project, entries=("alpha",))

    assert [row.run_path for row in index.runs] == [first]
    row = index.runs[0]
    assert row.analysis_paths == ()
    assert '"frequency": 5100.0' not in row.search_text
    assert any(
        str(first / "analysis") in issue and "escapes" in issue for issue in row.issues
    )
    assert second / "data.h5" not in opened
    assert len(index.issues) == 1
    assert index.issues[0].path == second
    assert "escapes" in index.issues[0].reason


@pytest.mark.parametrize(
    "ancestor", ["Database", "Database/alpha", "Database/alpha/runs"]
)
def test_reads_reject_replaced_ancestor_roots(project: Path, ancestor: str) -> None:
    index = scan_results(project, entries=("alpha",))
    assert index.runs, "the index must expose a run to select"
    run = index.runs[0]
    source = project / ancestor
    moved = project / "detached"
    source.rename(moved)
    source.symlink_to(moved, target_is_directory=True)
    reason = "Database source changed" if ancestor == "Database" else "escapes"
    with pytest.raises(ValueError, match=reason):
        index.read_figure(run.key, "readout.png")
    with pytest.raises(ValueError, match=reason):
        index.read_cfg(run.key)
    with pytest.raises(ValueError, match=reason):
        index.read_analysis(run.key, "analysis.json")


def test_open_path_rejects_database_replaced_with_file(project: Path) -> None:
    index = scan_results(project, entries=("alpha",))
    run = index.runs[0]
    assert index.checked_data_path(run.key) == run.run_path / "data.h5"

    source = project / "Database"
    source.rename(project / "detached")
    source.write_text("not a directory", encoding="utf-8")

    with pytest.raises(
        ValueError, match="Database source changed.*Restart Measure GUI"
    ):
        index.checked_data_path(run.key)


def test_nonempty_index_requires_bound_database(project: Path) -> None:
    scanned = scan_results(project, entries=("alpha",))
    assert scanned.runs

    with pytest.raises(ValueError, match="bound Database"):
        ResultsIndex(scanned.project_root, scanned.runs)


@pytest.mark.parametrize("target", ["entry", "runs", "run"])
def test_unenumerable_paths_have_item_issues_without_hiding_other_entries(
    project: Path, target: str
) -> None:
    source = project / "Database" / "alpha"
    if target in ("runs", "run"):
        source /= "runs"
    if target == "run":
        source /= f"mux_readout_{_RUN1}"
    moved = project / "detached"
    source.rename(moved)
    source.symlink_to(moved, target_is_directory=True)

    index = scan_results(project)

    assert len(index.runs) == (4 if target == "run" else 3)
    assert index.get_run(f"beta/mux_readout_{_RUN1}").run_id == _RUN1
    assert len(index.issues) == 1
    issue = index.issues[0]
    assert issue.entry == "alpha"
    assert issue.path == source
    assert "escapes" in issue.reason


@pytest.mark.parametrize("member", ["data.h5", "figures", "analysis"])
def test_escaped_members_are_excluded_without_hiding_the_run(
    project: Path, member: str
) -> None:
    run_path = _layout(project, "alpha", "mux/readout", _RUN1).run_path
    source = run_path / member
    moved = project / "detached"
    source.rename(moved)
    source.symlink_to(moved, target_is_directory=moved.is_dir())

    index = scan_results(project)

    assert len(index.runs) == 5
    run = index.get_run(f"alpha/{run_path.name}")
    assert any(str(source) in issue and "escapes" in issue for issue in run.issues)
    if member == "data.h5":
        assert run.data_path is None
    elif member == "figures":
        assert run.figure_paths == ()
    else:
        assert run.analysis_paths == ()
    assert all(not row.issues for row in index.runs if row.entry == "beta")


@pytest.mark.parametrize("member", ["figures", "analysis"])
def test_unreadable_member_directory_is_reported_without_hiding_run(
    project: Path, member: str
) -> None:
    run_path = _layout(project, "alpha", "mux/readout", _RUN1).run_path
    source = run_path / member
    source.rename(project / "detached")
    source.write_text("not a directory", encoding="utf-8")

    index = scan_results(project)

    assert len(index.runs) == 5
    run = index.get_run(f"alpha/{run_path.name}")
    assert any(str(source) in issue for issue in run.issues)
    assert run.data_path == run_path / "data.h5"
    assert all(not row.issues for row in index.runs if row.entry == "beta")


def test_entry_selection_rejects_traversal(project: Path) -> None:
    with pytest.raises(ValueError, match="entry"):
        scan_results(project, entries=("../elsewhere",))
