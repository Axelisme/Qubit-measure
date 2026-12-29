"""Recorded-name and storage-free native Save output contracts."""

from dataclasses import replace
from pathlib import Path
from shutil import rmtree

import numpy as np
import pytest
from zcu_tools.datafile import load_v4
from zcu_tools.experiment.metadata import RunSnapshot
from zcu_tools.experiment.native_persistence import metadata_from_container
from zcu_tools.gui.app.measure.artifacts import SaveStatus
from zcu_tools.gui.app.measure.services.pane_commit import commit_run
from zcu_tools.gui.app.measure.state import RunPaneState
from zcu_tools.resources.document_names import LIBRARY_FILENAME
from zcu_tools.resources.entry import ResultEntry

from tests.gui.app.measure._native_save_support import NativeSaveSession, declare_panes
from tests.gui.app.measure._record_support import require_record


@pytest.mark.parametrize(
    "entry_name,point",
    [(None, None), ("recorded", None), (None, "historic"), ("absent", "gone")],
)
@pytest.mark.parametrize("fail_figure", [False, True])
def test_storage_free_save_keeps_declarations_and_publishes_recorded_outputs(
    native_session: NativeSaveSession,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    entry_name: str | None,
    point: str | None,
    fail_figure: bool,
) -> None:
    session = native_session
    metadata = session.metadata.model_copy(
        update={"snapshot": RunSnapshot(entry_name=entry_name, point=point, roles={})}
    )
    original = require_record(session.state.get_tab("tab").run)
    commit_run(
        session.state,
        "tab",
        RunPaneState(
            result=replace(original, metadata=metadata.model_dump(mode="json"))
        ),
        plan_layout=session.save_service.plan_layout,
    )
    plots = declare_panes(session)
    before = session.state.get_artifact_snapshots("tab")
    assert {section.section for section in before} == {
        "run",
        "analysis",
        "post_analysis",
    }
    assert all(
        artifact.members and artifact.status is SaveStatus.NOT_SAVED
        for section in before
        for artifact in section.artifacts
    )
    assert all(
        member.outputs
        for section in before
        for artifact in section.artifacts
        for member in artifact.members
    )
    source_bytes = {
        path: path.read_bytes()
        for path in session.entry.result_path.rglob("*")
        if path.is_file()
    }

    if fail_figure:

        def failed_png(*args: object, **kwargs: object) -> bytes:
            raise OSError("synthetic PNG failure")

        monkeypatch.setattr(
            "zcu_tools.gui.app.measure.artifacts.save.render_save_figure_png",
            failed_png,
        )
    try:
        report = session.save_artifacts()
        native = next(
            item for item in report.outputs if item.output.format == "data_h5"
        )
        run_dir = (
            tmp_path
            / "Database"
            / (entry_name or "unnamed_entry")
            / "runs"
            / f"saving_{metadata.run_id}"
        )
        assert native.status == "saved", native.error
        assert native.output.path == run_dir / "data.h5"
        restored = load_v4(native.output.path)
        assert metadata_from_container(restored) == metadata
        variable = restored.vars["signal"]
        np.testing.assert_array_equal(variable.values, original.result.signal)
        np.testing.assert_array_equal(
            restored.vars["frequency"].values, [1e9, 1.001e9, 1.002e9]
        )
        assert list((run_dir / "analysis").glob("*.json"))
        figures = [item for item in report.outputs if item.output.format == "png"]
        assert figures
        assert {item.status for item in figures} == (
            {"failed"} if fail_figure else {"saved"}
        )
        copies = [
            item
            for item in figures
            if item.output.path.is_relative_to(tmp_path / "result")
        ]
        assert copies
        result_entry = tmp_path / "result" / (entry_name or "unnamed_entry")
        figure_parent = (
            result_entry / "figures"
            if point is None
            else result_entry / "points" / point / "figures"
        )
        assert all(item.output.path.parent == figure_parent for item in copies)
        after = session.state.get_artifact_snapshots("tab")
        assert all(
            member.outputs
            for section in after
            for artifact in section.artifacts
            for member in artifact.members
        )
        assert {
            output.status
            for section in after
            for artifact in section.artifacts
            for member in artifact.members
            for output in member.outputs
        } == ({"saved", "failed"} if fail_figure else {"saved"})
        assert all(
            path.read_bytes() == content for path, content in source_bytes.items()
        )
        assert session.entry.ledger.events() == ()
        second = session.save()
        assert (
            next(
                item.output.path
                for item in second.outputs
                if item.output.format == "data_h5"
            )
            == native.output.path
        )
        assert metadata_from_container(load_v4(native.output.path)) == metadata
    finally:
        plots.release()


def test_missing_historical_point_previews_and_saves_entry_figures(
    native_session: NativeSaveSession,
) -> None:
    session = native_session
    document = session.metadata.model_dump(mode="json")
    document["snapshot"].pop("point")
    original = require_record(session.state.get_tab("tab").run)
    commit_run(
        session.state,
        "tab",
        RunPaneState(result=replace(original, metadata=document)),
        plan_layout=session.save_service.plan_layout,
    )
    declare_panes(session, ("fit",))
    preview = {
        output.path
        for section in session.state.get_artifact_snapshots("tab")
        for artifact in section.artifacts
        for member in artifact.members
        for output in member.outputs
    }
    assert preview
    report = session.save_artifacts()
    assert all(item.status == "saved" for item in report.outputs)
    assert {item.output.path for item in report.outputs} == preview
    copies = [
        item.output.path
        for item in report.outputs
        if item.output.format == "png"
        and item.output.path.is_relative_to(session.entry.result_path)
    ]
    assert copies and all(
        path.parent == session.entry.result_path / "figures" for path in copies
    )
    native = next(
        item.output.path for item in report.outputs if item.output.format == "data_h5"
    )
    assert metadata_from_container(load_v4(native)).snapshot.point is None


def test_save_uses_validated_metadata_for_output_planning(
    native_session: NativeSaveSession,
) -> None:
    session = native_session
    original = require_record(session.state.get_tab("tab").run)
    metadata = session.metadata.model_copy(
        update={"snapshot": session.metadata.model_dump(mode="json")["snapshot"]}
    )
    # Saving validates model_copy updates, including valid serialized snapshots.
    commit_run(
        session.state,
        "tab",
        RunPaneState(
            result=replace(original, metadata=metadata.model_dump(mode="json"))
        ),
    )
    report = session.save()
    assert all(item.status == "saved" for item in report.outputs)
    native = next(
        item.output.path for item in report.outputs if item.output.format == "data_h5"
    )
    assert (
        native
        == session.entry.database_path
        / "runs"
        / f"saving_{metadata.run_id}"
        / "data.h5"
    )
    assert metadata_from_container(load_v4(native)) == session.metadata


def test_open_with_only_global_and_points_saves_before_first_ledger_append(
    native_session: NativeSaveSession,
) -> None:
    session = native_session
    records = session.entry.result_path / "records"
    if records.exists():
        rmtree(records)
    (session.entry.result_path / LIBRARY_FILENAME).unlink()
    opened = ResultEntry.open(
        session.entry.result_path.name,
        result_root=session.entry.result_path.parent,
        database_root=session.entry.database_path.parent,
    )
    assert opened.ledger.events() == ()
    assert not records.exists()
    report = session.save()
    assert all(item.status == "saved" for item in report.outputs)
    assert [event.kind for event in opened.ledger.events()] == ["saved"]
    assert records.is_dir()
    native = next(
        item.output.path for item in report.outputs if item.output.format == "data_h5"
    )
    assert metadata_from_container(load_v4(native)) == session.metadata
