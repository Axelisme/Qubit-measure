"""User-facing save evidence over real State, tracker reports and Qt widgets."""

from collections.abc import Generator
from dataclasses import replace
from pathlib import Path

import pytest
from qtpy.QtWidgets import QApplication, QLabel, QLineEdit
from zcu_tools.gui.app.measure.artifacts import ArtifactSaveCenter
from zcu_tools.gui.app.measure.controller import Controller
from zcu_tools.gui.app.measure.registry import Registry
from zcu_tools.gui.app.measure.services.pane_commit import commit_analysis, commit_run
from zcu_tools.gui.app.measure.state import AnalysisPaneState, RunPaneState
from zcu_tools.gui.app.measure.ui.main_window import MainWindow
from zcu_tools.resources.entry import ResultEntry

from tests.gui._dialog_fakes import RecordingDialogPresenter
from tests.gui._progress_fakes import DirectProgressTransport
from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver
from tests.gui.app.measure._native_save_support import (
    AnalysisSavingAdapter,
    NativeSaveSession,
    PaneParams,
    PaneSummary,
    native_save_session,
)
from tests.gui.app.measure._record_support import require_record


@pytest.fixture
def saving_view(
    tmp_path: Path,
    qapp: QApplication,
) -> Generator[
    tuple[NativeSaveSession, Controller, MainWindow, str, ArtifactSaveCenter]
]:
    with native_save_session(tmp_path, qapp) as session:
        registry = Registry()
        registry.register("saving", AnalysisSavingAdapter)
        ctrl = Controller(
            session.state,
            registry,
            None,
            session.bus,
            progress_transport=DirectProgressTransport(),
            project_root=str(tmp_path),
        )
        tab_id = ctrl.tab_control.new_tab("saving")
        original = session.state.get_tab("tab")
        commit_run(
            session.state,
            tab_id,
            RunPaneState(
                result=replace(
                    require_record(original.run),
                    metadata=session.metadata.model_dump(mode="json"),
                ),
                storage=None
                if original.run.parameters is None
                else original.run.parameters.storage,
                parameters=original.run.parameters,
                layout=original.run.layout,
            ),
        )
        ctrl.update_tab_analyze_param_instance(tab_id, PaneParams())
        window = MainWindow(
            ctrl, templates=lambda: {}, dialog_presenter=RecordingDialogPresenter()
        )
        ctrl.add_view(window)
        window.add_tab_widget(tab_id, "saving")
        window.refresh_tab_analyze_form(tab_id)
        center = window.findChild(ArtifactSaveCenter)
        assert center is not None
        window.resize(1600, 900)
        window.show()
        center.show()
        qapp.processEvents()
        try:
            yield session, ctrl, window, tab_id, center
        finally:
            ctrl.close()
            ctrl.tab_control.close_tab(tab_id)
            window.dispose()
            qapp.processEvents()


@pytest.fixture
def opened_file_view(tmp_path: Path, qapp: QApplication) -> Generator[ComponentDriver]:
    """Publicly load a portable native file, then expose only the visible driver."""
    with native_save_session(tmp_path, qapp) as session:
        session.save()
        portable = tmp_path / "portable" / "data.h5"
        portable.parent.mkdir()
        portable.write_bytes(session.native_data_path.read_bytes())
        registry = Registry()
        registry.register("saving", AnalysisSavingAdapter)
        ctrl = Controller(
            session.state,
            registry,
            None,
            session.bus,
            progress_transport=DirectProgressTransport(),
            project_root=str(tmp_path),
        )
        tab_id = ctrl.tab_control.new_tab("saving")
        ctrl.run_analyze_control.load_tab_result(tab_id, str(portable))
        window = MainWindow(
            ctrl, templates=lambda: {}, dialog_presenter=RecordingDialogPresenter()
        )
        ctrl.add_view(window)
        window.add_tab_widget(tab_id, "saving")
        window.refresh_tab_analyze_form(tab_id)
        window.resize(1600, 900)
        window.show()
        qapp.processEvents()
        try:
            yield ComponentDriver(window)
        finally:
            ctrl.close()
            ctrl.tab_control.close_tab(tab_id)
            window.dispose()
            qapp.processEvents()


def shown_paths(driver: ComponentDriver) -> set[str]:
    """Return the full path behind every shown file row; Open folder has its own."""
    return {
        w.tooltip
        for w in driver.visible().widgets
        if Path(w.tooltip).is_absolute() and w.kind != "QPushButton"
    }


def test_opened_file_offers_only_its_new_analysis_to_save(
    opened_file_view: ComponentDriver, tmp_path: Path
) -> None:
    driver = opened_file_view
    images = tmp_path / "opened-file"
    driver.select_tab("Data")
    driver.screenshot(images / "01-loaded.png")
    assert not driver.observe("Save All").enabled
    assert not any(w.text == "Measurement data" for w in driver.visible().widgets)

    driver.select_tab("Analysis")
    driver.screenshot(images / "02-analysis-ready.png")
    driver.click("Analyze")
    qt_until(
        lambda: driver.observe("Analyze").enabled, label="loaded analysis finished"
    )
    driver.screenshot(images / "03-analysis-finished.png")
    driver.select_tab("Data")
    driver.screenshot(images / "04-analysis-preview.png")
    assert any(w.text == "analysis.json" for w in driver.visible().widgets)
    assert any(w.text == "○ NOT SAVED" for w in driver.visible().widgets)
    driver.select_tab("Post-Analysis")
    driver.screenshot(images / "05-post-ready.png")
    driver.click("Run Post-Analysis")
    qt_until(
        lambda: driver.observe("Run Post-Analysis").enabled,
        label="loaded post-analysis finished",
    )
    driver.screenshot(images / "06-post-finished.png")
    driver.select_tab("Data")
    driver.screenshot(images / "07-post-preview.png")
    assert any(w.text == "post_analysis.json" for w in driver.visible().widgets)
    preview_paths = shown_paths(driver)
    driver.click("Save All")
    driver.screenshot(images / "08-save-report.png")
    visible = driver.visible().widgets
    assert "Saved 2 files" in driver.status().text
    assert sum(w.text == "✓ SAVED" for w in visible) == 2
    assert shown_paths(driver) == preview_paths
    assert {
        Path(path).relative_to(tmp_path / "portable") for path in preview_paths
    } == {
        Path("analysis/analysis.json"),
        Path("analysis/post_analysis.json"),
    }


def test_artifact_titles_and_output_filenames(saving_view) -> None:
    session, ctrl, window, tab_id, center = saving_view
    commit_analysis(
        session.state,
        tab_id,
        AnalysisPaneState(result=PaneSummary(), plots=None, params=PaneParams()),
    )
    window.refresh_tab_interaction(tab_id)
    labels = [label.text() for label in center.findChildren(QLabel)]
    assert "Measurement data" in labels
    assert "Analysis results" in labels
    assert all(
        file.path.name in labels
        for item in ctrl.tab_control.get_tab_snapshot(tab_id).artifacts
        for file in item.files
    )
    assert not any("reserved" in text for text in labels)


def test_paths_keep_recorded_names_after_switching_entry(
    saving_view, tmp_path, qapp
) -> None:
    from zcu_tools.plotting.plots import NonPresentingHost, Plots

    session, ctrl, window, tab_id, center = saving_view
    plots = Plots(NonPresentingHost())
    plots.subplots(num="fit")
    plots.finish(present=False)
    commit_analysis(
        session.state,
        tab_id,
        AnalysisPaneState(result=PaneSummary(), plots=plots, params=PaneParams()),
    )
    other = ResultEntry.create(
        "different",
        result_root=tmp_path / "other_result",
        database_root=tmp_path / "other_database",
    )
    session.context.install_entry(other)
    window.refresh_tab_interaction(tab_id)
    # Paths are read on the visible Data pane, where widths are laid out.
    window.select_tab_pane(tab_id, "data")
    qapp.processEvents()
    editors = center.findChildren(QLineEdit)
    outputs = [
        file
        for item in ctrl.tab_control.get_tab_snapshot(tab_id).artifacts
        for file in item.files
    ]
    assert [edit.toolTip() for edit in editors] == [str(out.path) for out in outputs]
    # At a generous width the entire relative text is visible and copyable.
    for edit in editors:
        edit.setFixedWidth(1200)
    qapp.processEvents()
    assert [edit.text() for edit in editors] == [
        str(out.path.relative_to(tmp_path)) for out in outputs
    ]
    assert all(edit.text().startswith("Database/original/") for edit in editors)
    editor = editors[0]
    editor.setFixedWidth(200)
    qapp.processEvents()
    assert "…" in editor.text()
    assert editor.text().startswith("Database/")
    assert editor.text().endswith("data.h5")
    assert editor.toolTip() == str(outputs[0].path)


def test_save_all_rewrites_everything_and_recovers_a_failed_file(
    saving_view, tmp_path: Path
) -> None:
    session, _, window, _, _ = saving_view
    driver = ComponentDriver(window)
    images = tmp_path / "save-all"
    driver.select_tab("Data")
    driver.screenshot(images / "01-before-save.png")
    assert any(w.text == "○ NOT SAVED" for w in driver.visible().widgets)
    blocker = session.entry.database_path / "Labber"
    blocker.parent.mkdir(parents=True)
    blocker.write_text("in the way")

    driver.click("Save All")
    driver.screenshot(images / "02-one-file-failed.png")
    visible = driver.visible().widgets
    assert any(w.text == "◐ PARTIALLY SAVED" for w in visible)
    assert sum(w.text == "✓" for w in visible) == 1
    assert sum(w.text.startswith("✗") for w in visible) == 1
    message = driver.status().text
    assert "Saved 1 of 2 files; 1 failed" in message
    assert session.metadata.run_id in message

    blocker.unlink()
    driver.select_tab("Analysis")
    driver.click("Analyze")
    qt_until(lambda: driver.observe("Analyze").enabled, label="analysis finished")
    driver.select_tab("Data")
    driver.click("Save All")
    driver.screenshot(images / "03-all-saved.png")
    visible = driver.visible().widgets
    assert "Saved 3 files" in driver.status().text
    assert sum(w.text == "✓ SAVED" for w in visible) == 2
    assert not any(w.text.startswith("✗") for w in visible)

    driver.click("Save All")
    assert "Saved 3 files" in driver.status().text
    assert not any(w.text == "Save" for w in driver.visible().widgets)
