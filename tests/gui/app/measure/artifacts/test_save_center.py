"""Artifact-level commands and per-output evidence at the Qt save-center seam."""

from __future__ import annotations

from collections.abc import Callable, Generator
from dataclasses import replace
from pathlib import Path

import pytest
from matplotlib.figure import Figure
from qtpy.QtCore import QEvent, QPoint, Qt, QUrl
from qtpy.QtGui import QColor, QDesktopServices, QKeyEvent, QPalette
from qtpy.QtWidgets import QApplication, QLabel, QLineEdit, QPushButton, QTextEdit
from zcu_tools.gui.app.measure.adapter import AdapterCapabilities, AnalysisMode
from zcu_tools.gui.app.measure.artifacts import (
    ArtifactSaveCenter,
    ArtifactSnapshot,
    OutputSnapshot,
    SaveStatus,
)
from zcu_tools.gui.app.measure.services.ports import (
    AnalysisPaneSnapshot,
    PostAnalysisPaneSnapshot,
    RunPaneSnapshot,
    SavePaneSnapshot,
    TabSnapshot,
)
from zcu_tools.gui.app.measure.state import TabInteractionState
from zcu_tools.resources.entry import SaveLayout

from tests.gui.app.measure.artifacts._snapshots import ready_figures, with_artifacts

_CAPABILITIES = AdapterCapabilities(analysis=AnalysisMode.FIT, post_analysis=True)


@pytest.mark.parametrize("has_figures, output_count", [(False, 4), (True, 6)])
def test_pane_specimens_render_data_json_and_named_figure_outputs(
    qapp: QApplication, tmp_path: Path, has_figures: bool, output_count: int
) -> None:
    """Project view fixtures through the shipped Qt seam, including JSON-only panes."""
    current = with_artifacts(
        replace(
            snapshot(tmp_path),
            run=RunPaneSnapshot(result=object(), source_path=None),
            analysis=AnalysisPaneSnapshot(
                params=None,
                result=object(),
                has_result=True,
                figures=ready_figures(Figure() if has_figures else None),
                writeback_items=(),
            ),
            post_analysis=PostAnalysisPaneSnapshot(
                params=None,
                result=object(),
                has_result=True,
                figures=ready_figures(Figure() if has_figures else None),
                writeback_items=(),
            ),
        )
    )
    center = ArtifactSaveCenter(_CAPABILITIES)
    try:
        center.update_interaction(current)
        paths = [edit for edit in center.findChildren(QLineEdit) if edit.isReadOnly()]
        assert len(paths) == output_count
        assert all(Path(edit.text()).is_absolute() for edit in paths)
        labels = [label.text() for label in center.findChildren(QLabel)]
        assert all(Path(edit.toolTip()).name in labels for edit in paths)
        if has_figures:
            assert sum(label.endswith(".png") for label in labels) == 2
        assert sum("NOT SAVED" in label for label in labels) == 3
        assert center.has_unsaved_data()
        assert center.save_all_button.isEnabled()
    finally:
        center.close()
        center.deleteLater()
        qapp.processEvents()


def snapshot(root: Path) -> TabSnapshot:
    """Show an idle tab whose data, fit and post analysis are planned under root."""
    layout = SaveLayout(root / "runs/synthetic", root / "Labber/synthetic.hdf5")
    assert layout.labber is not None

    def planned(name: str, *paths: Path) -> ArtifactSnapshot:
        files = tuple(OutputSnapshot(path, "reserved", None) for path in paths)
        return ArtifactSnapshot(name, files, SaveStatus.NOT_SAVED)

    fit = layout.figure("analysis", "fit")
    return TabSnapshot(
        adapter_name="saving",
        cfg_input={},
        tab_id="tab",
        capabilities=_CAPABILITIES,
        interaction=TabInteractionState(
            global_run_active=False,
            is_running=False,
            is_analyzing=False,
            has_active_context=True,
            has_context=True,
            has_run_result=True,
        ),
        save=SavePaneSnapshot(),
        artifacts=(
            planned("data", layout.data, layout.labber),
            planned("analysis", fit, layout.analysis("analysis")),
            planned("post_analysis", layout.analysis("post_analysis")),
        ),
    )


def with_files(
    current: TabSnapshot, change: Callable[[int, OutputSnapshot], OutputSnapshot]
) -> TabSnapshot:
    """Replace every file, given its index within its artifact."""
    return replace(
        current,
        artifacts=tuple(
            replace(
                item,
                files=tuple(
                    change(index, file) for index, file in enumerate(item.files)
                ),
            )
            for item in current.artifacts
        ),
    )


def with_status(current: TabSnapshot, status: SaveStatus) -> TabSnapshot:
    return replace(
        current,
        artifacts=tuple(replace(item, status=status) for item in current.artifacts),
    )


@pytest.mark.parametrize("long_field", ["filename", "error"])
def test_long_output_evidence_keeps_panel_width(
    qapp: QApplication, tmp_path: Path, long_field: str
) -> None:
    from qtpy.QtWidgets import QScrollArea

    from tests.gui._user_input import ComponentDriver

    current = snapshot(tmp_path)
    current = replace(current, artifacts=current.artifacts[:1])
    outputs = current.artifacts[0].files
    center = ArtifactSaveCenter(_CAPABILITIES)
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setWidget(center)
    scroll.resize(560, 900)
    driver = ComponentDriver(scroll)
    minimums = []
    error_heights = []
    try:
        for length in (1, 200):
            filename = "measurement-" + "x" * length + ".h5"
            error = "Permission denied: /" + "y" * length + "/data.h5"
            failed = OutputSnapshot(
                tmp_path / (filename if long_field == "filename" else "data.h5"),
                "failed",
                error if long_field == "error" else "Permission denied",
            )
            center.update_from_snapshot(
                with_files(current, lambda _index, _file, failed=failed: failed)
            )
            scroll.show()
            qapp.processEvents()
            minimums.append(center.minimumSizeHint().width())
            error_heights.append(
                max(
                    w.bounds[3]
                    for w in driver.visible().widgets
                    if w.text.startswith("✗") and w.bounds is not None
                )
            )
            driver.screenshot(tmp_path / f"{long_field}-{length}.png")
        assert minimums[1] == minimums[0]
        assert center.width() <= scroll.contentsRect().width()
        folders = [w for w in driver.visible().widgets if w.text == "Open folder"]
        assert len(folders) == len(outputs)
        assert all(w.fully_visible for w in folders)
        evidence = driver.visible().widgets
        if long_field == "filename":
            names = [w for w in evidence if w.tooltip == filename]
            assert len(names) == len(outputs)
            assert all("…" in w.text and w.text.endswith(".h5") for w in names)
        else:
            # All 200 path characters must wrap, not clip a single token line.
            assert error_heights[1] >= 4 * error_heights[0]
            failures = [w for w in evidence if w.text.startswith("✗")]
            assert len(failures) == len(outputs)
            assert all(w.tooltip == "✗ " + error for w in failures)
    finally:
        scroll.close()
        scroll.deleteLater()
        qapp.processEvents()


def test_all_output_paths_are_read_only_and_refresh_retains_selection(
    qapp: QApplication, tmp_path: Path
) -> None:
    current = snapshot(tmp_path)
    center = ArtifactSaveCenter(_CAPABILITIES)
    try:
        center.update_from_snapshot(current)
        center.show()
        qapp.processEvents()
        paths = [str(file.path) for item in current.artifacts for file in item.files]
        editors = center.findChildren(QLineEdit)
        assert len(editors) == len(paths) == 5
        assert [editor.toolTip() for editor in editors] == paths
        for editor, path in zip(editors, paths, strict=True):
            editor.setFocus()
            editor.selectAll()
            QApplication.sendEvent(
                editor,
                QKeyEvent(
                    QEvent.Type.KeyPress,
                    Qt.Key.Key_X,
                    Qt.KeyboardModifier.NoModifier,
                    "x",
                ),
            )
            assert editor.toolTip() == path
            editor.selectAll()
            center.update_from_snapshot(current)
            # Selection covers the shown (possibly elided) text; the tooltip keeps the path.
            assert editor.selectedText() == editor.text()
        assert center.findChildren(QLineEdit) == editors
    finally:
        center.close()
        center.deleteLater()
        qapp.processEvents()


def test_failed_file_shows_its_error_without_rebuilding_rows(
    qapp: QApplication, tmp_path: Path
) -> None:
    current = snapshot(tmp_path)
    center = ArtifactSaveCenter(_CAPABILITIES)
    try:
        center.update_from_snapshot(current)
        editors = center.findChildren(QLineEdit)
        center.update_from_snapshot(
            with_files(
                current,
                lambda index, file: OutputSnapshot(
                    file.path,
                    "failed" if index == 1 else "saved",
                    "copy denied" if index == 1 else None,
                ),
            )
        )
        assert center.findChildren(QLineEdit) == editors
        failures = [edit.toPlainText() for edit in center.findChildren(QTextEdit)]
        assert sum("copy denied" in text for text in failures) == 2
        assert center.has_unsaved_data()
    finally:
        center.close()
        center.deleteLater()
        qapp.processEvents()


def test_folder_actions_follow_each_file_without_creating_directories(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    current = snapshot(tmp_path / "預留 空間")
    opened: list[QUrl] = []

    def open_url(url: QUrl) -> bool:
        opened.append(QUrl(url))
        return True

    monkeypatch.setattr(QDesktopServices, "openUrl", open_url)
    center = ArtifactSaveCenter(_CAPABILITIES)
    try:
        center.update_from_snapshot(replace(current, artifacts=()))
        assert not any(
            button.text() == "Open folder"
            for button in center.findChildren(QPushButton)
        )
        assert opened == []
        center.update_from_snapshot(current)
        paths = [file.path for item in current.artifacts for file in item.files]
        folders = [
            button
            for button in center.findChildren(QPushButton)
            if button.text() == "Open folder"
        ]
        assert len(folders) == len(paths)
        for button in folders:
            button.click()
        assert all(url.isLocalFile() for url in opened)
        assert [url.toLocalFile() for url in opened] == [
            str(path.parent) for path in paths
        ]
        assert all(not path.parent.exists() for path in paths)
    finally:
        center.close()
        center.deleteLater()
        qapp.processEvents()


@pytest.fixture
def output_center(qapp: QApplication, tmp_path: Path) -> Generator[ArtifactSaveCenter]:
    center = ArtifactSaveCenter(_CAPABILITIES)
    center.update_from_snapshot(
        with_files(
            snapshot(tmp_path),
            lambda index, file: OutputSnapshot(
                file.path,
                "failed" if index else "saved",
                "copy denied: " + "failure detail " * 12 if index else None,
            ),
        )
    )
    center.resize(600, 1000)
    center.show()
    qapp.processEvents()
    yield center
    center.close()
    center.deleteLater()
    qapp.processEvents()


def test_output_header_precedes_full_width_aligned_path_and_error(
    output_center: ArtifactSaveCenter,
) -> None:
    for edit in output_center.findChildren(QLineEdit):
        container = edit.parentWidget()
        assert container is not None
        labels = container.findChildren(QLabel)
        name = next(
            label for label in labels if label.text() == Path(edit.toolTip()).name
        )
        status = next(label for label in labels if label.text() in ("", "✓"))
        folder = container.findChild(QPushButton)
        assert folder is not None
        origin = edit.mapTo(output_center, QPoint())
        name_origin = name.mapTo(output_center, QPoint())
        status_origin = status.mapTo(output_center, QPoint())
        folder_origin = folder.mapTo(output_center, QPoint())
        assert origin.y() >= name_origin.y() + name.height()
        assert origin.x() == name_origin.x()
        assert name_origin.x() + name.width() <= status_origin.x()
        assert status_origin.x() + status.width() <= folder_origin.x()
        assert status_origin.y() < origin.y()
        assert folder_origin.y() < origin.y()
        assert origin.x() + edit.width() == folder_origin.x() + folder.width()
        failures = [
            text
            for text in container.findChildren(QTextEdit)
            if text.toPlainText().startswith("✗")
        ]
        for failure in failures:
            error_origin = failure.mapTo(output_center, QPoint())
            assert error_origin.y() >= origin.y() + edit.height()
            assert error_origin.x() == origin.x()
            assert failure.width() == edit.width()
            assert failure.isReadOnly()
            failure.selectAll()
            assert failure.textCursor().selectedText() == failure.toPlainText()


@pytest.mark.parametrize(
    "window, text", [("#ffffff", "#000000"), ("#353535", "#eeeeec")]
)
def test_output_path_is_smaller_secondary_read_only_text(
    output_center: ArtifactSaveCenter, qapp: QApplication, window: str, text: str
) -> None:
    palette = output_center.palette()
    palette.setColor(QPalette.ColorRole.Window, QColor(window))
    palette.setColor(QPalette.ColorRole.Base, QColor(window))
    palette.setColor(QPalette.ColorRole.Text, QColor(text))
    palette.setColor(QPalette.ColorRole.PlaceholderText, QColor(text))
    output_center.setPalette(palette)
    qapp.processEvents()
    for edit in output_center.findChildren(QLineEdit):
        name = next(
            label
            for label in output_center.findChildren(QLabel)
            if label.text() == Path(edit.toolTip()).name
        )
        assert edit.fontMetrics().height() < name.fontMetrics().height()
        path_colour = edit.palette().color(QPalette.ColorRole.Text)
        text_colour = palette.color(QPalette.ColorRole.Text)
        window_colour = palette.color(QPalette.ColorRole.Window)
        assert path_colour not in (text_colour, window_colour)
        assert (
            min(text_colour.lightness(), window_colour.lightness())
            < (path_colour.lightness())
            < max(text_colour.lightness(), window_colour.lightness())
        )
        assert not edit.hasFrame()
        assert edit.isReadOnly()
        edit.selectAll()
        assert edit.selectedText() == edit.text()


@pytest.mark.parametrize("window", ["#ffffff", "#353535"])
def test_output_failure_colour_follows_window_palette(
    output_center: ArtifactSaveCenter,
    qapp: QApplication,
    window: str,
) -> None:
    from zcu_tools.gui.widgets import error_colour

    palette = output_center.palette()
    palette.setColor(QPalette.ColorRole.Window, QColor(window))
    output_center.setPalette(palette)
    qapp.processEvents()
    failures = [
        text
        for text in output_center.findChildren(QTextEdit)
        if text.toPlainText().startswith("✗")
    ]
    assert failures
    assert all(
        label.palette().color(QPalette.ColorRole.WindowText)
        == error_colour(output_center)
        for label in failures
    )


def test_save_all_stays_enabled_while_there_is_something_to_write(
    qapp: QApplication, tmp_path: Path
) -> None:
    saved = with_status(snapshot(tmp_path), SaveStatus.SAVED)
    requests: list[bool] = []
    center = ArtifactSaveCenter(_CAPABILITIES)
    center.bind_save_all(lambda: requests.append(True))
    try:
        center.update_interaction(saved)
        assert not center.has_unsaved_data()
        center.save_all_button.click()
        assert requests == [True]
        assert saved.interaction is not None
        for interaction in (
            replace(saved.interaction, is_running=True),
            replace(saved.interaction, is_analyzing=True),
        ):
            center.update_interaction(replace(saved, interaction=interaction))
            assert not center.save_all_button.isEnabled()
        center.update_interaction(saved, writable=False)
        assert not center.save_all_button.isEnabled()
        center.update_interaction(replace(saved, artifacts=()))
        assert not center.save_all_button.isEnabled()
        assert not center.has_unsaved_data()
    finally:
        center.close()
        center.deleteLater()
        qapp.processEvents()


@pytest.mark.parametrize(
    "status_name", ["NOT_SAVED", "PARTIALLY_SAVED", "UNSAVED_CHANGES", "SAVED"]
)
def test_artifact_status_recolours_on_palette_change(qapp, tmp_path, status_name):
    from zcu_tools.gui.app.measure.artifacts import SaveStatus
    from zcu_tools.gui.widgets import accent_colour, secondary_colour, warning_colour

    current = snapshot(tmp_path)
    status = SaveStatus[status_name]
    current = with_status(current, status)
    colour = {
        SaveStatus.NOT_SAVED: secondary_colour,
        SaveStatus.PARTIALLY_SAVED: warning_colour,
        SaveStatus.UNSAVED_CHANGES: warning_colour,
        SaveStatus.SAVED: accent_colour,
    }[status]
    center = ArtifactSaveCenter(_CAPABILITIES)
    try:
        palette = center.palette()
        palette.setColor(QPalette.ColorRole.Window, QColor("white"))
        palette.setColor(QPalette.ColorRole.Text, QColor("black"))
        center.setPalette(palette)
        center.update_from_snapshot(current)
        statuses = [
            label
            for label in center.findChildren(QLabel)
            if status_name.replace("_", " ") in label.text()
        ]
        assert len(statuses) == 3
        palette.setColor(QPalette.ColorRole.Window, QColor("#353535"))
        palette.setColor(QPalette.ColorRole.Text, QColor("#eeeeee"))
        center.setPalette(palette)
        qapp.processEvents()
        assert all(
            label.palette().color(label.foregroundRole()) == colour(center)
            for label in statuses
        )
    finally:
        center.close()
        center.deleteLater()
        qapp.processEvents()
