"""Run-only tree commands share Gallery pinning and the browser Load boundary."""

from collections.abc import Iterator
from pathlib import Path
from shutil import copytree

import pytest
from qtpy.QtCore import Qt
from qtpy.QtGui import QImage
from qtpy.QtWidgets import QApplication
from zcu_tools.gui.app.measure.controller import Controller
from zcu_tools.gui.app.measure.registry import ExperimentResolution
from zcu_tools.gui.app.measure.services.load import LoadTabResultOutcome
from zcu_tools.gui.app.measure.services.results_index import scan_results
from zcu_tools.gui.app.measure.ui.main_window import MainWindow
from zcu_tools.gui.app.measure.ui.results_browser import ResultsBrowser

from tests.gui._user_input import ComponentDriver
from tests.gui.app.measure._directory_link import link_directory, unlink_directory_link
from tests.gui.app.measure._native_save_support import NativeSaveSession
from tests.gui.app.measure.ui._results_browser_support import (
    navigation_path,
    wait_for_results,
)


def test_tree_run_menu_pins_clicked_run_deduplicates_and_excludes_groups(
    populated_browser: ComponentDriver, tmp_path: Path
) -> None:
    ui = populated_browser
    ui.click(object_name="results.figure.0")
    group = ("alpha", "p2", "mux/readout")
    ui.expand_tree(navigation_path(ui, group), object_name="results.navigation")
    ui.click("All results")
    ui.click(object_name="results.figure.0")
    run = navigation_path(ui, (*group, "bbbbbb  ·  01:00:00"))
    ui.invoke_context_action(
        action="Add to comparison",
        object_name="results.navigation",
        tree_path=run,
        evidence=tmp_path / "tree-run-menu.png",
    )
    ui.select_tab("Comparison (1)")
    assert "bbbbbb" in ui.observe(object_name="results.compare.header.0").text
    ui.invoke_context_action(
        action="Add to comparison",
        object_name="results.navigation",
        tree_path=run,
    )
    assert ui.tabs("Gallery").captions == ("Gallery", "Comparison (1)")
    ui.select_tab("Gallery")
    ui.invoke_context_action(action="Add to comparison", object_name="results.figure.0")
    assert ui.tabs("Gallery").captions == ("Gallery", "Comparison (2)")
    ui.screenshot(tmp_path / "count-two.png")
    ui.click(object_name="results.compare.remove.1")
    assert ui.tabs("Gallery").captions == ("Gallery", "Comparison (1)")
    ui.click("Clear comparison")
    assert ui.tabs("Gallery").captions == ("Gallery", "Comparison")
    for path in (("alpha",), ("alpha", "p2"), group):
        for action in ("Add to comparison", "Load into analysis tab"):
            with pytest.raises(LookupError, match="No visible popup menu"):
                ui.invoke_context_action(
                    action=action,
                    object_name="results.navigation",
                    tree_path=navigation_path(ui, path),
                )
    ui.screenshot(tmp_path / "count-cleared.png")


def test_tree_load_targets_clicked_run_and_uses_the_button_load_boundary(
    populated_browser: ComponentDriver,
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    calls: list[tuple[str, str]] = []
    resolutions: list[str | None] = []

    def resolve(experiment: str | None) -> ExperimentResolution:
        resolutions.append(experiment)
        return ExperimentResolution("synthetic/readout", None)

    def open_run(adapter: str, path: str) -> LoadTabResultOutcome:
        calls.append((adapter, path))
        return LoadTabResultOutcome("loaded", path, "SavedReadout", None, False)

    browser = ResultsBrowser(
        scan_results(tmp_path), open_run, resolve_experiment=resolve
    )
    browser.resize(1400, 850)
    browser.show()
    qapp.processEvents()
    ui = ComponentDriver(browser)
    try:
        ui.click(object_name="results.figure.0")
        group = ("alpha", "p2", "mux/readout")
        ui.expand_tree(navigation_path(ui, group), object_name="results.navigation")
        ui.click("All results")
        ui.click(object_name="results.figure.0")
        ui.invoke_context_action(
            action="Load into analysis tab",
            object_name="results.navigation",
            tree_path=navigation_path(ui, (*group, "bbbbbb  ·  01:00:00")),
            evidence=tmp_path / "tree-load-menu.png",
        )
        second = tmp_path / "Database/alpha/runs/20261022T010000Z-bbbbbb/data.h5"
        assert calls == [("synthetic/readout", str(second))]
        assert resolutions == ["mux/readout"]
        assert (
            ui.observe(object_name="results.feedback").text
            == f"Loaded history: {second}"
        )
        ui.click("All results")
        ui.click(object_name="results.figure.0")
        ui.click("Load into analysis tab")
        first = tmp_path / "Database/alpha/runs/20261021T010000Z-aaaaaa/data.h5"
        assert calls == [
            ("synthetic/readout", str(second)),
            ("synthetic/readout", str(first)),
        ]
        assert resolutions == ["mux/readout", "mux/readout"]
        ui.screenshot(tmp_path / "tree-load-complete.png")
        browser.set_writable(writable=False)
        ui.invoke_context_action(
            action="Load into analysis tab",
            object_name="results.navigation",
            tree_path=navigation_path(ui, (*group, "bbbbbb  ·  01:00:00")),
        )
        assert len(calls) == 2
    finally:
        browser.dispose()
        browser.close()
        browser.deleteLater()
        qapp.processEvents()


def _save_native_run_with_figure(session: NativeSaveSession) -> Path:
    session.save()
    data = session.native_data_path
    png = data.parent / "figures" / "saved.png"
    png.parent.mkdir()
    image = QImage(400, 220, QImage.Format.Format_RGB32)
    image.fill(Qt.GlobalColor.yellow)
    assert image.save(str(png))
    return data


def _save_linked_native_run(session: NativeSaveSession, project: Path) -> Path:
    data = _save_native_run_with_figure(session)
    configured = project / "Database"
    original = configured.rename(project / "bound-database")
    copytree(original, project / "replacement-database")
    link_directory(configured, original)
    return original.resolve(strict=True) / data.relative_to(configured)


@pytest.fixture
def linked_browser(
    live_ui: tuple[NativeSaveSession, Controller, MainWindow, str],
    qapp: QApplication,
    tmp_path: Path,
) -> Iterator[tuple[ComponentDriver, Path]]:
    session, controller, window, _tab_id = live_ui
    before = set(controller.tab_control.list_tab_ids())
    bound_data = _save_linked_native_run(session, tmp_path)
    controller.add_view(window)
    window.show()
    qapp.processEvents()
    try:
        yield ComponentDriver(window), bound_data
    finally:
        for tab_id in set(controller.tab_control.list_tab_ids()) - before:
            controller.tab_control.close_tab(tab_id)


def test_linked_browser_opens_bound_path_and_refuses_retargeted_database(
    linked_browser: tuple[ComponentDriver, Path], tmp_path: Path
) -> None:
    ui, bound_data = linked_browser
    ui.click("Results browser…")
    wait_for_results(ui)
    assert ui.observe(object_name="results.focus").text == "All results · 1 runs"
    assert ui.observe(object_name="results.figure.0").visible
    ui.screenshot(tmp_path / "linked-01-gallery.png")

    ui.click(object_name="results.figure.0")
    assert ui.observe("Load into analysis tab").enabled
    ui.screenshot(tmp_path / "linked-02-selected.png")
    ui.click("Load into analysis tab")
    assert (
        ui.observe(object_name="results.feedback").text
        == f"Loaded history: {bound_data}"
    )
    loaded = ui.tabs("saving")
    assert len(loaded.captions) == 2 and loaded.current == loaded.captions[-1]
    ui.screenshot(tmp_path / "linked-03-loaded.png")

    configured = tmp_path / "Database"
    unlink_directory_link(configured)
    link_directory(configured, tmp_path / "replacement-database")
    ui.click("Results browser…")
    ui.click("Load into analysis tab")
    assert ui.observe(object_name="results.feedback").text == (
        "Cannot open analysis tab: Database source changed. "
        "Restart Measure GUI to browse the current source."
    )
    assert ui.tabs("saving") == loaded
    ui.screenshot(tmp_path / "linked-04-open-refused.png")


def test_browser_load_handoff_refuses_database_replaced_with_file(
    live_ui: tuple[NativeSaveSession, Controller, MainWindow, str],
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    session, *_ = live_ui
    data = _save_native_run_with_figure(session).resolve(strict=True)
    calls: list[tuple[str, str]] = []

    def open_run(adapter: str, path: str) -> LoadTabResultOutcome:
        calls.append((adapter, path))
        return LoadTabResultOutcome("loaded", path, "SavedReadout", None, False)

    browser = ResultsBrowser(
        scan_results(tmp_path),
        open_run,
        resolve_experiment=lambda _: ExperimentResolution("saving", None),
    )
    browser.resize(1400, 850)
    browser.show()
    qapp.processEvents()
    ui = ComponentDriver(browser)
    try:
        ui.click(object_name="results.figure.0")
        ui.click("Load into analysis tab")
        assert calls == [("saving", str(data))]

        configured = tmp_path / "Database"
        configured.rename(tmp_path / "detached")
        configured.write_text("not a directory", encoding="utf-8")
        ui.click("Load into analysis tab")
        assert calls == [("saving", str(data))]
    finally:
        browser.dispose()
        browser.close()
        browser.deleteLater()
        qapp.processEvents()


@pytest.mark.parametrize("redirect", ["database", "figures"])
def test_gallery_rechecks_cached_figure_source_before_showing_it_again(
    live_ui: tuple[NativeSaveSession, Controller, MainWindow, str],
    qapp: QApplication,
    tmp_path: Path,
    redirect: str,
) -> None:
    session, controller, window, _tab_id = live_ui
    bound_data = _save_linked_native_run(session, tmp_path)
    controller.add_view(window)
    window.show()
    qapp.processEvents()
    ui = ComponentDriver(window)
    ui.click("Results browser…")
    wait_for_results(ui)
    ui.click(object_name="results.figure.0")
    ui.screenshot(tmp_path / "gallery-01-cached.png")

    if redirect == "database":
        configured = tmp_path / "Database"
        unlink_directory_link(configured)
        link_directory(configured, tmp_path / "replacement-database")
        reason = "Restart Measure GUI"
    else:
        figures = bound_data.parent / "figures"
        detached = figures.rename(tmp_path / "outside-run")
        # The PNG itself is unchanged: its stat signature cannot detect escape.
        link_directory(figures, detached)
        reason = "escapes indexed root"

    ui.click(object_name="results.figure.0")
    visible = ui.visible().widgets
    assert not any(w.object_name == "results.figure.0" for w in visible)
    assert not any(w.object_name == "results.lightbox" for w in visible)
    assert any(w.text.startswith("saved.png:") and reason in w.text for w in visible)
    ui.screenshot(tmp_path / "gallery-02-read-refused.png")
