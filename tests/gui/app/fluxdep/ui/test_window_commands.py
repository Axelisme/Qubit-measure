"""Drive the Fluxdep window's file choosers and search cancellation as a user."""

from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import copyfile

import pytest
from qtpy.QtWidgets import QApplication, QFileDialog
from zcu_tools.analysis.fluxdep.models import TransitionDict
from zcu_tools.analysis.fluxdep.search import ParamBounds, SearchCancelled
from zcu_tools.gui.app.fluxdep.controller import Controller
from zcu_tools.gui.app.fluxdep.search import FluxDepSearchRuntime
from zcu_tools.gui.app.fluxdep.ui.main_window import MainWindow
from zcu_tools.gui.session.adapters.qt_progress_transport import QtProgressTransport
from zcu_tools.gui.session.services.progress import ProgressService
from zcu_tools.resources.entry import ResultEntry

from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver
from tests.gui._user_input.menus import deliver_file_choice
from tests.gui.app.fluxdep._regions import full_regions
from tests.gui.app.fluxdep._search_runtime import ControlledBackground


@pytest.fixture
def window(
    qapp: QApplication,
    cross_controller: Controller,
    fluxonium_entry: ResultEntry,
    search_database_hdf5: str,
) -> Iterator[tuple[ComponentDriver, ControlledBackground]]:
    background = ControlledBackground()
    ctrl = Controller(
        cross_controller.state,
        search_runtime=FluxDepSearchRuntime(
            background, ProgressService(QtProgressTransport())
        ),
    )
    ctrl.setup_project(str(fluxonium_entry.result_path.parent.parent), "synthetic")
    ctrl.set_selection(full_regions(ctrl.state), 0.0)
    ctrl.set_fit_params(
        search_database_hdf5,
        ParamBounds(EJ=(2, 15), EC=(0.2, 2), EL=(0.1, 2)),
        TransitionDict({"transitions": [(0, 1)]}),
        None,
        None,
    )
    view = MainWindow(ctrl)
    view.show()
    try:
        yield ComponentDriver(view), background
    finally:
        if ctrl.search.active_token is not None:
            ctrl.search.begin_close()
            background.fail(SearchCancelled("test teardown"))
        view.close()
        view.deleteLater()
        qapp.processEvents()


def _answer_chooser(
    chooser: ComponentDriver,
    path: Path,
    accept: str,
    *,
    cancel: bool,
    evidence: Path,
) -> None:
    chooser.screenshot(evidence)
    if cancel:
        chooser.click("Cancel")
    else:
        chooser.enter_text(value=str(path), object_name="fileNameEdit", commit=False)
        chooser.click(accept)


@pytest.mark.parametrize("cancel", [False, True], ids=["choose", "cancel"])
@pytest.mark.parametrize("owner", ["load", "export", "project"])
def test_browsing_updates_the_visible_path_only_on_accept(
    window: tuple[ComponentDriver, ControlledBackground],
    tmp_path: Path,
    spectrum_hdf5: tuple[str, object, object, object],
    fluxonium_entry: ResultEntry,
    monkeypatch: pytest.MonkeyPatch,
    owner: str,
    cancel: bool,
) -> None:
    driver, _ = window
    cwd = tmp_path / "initial-directory"
    if owner == "load":
        (cwd / "chosen").mkdir(parents=True)
        monkeypatch.chdir(cwd)
        command, title, chooser_title, accept = (
            "Add spectrum…",
            "Load spectrum",
            "Load spectrum",
            "&Open",
        )
        target = cwd / "chosen" / "source.hdf5"
        copyfile(spectrum_hdf5[0], target)
    elif owner == "export":
        command, title, chooser_title, accept = (
            "Export spectra…",
            "Export spectrums.hdf5",
            "Export spectrums.hdf5",
            "&Save",
        )
        target = tmp_path / "chosen.hdf5"
    else:
        command, title, chooser_title, accept = (
            "Project…",
            "Analysis entry",
            "Project root",
            "&Choose",
        )
        target = tmp_path / "chosen-root"
        target.mkdir()

    driver.click(command)
    dialog = driver.dialog(title)
    dialog.screenshot(tmp_path / "01-before-browse.png")

    def answer(chooser: QFileDialog, check_active: Callable[[], None]) -> None:
        check_active()
        chooser_driver = ComponentDriver(chooser)
        if owner == "load":
            assert chooser_driver.observe(object_name="lookInCombo").text == str(cwd)
        _answer_chooser(
            chooser_driver,
            target.relative_to(cwd) if owner == "load" else target,
            accept,
            cancel=cancel,
            evidence=tmp_path / "02-file-chooser.png",
        )

    opener = "File…" if owner == "load" else "Browse…"
    deliver_file_choice(chooser_title, lambda: dialog.click(opener), answer)
    dialog.screenshot(tmp_path / "03-after-browse.png")
    if owner == "load":
        assert dialog.text_input(object_name="load.file").text == (
            "" if cancel else str(target)
        )
        assert dialog.observe("OK").enabled is not cancel
        assert not dialog.observe("◀").enabled and not dialog.observe("▶").enabled
    elif owner == "export":
        expected = (
            fluxonium_entry.result_path / "fluxdep" / "spectrums.hdf5"
            if cancel
            else target
        )
        assert any(widget.text == str(expected) for widget in dialog.visible().widgets)
    else:
        expected = fluxonium_entry.result_path.parent.parent if cancel else target
        assert dialog.text_input(object_name="analysisProjectRoot").text == str(
            expected
        )
    dialog.click("Cancel")

    if owner == "load" and not cancel:
        _check_remembered_directory(driver, target.parent, tmp_path)


def _check_remembered_directory(
    driver: ComponentDriver, directory: Path, evidence: Path
) -> None:
    driver.click("Add spectrum…")
    dialog = driver.dialog("Load spectrum")

    def check_directory(chooser: QFileDialog, check_active: Callable[[], None]) -> None:
        check_active()
        chooser_driver = ComponentDriver(chooser)
        chooser_driver.screenshot(evidence / "04-reopened-file-chooser.png")
        assert chooser_driver.observe(object_name="lookInCombo").text == str(directory)
        chooser_driver.click("Cancel")

    try:
        deliver_file_choice(
            "Load spectrum", lambda: dialog.click("File…"), check_directory
        )
    finally:
        dialog.click("Cancel")


@pytest.mark.parametrize("cancel", [False, True], ids=["choose", "cancel"])
def test_search_db_browsing_updates_the_visible_field_only_on_accept(
    window: tuple[ComponentDriver, ControlledBackground],
    tmp_path: Path,
    search_database_hdf5: str,
    cancel: bool,
) -> None:
    driver, _ = window
    driver.select_tab("Fit")
    driver.click(object_name="fluxdep.fit.stage.search")
    field = "fluxdep.fit.search_db"
    # Start with a different visible path so accepting the chooser must change it.
    previous = str(tmp_path / "previous.h5")
    driver.enter_text(value=previous, object_name=field, commit=False)
    driver.screenshot(tmp_path / "01-before-browse.png")
    driver.click("Browse…")
    _answer_chooser(
        driver.dialog("Select search DB"),
        Path(search_database_hdf5),
        "&Open",
        cancel=cancel,
        evidence=tmp_path / "02-file-chooser.png",
    )
    driver.screenshot(tmp_path / "03-after-browse.png")
    assert driver.text_input(object_name=field).text == (
        previous if cancel else search_database_hdf5
    )
    assert driver.observe(object_name=field).enabled


def test_cancel_search_shows_cancellation_and_reenables_search(
    window: tuple[ComponentDriver, ControlledBackground], tmp_path: Path
) -> None:
    driver, background = window
    driver.select_tab("Fit")
    driver.click(object_name="fluxdep.fit.stage.search")
    driver.screenshot(tmp_path / "01-search-ready.png")
    driver.click(object_name="fluxdep.fit.search")
    driver.screenshot(tmp_path / "02-searching.png")
    status = "fluxdep.fit.status"
    cancel = "fluxdep.fit.cancel"
    assert driver.observe(object_name=status).text == "Searching…"
    assert driver.observe(object_name=cancel).enabled
    driver.click(object_name=cancel)
    driver.screenshot(tmp_path / "03-cancel-requested.png")

    # Release the deferred executor and deliver the actual worker outcome on Qt's owner.
    work = background.work
    assert work is not None
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            result = pool.submit(work).result()
        except SearchCancelled as error:
            background.fail(error)
        else:
            background.deliver(result)

    qt_until(
        lambda: driver.observe(object_name=status).text == "Search cancelled.",
        label="visible search cancellation",
    )
    driver.screenshot(tmp_path / "04-search-cancelled.png")
    assert not driver.observe(object_name=cancel).enabled
    assert driver.observe(object_name="fluxdep.fit.search").enabled
