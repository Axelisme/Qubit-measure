"""Exercise chooser identity and error propagation through real Qt input."""

from collections.abc import Callable, Generator
from pathlib import Path

import pytest
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import (
    QDialog,
    QFileDialog,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QWidget,
)
from zcu_tools.gui.lifetime import LifetimeScope

from tests.gui import _user_input


@pytest.fixture
def surface(qapp) -> Generator[QMainWindow]:
    window = QMainWindow()
    window.resize(640, 480)
    window.show()
    qapp.processEvents()
    yield window
    window.close()
    window.deleteLater()
    qapp.processEvents()


@pytest.fixture
def native_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    native = Path("saved signal.h5")
    native.write_bytes(b"synthetic native file")
    return native


@pytest.fixture
def make_chooser(
    tmp_path: Path,
) -> Generator[Callable[[str, QWidget | None], QFileDialog]]:
    # Keep even test-local parents alive until their dialogs are closed.
    dialogs: list[tuple[QFileDialog, QWidget | None]] = []

    def make(title: str, parent: QWidget | None) -> QFileDialog:
        dialog = QFileDialog(parent, title, str(tmp_path))
        dialog.setOption(QFileDialog.Option.DontUseNativeDialog)
        dialog.setFileMode(QFileDialog.FileMode.ExistingFile)
        dialogs.append((dialog, parent))
        return dialog

    yield make
    for dialog, _ in reversed(dialogs):
        dialog.close()


def test_file_chooser_ignores_earlier_modal_with_same_parent(
    surface, native_file, make_chooser, qapp
) -> None:
    unrelated = make_chooser("Open native data preview", surface)
    target = make_chooser("Open native data", surface)
    button = QPushButton("Choose file")
    surface.setCentralWidget(button)
    qapp.processEvents()
    before_target: list[tuple[bool, str, int]] = []

    def open_choosers() -> None:
        unrelated.open()
        qapp.processEvents()
        filename = _user_input.ComponentDriver(unrelated).observe(
            object_name="fileNameEdit"
        )
        before_target.append((filename.visible, filename.text, unrelated.result()))
        unrelated.reject()
        target.open()
        qapp.processEvents()

    scope = LifetimeScope()
    try:
        scope.connect(button.clicked, open_choosers)
        _user_input.ComponentDriver(surface).choose_file(
            "Choose file", native_file, chooser_title="Open native data"
        )
    finally:
        scope.close()

    assert before_target == [(True, "", QDialog.DialogCode.Rejected)]
    assert target.result() == QDialog.DialogCode.Accepted
    assert target.selectedFiles() == [str(native_file.resolve())]


def test_file_chooser_can_target_parentless_dialog(
    surface, native_file, make_chooser, qapp
) -> None:
    target = make_chooser("Open native data", None)
    button = QPushButton("Choose file")
    surface.setCentralWidget(button)
    qapp.processEvents()

    def open_chooser() -> None:
        target.open()
        qapp.processEvents()

    scope = LifetimeScope()
    try:
        scope.connect(button.clicked, open_chooser)
        _user_input.ComponentDriver(surface).choose_file(
            "Choose file", native_file, chooser_title="Open native data"
        )
    finally:
        scope.close()

    assert target.result() == QDialog.DialogCode.Accepted
    assert target.selectedFiles() == [str(native_file.resolve())]


def test_file_chooser_leaves_another_windows_modal_untouched(
    surface, native_file, make_chooser, qapp
) -> None:
    other_window = QWidget()
    other = make_chooser("Unrelated chooser", other_window)
    button = QPushButton("Choose file")
    surface.setCentralWidget(button)
    qapp.processEvents()
    scope = LifetimeScope()
    try:
        scope.connect(button.clicked, lambda: other.open())
        with pytest.raises(LookupError, match="No visible Qt file chooser"):
            _user_input.ComponentDriver(surface).choose_file(
                "Choose file", native_file, chooser_title="Open native data"
            )
        filename = _user_input.ComponentDriver(other).observe(
            object_name="fileNameEdit"
        )
        assert filename.visible
        assert filename.text == ""
    finally:
        scope.close()
        other_window.close()


def test_file_chooser_ignores_already_visible_chooser(
    surface, native_file, make_chooser, qapp
) -> None:
    existing = make_chooser("Open native data", surface)
    existing.show()
    button = QPushButton("Choose file")
    surface.setCentralWidget(button)
    qapp.processEvents()

    def reopen() -> None:
        existing.hide()
        existing.open()
        qapp.processEvents()

    scope = LifetimeScope()
    try:
        scope.connect(button.clicked, reopen)
        with pytest.raises(LookupError, match="No visible Qt file chooser"):
            _user_input.ComponentDriver(surface).choose_file(
                "Choose file", native_file, chooser_title="Open native data"
            )
        filename = _user_input.ComponentDriver(existing).observe(
            object_name="fileNameEdit"
        )
        assert filename.visible
        assert filename.text == ""
    finally:
        scope.close()


def test_file_chooser_reports_opener_returning_before_delivery(
    surface, native_file, make_chooser, qapp
) -> None:
    target = make_chooser("Open native data", surface)
    button = QPushButton("Choose file")
    surface.setCentralWidget(button)
    qapp.processEvents()
    scope = LifetimeScope()
    try:
        scope.connect(button.clicked, lambda: target.open())
        with pytest.raises(LookupError, match="returned before file chooser input"):
            _user_input.ComponentDriver(surface).choose_file(
                "Choose file", native_file, chooser_title="Open native data"
            )
        qapp.processEvents()
        assert target.result() == QDialog.DialogCode.Rejected
        assert not target.isVisible()
    finally:
        scope.close()


@pytest.mark.parametrize("nested", [False, True], ids=["still-open", "nested-loop"])
def test_file_chooser_reports_interrupted_filename_input(
    surface, native_file, make_chooser, qapp, nested: bool
) -> None:
    target = make_chooser("Open native data", surface)
    other_window = QWidget()
    other = make_chooser("Unrelated chooser", other_window)
    button = QPushButton("Choose file")
    surface.setCentralWidget(button)
    qapp.processEvents()
    filename = target.findChild(QLineEdit, "fileNameEdit")
    assert filename is not None
    missed_cancellation: list[bool] = []
    unrelated_input: list[tuple[bool, str]] = []
    scope = LifetimeScope()

    def observe_other() -> None:
        filename_in_other = _user_input.ComponentDriver(other).observe(
            object_name="fileNameEdit"
        )
        unrelated_input.append((filename_in_other.visible, filename_in_other.text))

    def close_nested() -> None:
        observe_other()
        other.reject()

    def release_on_next_turn() -> None:
        if target.isVisible():
            missed_cancellation.append(True)
            target.reject()

    def interrupt() -> None:
        if nested:
            QTimer.singleShot(0, scope.callback(close_nested))
            other.exec()
        else:
            other.open()
            # Let a broken driver unwind without waiting for its watchdog, but
            # record if it failed to dismiss the obscured target itself.
            QTimer.singleShot(0, scope.callback(release_on_next_turn))

    try:
        scope.connect(
            filename.textEdited, lambda: QTimer.singleShot(0, scope.callback(interrupt))
        )
        scope.connect(button.clicked, lambda: target.exec())
        with pytest.raises(
            LookupError, match="stopped being active during filename input"
        ):
            _user_input.ComponentDriver(surface).choose_file(
                "Choose file", native_file, chooser_title="Open native data"
            )
        assert not missed_cancellation
        assert target.result() == QDialog.DialogCode.Rejected
        if not nested:
            observe_other()
        assert unrelated_input == [(True, "")]
    finally:
        scope.close()
        other_window.close()


def test_file_chooser_accepts_a_path_through_a_parent_directory(
    surface, make_chooser, tmp_path, qapp
) -> None:
    (tmp_path / "scans").mkdir()
    (tmp_path / "scan.h5").write_bytes(b"synthetic native file")
    target = make_chooser("Open native data", surface)
    button = QPushButton("Choose file")
    surface.setCentralWidget(button)
    qapp.processEvents()

    def open_chooser() -> None:
        target.open()
        qapp.processEvents()

    scope = LifetimeScope()
    try:
        scope.connect(button.clicked, open_chooser)
        _user_input.ComponentDriver(surface).choose_file(
            "Choose file",
            tmp_path / "scans" / ".." / "scan.h5",
            chooser_title="Open native data",
        )
    finally:
        scope.close()

    assert target.result() == QDialog.DialogCode.Accepted


@pytest.mark.parametrize("dialog_inside", [False, True], ids=["outside", "inside"])
def test_file_chooser_rejects_a_hidden_directory_the_dialog_is_not_in(
    surface, make_chooser, tmp_path, qapp, dialog_inside
) -> None:
    folder = tmp_path / ".hidden" / "scans"
    folder.mkdir(parents=True)
    native = folder / "scan.h5"
    native.write_bytes(b"synthetic native file")
    target = make_chooser("Open native data", surface)
    if dialog_inside:
        target.setDirectory(str(folder.parent))
    button = QPushButton("Choose file")
    surface.setCentralWidget(button)
    qapp.processEvents()

    def open_chooser() -> None:
        target.open()
        qapp.processEvents()

    def choose() -> None:
        _user_input.ComponentDriver(surface).choose_file(
            "Choose file", native, chooser_title="Open native data"
        )

    scope = LifetimeScope()
    try:
        scope.connect(button.clicked, open_chooser)
        if dialog_inside:
            choose()
        else:
            with pytest.raises(ValueError, match=r"\.hidden"):
                choose()
    finally:
        scope.close()

    accepted = (
        QDialog.DialogCode.Accepted if dialog_inside else QDialog.DialogCode.Rejected
    )
    assert target.result() == accepted
