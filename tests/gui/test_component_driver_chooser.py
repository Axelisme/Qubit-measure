"""Exercise ComponentDriver.choose_file with real Qt input and file dialogs."""

from collections.abc import Generator
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from PyQt6.QtCore import QMetaObject, Qt
from PyQt6.QtGui import QImage
from PyQt6.QtWidgets import (
    QDialog,
    QFileDialog,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QWidget,
)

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
def chooser_directory(monkeypatch: pytest.MonkeyPatch) -> Generator[Path]:
    """Keep chooser files visible and resolve relative input from its start directory."""
    with (
        TemporaryDirectory(prefix="chooser-", dir=Path.cwd()) as directory,
        monkeypatch.context() as context,
    ):
        context.chdir(directory)
        yield Path(directory)


@pytest.mark.parametrize("pre_modal_turn", [False, True], ids=["direct", "owner-turn"])
def test_file_chooser_enters_existing_path_through_real_modal_events(
    surface, chooser_directory: Path, qapp, pre_modal_turn: bool
) -> None:
    native = Path("saved signal.h5")
    native.write_bytes(b"synthetic native file")
    button = QPushButton("Choose file")
    surface.setCentralWidget(button)
    qapp.processEvents()

    def choose() -> None:
        if pre_modal_turn:
            qapp.processEvents()
        filename, _ = QFileDialog.getOpenFileName(
            surface,
            "Open native data",
            str(chooser_directory),
            "Data (*.h5)",
            options=QFileDialog.Option.DontUseNativeDialog,
        )
        surface.statusBar().showMessage(f"Selected {filename}")

    button.clicked.connect(choose)
    driver = _user_input.ComponentDriver(surface)
    hidden_copy = QPushButton("Choose file", surface)
    hidden_copy.hide()
    driver.choose_file("Choose file", native)
    assert driver.dialogs() == ()
    assert driver.status().text == f"Selected {native.resolve()}"
    button.setEnabled(False)
    driver.choose_file("Choose file", native)
    assert driver.status().text == f"Selected {native.resolve()}"
    assert driver.dialogs() == ()


def test_file_chooser_leaves_another_windows_modal_untouched(
    surface, chooser_directory: Path, qapp
) -> None:
    native = Path("saved signal.h5")
    native.write_bytes(b"synthetic native file")
    button = QPushButton("Choose file")
    surface.setCentralWidget(button)
    other_window = QWidget()
    other = QFileDialog(other_window, "Unrelated chooser", str(chooser_directory))
    other.setOption(QFileDialog.Option.DontUseNativeDialog)
    other.setFileMode(QFileDialog.FileMode.ExistingFile)
    button.clicked.connect(other.open)
    qapp.processEvents()
    driver = _user_input.ComponentDriver(surface)
    try:
        with pytest.raises(LookupError, match="No visible Qt file chooser"):
            driver.choose_file("Choose file", native)
        filename = _user_input.ComponentDriver(other).observe(
            object_name="fileNameEdit"
        )
        assert filename.visible
        assert filename.text == ""
    finally:
        other.close()
        other_window.close()


def test_file_chooser_reports_interrupted_filename_input(
    surface, chooser_directory: Path, qapp
) -> None:
    native = Path("native.h5")
    native.write_bytes(b"synthetic native file")
    button = QPushButton("Choose file")
    surface.setCentralWidget(button)

    dialog = QFileDialog(surface, "Open native data", str(chooser_directory))
    dialog.setOption(QFileDialog.Option.DontUseNativeDialog)
    filename = dialog.findChild(QLineEdit, "fileNameEdit")
    assert filename is not None
    other_window = QWidget()
    other = QFileDialog(other_window, "Unrelated chooser", str(chooser_directory))
    other.setOption(QFileDialog.Option.DontUseNativeDialog)

    def queue_rejection() -> None:
        QMetaObject.invokeMethod(dialog, "reject", Qt.ConnectionType.QueuedConnection)

    # Actual typing queues the modal switch on the Qt owner loop without a delay.
    filename.textEdited.connect(queue_rejection)
    dialog.rejected.connect(other.open)
    button.clicked.connect(dialog.exec)
    qapp.processEvents()
    driver = _user_input.ComponentDriver(surface)
    try:
        with pytest.raises(
            LookupError, match="stopped being active during filename input"
        ):
            driver.choose_file("Choose file", native)
        filename_in_other = _user_input.ComponentDriver(other).observe(
            object_name="fileNameEdit"
        )
        assert filename_in_other.visible
        assert filename_in_other.text == ""
    finally:
        other.close()
        other_window.close()


def test_file_chooser_saves_png_before_real_selection_closes_modal(
    surface, tmp_path, chooser_directory: Path, qapp
) -> None:
    native = Path("native.h5")
    native.write_bytes(b"synthetic native file")
    button = QPushButton("Choose with evidence")
    surface.setCentralWidget(button)
    # This external chooser is deliberately larger than the owner. A grab of the
    # owner after acceptance cannot satisfy the image-size assertions below.
    dialog = QFileDialog(
        surface, "Open native data", str(chooser_directory), "Data (*.h5)"
    )
    dialog.setOption(QFileDialog.Option.DontUseNativeDialog)
    dialog.setFileMode(QFileDialog.FileMode.ExistingFile)
    dialog.setFixedSize(900, 600)
    qapp.processEvents()

    def choose() -> None:
        if dialog.exec() == QDialog.DialogCode.Accepted:
            surface.statusBar().showMessage(f"Selected {dialog.selectedFiles()[0]}")

    button.clicked.connect(choose)
    driver = _user_input.ComponentDriver(surface)
    owner_shot = driver.screenshot(tmp_path / "owner.png")
    shot = tmp_path / "evidence" / "chooser.png"
    driver.choose_file("Choose with evidence", native, evidence=shot)
    assert shot.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    image = QImage(str(shot))
    assert image.size() == dialog.size() * dialog.devicePixelRatioF()
    assert image.size() != QImage(str(owner_shot)).size()
    assert driver.dialogs() == ()
    assert driver.status().text == f"Selected {native.resolve()}"


@pytest.mark.parametrize("bad_path_kind", ["missing", "directory"])
@pytest.mark.parametrize("opener_state", ["enabled", "disabled", "hidden"])
def test_file_chooser_rejects_bad_path_before_opener_side_effects(
    surface, tmp_path: Path, qapp, bad_path_kind: str, opener_state: str
) -> None:
    path = tmp_path / bad_path_kind
    expected: type[Exception] = FileNotFoundError
    if bad_path_kind == "directory":
        path.mkdir()
        expected = ValueError
    button = QPushButton("Safe synthetic opener")
    surface.setCentralWidget(button)
    clicked: list[bool] = []
    # A click has no modal side effect, so the old implementation cannot hang.
    button.clicked.connect(lambda: clicked.append(True))
    button.setEnabled(opener_state != "disabled")
    button.setVisible(opener_state != "hidden")
    qapp.processEvents()
    driver = _user_input.ComponentDriver(surface)
    errors: list[Exception] = []
    try:
        driver.choose_file("Safe synthetic opener", path)
    except (LookupError, OSError, RuntimeError, ValueError) as error:
        errors.append(error)
    assert len(errors) == 1 and type(errors[0]) is expected
    assert clicked == []
    assert driver.dialogs() == ()


@pytest.mark.parametrize("opener_state", ["disabled", "hidden", "clipped"])
def test_file_chooser_valid_path_unavailable_opener_is_noop(
    surface, tmp_path: Path, chooser_directory: Path, qapp, opener_state: str
) -> None:
    native = Path("native.h5")
    native.write_bytes(b"synthetic")
    scroll = QScrollArea()
    content = QWidget()
    content.setFixedSize(500, 1200)
    button = QPushButton("Unavailable chooser", content)
    button.move(10, 1000 if opener_state == "clipped" else 10)
    button.setEnabled(opener_state != "disabled")
    button.setVisible(opener_state != "hidden")
    clicked: list[bool] = []
    button.clicked.connect(lambda: clicked.append(True))
    scroll.setWidget(content)
    surface.setCentralWidget(scroll)
    qapp.processEvents()
    driver = _user_input.ComponentDriver(surface)
    shot = tmp_path / "must-not-exist.png"
    errors: list[Exception] = []
    try:
        driver.choose_file("Unavailable chooser", native, evidence=shot)
    except (LookupError, OSError, RuntimeError, ValueError) as error:
        errors.append(error)
    assert errors == []
    assert clicked == []
    assert driver.dialogs() == ()
    assert not shot.exists()
