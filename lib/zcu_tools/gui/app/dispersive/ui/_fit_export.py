"""Output path selection and feedback for the dispersive Export area."""

from pathlib import Path

from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QDialog,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QWidget,
)
from ruamel.yaml.error import YAMLError

from zcu_tools.gui.app.analysis_project.export_fields import EntryQubitFields
from zcu_tools.gui.app.dispersive.controller import Controller
from zcu_tools.gui.lifetime import LifetimeScope
from zcu_tools.gui.widgets.dialog_lifecycle import DialogRefStore
from zcu_tools.gui.widgets.dialog_presenter import (
    DestructiveConfirmation,
    QtDialogPresenter,
)
from zcu_tools.gui.widgets.file_dialog import nearest_existing
from zcu_tools.gui.widgets.selectable_text import make_label_selectable

from .error_messages import friendly_io_message


class DispersiveExportBox(QGroupBox):
    """Keep output and optional writeback selections across pipeline changes."""

    def __init__(self, ctrl: Controller, parent: QWidget | None = None) -> None:
        """Create blank fields and route export on the controller's owner thread."""
        super().__init__("Export fit", parent)
        self._ctrl = ctrl
        self._scope = LifetimeScope(self)
        self._refs = DialogRefStore()
        self._dialogs = QtDialogPresenter(self._refs)
        self._path = QLineEdit()
        self._path.setObjectName("dispersive.output_path")
        self._path.setAccessibleName("Output")
        browse = QPushButton("Browse…")
        browse.setObjectName("dispersive.output_browse")
        browse.setAccessibleName("Browse for output")
        row = QHBoxLayout()
        row.addWidget(self._path, stretch=1)
        row.addWidget(browse)
        self._export = QPushButton("Export")
        self._message = QLabel()
        self._message.setObjectName("dispersive.export_message")
        self._message.setWordWrap(True)
        self._message.setTextFormat(Qt.TextFormat.PlainText)
        make_label_selectable(self._message)
        self._result = ""

        form = QFormLayout(self)
        form.addRow("Output:", row)
        self._entry_fields = EntryQubitFields(
            form, on_changed=self._scope.callback(self.reset_message)
        )
        form.addRow(self._export)
        form.addRow(self._message)
        self._scope.connect(self._path.textChanged, self.reset_message)
        self._scope.connect(browse.clicked, self._browse)
        self._scope.connect(self._export.clicked, self._on_export)
        self.reset_message()

    def reset_message(self) -> None:
        """Drop the last export summary and refresh guidance from current inputs."""
        self._result = ""
        self._refresh()

    def dispose(self) -> None:
        """Retire chooser and form callbacks before window teardown."""
        self._scope.close()
        self._entry_fields.dispose()

    def _refresh(self) -> None:
        reason = self._entry_fields.blocking_reason
        if not reason and not self._path.text().strip():
            reason = "Enter an output path to export."
        if not reason and not self._ctrl.state.disp_fit.has_result:
            reason = "Accept g / r_f before exporting."
        self._export.setEnabled(not reason)
        self._message.setText(reason or self._result)

    def _browse(self) -> None:
        current = self._path.text().strip()
        previous = Path(current).expanduser()
        start = nearest_existing(str(previous.parent)) if current else str(Path.cwd())
        chooser = QFileDialog(
            self, "Save dispersive output", start, "JSON (*.json);;All files (*)"
        )
        chooser.setOption(QFileDialog.Option.DontUseNativeDialog)
        chooser.setOption(QFileDialog.Option.DontConfirmOverwrite)
        chooser.setAcceptMode(QFileDialog.AcceptMode.AcceptSave)
        chooser.setFileMode(QFileDialog.FileMode.AnyFile)
        chooser.setDefaultSuffix("json")
        if current:
            chooser.selectFile(previous.name)

        def finished(result: int) -> None:
            if result == QDialog.DialogCode.Accepted:
                (name,) = chooser.selectedFiles()
                self._choose_path(name)

        self._refs.open_transient(chooser, on_finished=self._scope.callback(finished))

    def _choose_path(self, name: str) -> None:
        path = Path(name)
        if not (path.exists() or path.is_symlink()):
            self._path.setText(name)
            return

        def decided(*, confirmed: bool) -> None:
            if confirmed:
                self._path.setText(name)

        decide = self._scope.callback(decided)
        self._dialogs.destructive_confirm(
            self,
            DestructiveConfirmation(
                title="Replace output?",
                message=f"Replace the existing file on Export?\n{name}",
                action_text="Replace",
            ),
            on_decision=lambda confirmed: decide(confirmed=confirmed),
        )

    def _on_export(self) -> None:
        path = self._path.text().strip()
        try:
            self._result = self._ctrl.export_params(
                path, self._entry_fields.export_target()
            )
        except OSError as exc:
            self._result = friendly_io_message("Export", path, exc)
        except (ValueError, RuntimeError, YAMLError) as exc:
            self._result = f"Export failed for {path}: {exc}"
        self._refresh()
