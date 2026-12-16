"""Path selection and result presentation for the J4 Export area."""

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
from zcu_tools.gui.app.fluxdep.controller import Controller
from zcu_tools.gui.app.fluxdep.core import FitExportReceipt
from zcu_tools.gui.expected_error import FailedPreconditionError, InvalidInputError
from zcu_tools.gui.lifetime import LifetimeScope
from zcu_tools.gui.widgets.dialog_lifecycle import DialogRefStore
from zcu_tools.gui.widgets.dialog_presenter import (
    DestructiveConfirmation,
    QtDialogPresenter,
)
from zcu_tools.gui.widgets.file_dialog import nearest_existing
from zcu_tools.gui.widgets.selectable_text import make_label_selectable
from zcu_tools.resources.document_store import ConflictError, LockTimeoutError

from .error_messages import friendly_io_message


def _export_summary(receipt: FitExportReceipt) -> str:
    count = len(receipt.spectrums)
    sources = "1 aligned spectrum" if count == 1 else f"{count} aligned spectra"
    return "\n".join(
        (
            f"Predictor written using {sources}.",
            f"Offset: {receipt.frame.offset:.6g} Φ₀",
            *(
                f"{name}: {device.period:+.6g} {device.unit}/Φ₀"
                for name, device in receipt.frame.devices.items()
            ),
            *_component_summary(receipt),
            *receipt.warnings,
        )
    )


def _component_summary(receipt: FitExportReceipt) -> list[str]:
    if receipt.component is None:
        return []
    lines = [f"Updated component {receipt.component!r}."]
    for name, (old, new) in receipt.period_changes.items():
        change = f"{new:+.6g} (new)" if old is None else f"{old:+.6g} → {new:+.6g}"
        lines.append(f"{name}: {change}")
    return lines


class PredictorExportBox(QGroupBox):
    """Keep predictor and writeback selections, and present export feedback."""

    def __init__(self, ctrl: Controller, parent: QWidget | None = None) -> None:
        """Bind blank Export controls to the owner-thread controller."""
        super().__init__("Export", parent)
        self._ctrl = ctrl
        self._scope = LifetimeScope(self)
        self._refs = DialogRefStore()
        self._dialogs = QtDialogPresenter(self._refs)
        self._result = ""

        self._path = QLineEdit()
        self._path.setObjectName("fluxdep.fit.predictor_path")
        browse = QPushButton("Browse…")
        browse.setObjectName("fluxdep.fit.predictor_browse")
        path_row = QHBoxLayout()
        path_row.addWidget(self._path, stretch=1)
        path_row.addWidget(browse)
        self._export = QPushButton("Export")
        self._export.setObjectName("fluxdep.fit.export_params")
        self._message = QLabel()
        self._message.setObjectName("fluxdep.fit.export_message")
        self._message.setAccessibleName("Export message")
        self._message.setWordWrap(True)
        self._message.setTextFormat(Qt.TextFormat.PlainText)
        make_label_selectable(self._message)

        layout = QFormLayout(self)
        layout.addRow("Predictor:", path_row)
        self._entry_fields = EntryQubitFields(
            layout, on_changed=self._scope.callback(self.clear_result)
        )
        layout.addRow(self._export)
        layout.addRow(self._message)
        self._scope.connect(self._path.textChanged, self.clear_result)
        self._scope.connect(browse.clicked, self._browse)
        self._scope.connect(self._export.clicked, self._on_export)
        self.refresh()

    def refresh(self) -> None:
        """Update Export readiness from the current selections and publications."""
        reason = self._entry_fields.blocking_reason
        if not reason and not self._path.text().strip():
            reason = "Enter a predictor path to export."
        if not reason:
            try:
                self._ctrl.exportable_fit_params()
            except FailedPreconditionError as exc:
                reason = str(exc)
        self._export.setEnabled(not reason)
        self._message.setText(reason or self._result)

    def dispose(self) -> None:
        """Retire pending chooser callbacks and control signals before teardown."""
        self._scope.close()
        self._entry_fields.dispose()

    def clear_result(self) -> None:
        """Clear the previous receipt without changing any selection."""
        self._result = ""
        self.refresh()

    def _browse(self) -> None:
        current = self._path.text().strip()
        previous = Path(current)
        start = nearest_existing(str(previous.parent)) if current else str(Path.cwd())
        chooser = QFileDialog(
            self, "Save predictor", start, "JSON (*.json);;All files (*)"
        )
        chooser.setOption(QFileDialog.Option.DontUseNativeDialog)
        # Ask asynchronously after accepting the chooser; do not nest event loops.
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
        if not Path(name).exists():
            self._path.setText(name)
            return

        def decided(*, confirmed: bool) -> None:
            if confirmed:
                self._path.setText(name)

        confirm = self._scope.callback(decided)
        self._dialogs.destructive_confirm(
            self,
            DestructiveConfirmation(
                title="Replace predictor?",
                message=f"Replace the existing file on Export?\n{name}",
                action_text="Replace",
            ),
            on_decision=lambda confirmed: confirm(confirmed=confirmed),
        )

    def _on_export(self) -> None:
        path = self._path.text().strip()
        try:
            receipt = self._ctrl.export_params(path, self._entry_fields.export_target())
        except OSError as exc:
            self._result = friendly_io_message("Export", path, exc)
        except (
            ValueError,
            FailedPreconditionError,
            InvalidInputError,
            ConflictError,
            LockTimeoutError,
            YAMLError,
        ) as exc:
            self._result = f"Export failed: {exc}"
        else:
            self._result = _export_summary(receipt)
        self.refresh()
