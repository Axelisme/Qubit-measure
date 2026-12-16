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
)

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
            *receipt.warnings,
        )
    )


class PredictorExportBox(QGroupBox):
    """Keep the predictor path and present export readiness and its latest result."""

    def __init__(self, ctrl: Controller, *, predictor_path: str) -> None:
        """Bind to the owner-thread controller and show the window's current path."""
        super().__init__("Export")
        self._ctrl = ctrl
        self._scope = LifetimeScope(self)
        self._refs = DialogRefStore()
        self._dialogs = QtDialogPresenter(self._refs)
        self._result = ""

        self._path = QLineEdit()
        self._path.setObjectName("fluxdep.fit.predictor_path")
        self._path.setText(predictor_path)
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
        layout.addRow(self._export)
        layout.addRow(self._message)
        self._scope.connect(self._path.textChanged, self._on_path_changed)
        self._scope.connect(browse.clicked, self._browse)
        self._scope.connect(self._export.clicked, self._on_export)
        self.refresh()

    @property
    def predictor_path(self) -> str:
        """Return the displayed path, which can be empty."""
        return self._path.text()

    def refresh(self) -> None:
        """Update Export readiness from the current path and publications."""
        reason = ""
        if not self._path.text().strip():
            reason = "Enter a predictor path to export."
        else:
            try:
                self._ctrl.exportable_fit_params()
            except FailedPreconditionError as exc:
                reason = str(exc)
        self._export.setEnabled(not reason)
        self._message.setText(reason or self._result)

    def dispose(self) -> None:
        """Retire pending chooser callbacks and control signals before teardown."""
        self._scope.close()

    def _on_path_changed(self) -> None:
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
            receipt = self._ctrl.export_params(path)
        except OSError as exc:
            self._result = friendly_io_message("Export", path, exc)
        except (ValueError, FailedPreconditionError, InvalidInputError) as exc:
            self._result = f"Export failed: {exc}"
        else:
            self._result = _export_summary(receipt)
        self.refresh()
