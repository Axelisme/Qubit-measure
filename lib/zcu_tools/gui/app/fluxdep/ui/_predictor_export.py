"""Path selection and result presentation for the J4 Export area."""

from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QFormLayout,
    QFrame,
    QGroupBox,
    QLabel,
    QPushButton,
    QScrollArea,
    QWidget,
)
from ruamel.yaml.error import YAMLError

from zcu_tools.gui.app.analysis_project import default_output_name
from zcu_tools.gui.app.analysis_project.export_fields import (
    EntryQubitFields,
    SavePathField,
    SavePathLabels,
)
from zcu_tools.gui.app.fluxdep.controller import Controller
from zcu_tools.gui.app.fluxdep.core import FitExportReceipt
from zcu_tools.gui.expected_error import FailedPreconditionError, InvalidInputError
from zcu_tools.gui.lifetime import LifetimeScope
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


class _ReceiptScroll(QScrollArea):
    """Request the wrapped label's height while letting the form shrink it."""

    def __init__(self, message: QLabel) -> None:
        super().__init__()
        self._message = message
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setWidget(message)
        policy = self.sizePolicy()
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)
        self.setMinimumHeight(message.fontMetrics().lineSpacing())

    def heightForWidth(self, a0: int) -> int:
        """Return the label height at the width available without a scrollbar."""
        return self._message.heightForWidth(a0)


class PredictorExportBox(QGroupBox):
    """Keep predictor and writeback selections, and present export feedback."""

    def __init__(self, ctrl: Controller, parent: QWidget | None = None) -> None:
        """Bind blank Export controls to the owner-thread controller."""
        super().__init__("Export", parent)
        self._ctrl = ctrl
        self._scope = LifetimeScope(self)
        self._result = ""

        self._export = QPushButton("Export")
        self._export.setObjectName("fluxdep.fit.export_params")
        self._message = QLabel()
        self._message.setObjectName("fluxdep.fit.export_message")
        self._message.setAccessibleName("Export message")
        self._message.setWordWrap(True)
        self._message.setTextFormat(Qt.TextFormat.PlainText)
        self._message.setAlignment(Qt.AlignmentFlag.AlignTop)
        make_label_selectable(self._message)
        self._receipt = _ReceiptScroll(self._message)

        layout = QFormLayout(self)
        self._path = SavePathField(
            layout,
            SavePathLabels(
                label="Predictor:",
                path_name="fluxdep.fit.predictor_path",
                browse_name="fluxdep.fit.predictor_browse",
                chooser_title="Save predictor",
                replace_title="Replace predictor?",
            ),
            default_name=lambda: default_output_name(
                next(iter(ctrl.state.spectrums), ""), "_predictor.json"
            ),
            on_changed=self._scope.callback(self.clear_result),
        )
        self._entry_fields = EntryQubitFields(
            layout, on_changed=self._scope.callback(self.clear_result)
        )
        self._scope.add_cleanup(self._path.dispose)
        self._scope.add_cleanup(self._entry_fields.dispose)
        layout.addRow(self._export)
        layout.addRow(self._receipt)
        self._scope.connect(self._export.clicked, self._on_export)
        self.refresh()

    def refresh(self) -> None:
        """Update Export readiness from the current selections and publications."""
        reason = self._entry_fields.blocking_reason
        if not reason and not self._path.text:
            reason = "Enter a predictor path to export."
        if not reason:
            try:
                self._ctrl.exportable_fit_params()
            except FailedPreconditionError as exc:
                reason = str(exc)
        self._export.setEnabled(not reason)
        text = reason or self._result
        if self._message.text() != text:
            self._message.setText(text)
            self._receipt.updateGeometry()
            bar = self._receipt.verticalScrollBar()
            assert bar is not None
            bar.setValue(0)

    def dispose(self) -> None:
        """Retire pending chooser callbacks and control signals before teardown."""
        self._scope.close()

    def clear_result(self) -> None:
        """Clear the previous receipt without changing any selection."""
        self._result = ""
        self.refresh()

    def _on_export(self) -> None:
        path = self._path.text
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
