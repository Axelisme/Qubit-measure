"""Output path selection and feedback for the dispersive Export area."""

from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QFormLayout,
    QGroupBox,
    QLabel,
    QPushButton,
    QWidget,
)
from ruamel.yaml.error import YAMLError

from zcu_tools.gui.app.analysis_project import default_output_name
from zcu_tools.gui.app.analysis_project.export_fields import (
    EntryQubitFields,
    SavePathField,
    SavePathLabels,
)
from zcu_tools.gui.app.dispersive.controller import Controller
from zcu_tools.gui.lifetime import LifetimeScope
from zcu_tools.gui.widgets.selectable_text import make_label_selectable

from .error_messages import friendly_io_message


class DispersiveExportBox(QGroupBox):
    """Keep output and optional writeback selections across pipeline changes."""

    def __init__(self, ctrl: Controller, parent: QWidget | None = None) -> None:
        """Create blank fields and route export on the controller's owner thread."""
        super().__init__("Export fit", parent)
        self._ctrl = ctrl
        self._scope = LifetimeScope(self)
        self._export = QPushButton("Export")
        self._message = QLabel()
        self._message.setObjectName("dispersive.export_message")
        self._message.setWordWrap(True)
        self._message.setTextFormat(Qt.TextFormat.PlainText)
        make_label_selectable(self._message)
        self._result = ""

        form = QFormLayout(self)
        self._path = SavePathField(
            form,
            SavePathLabels(
                label="Output:",
                path_name="dispersive.output_path",
                browse_name="dispersive.output_browse",
                chooser_title="Save dispersive output",
                replace_title="Replace output?",
                accessible_name="Output",
            ),
            default_name=self._default_name,
            on_changed=self._scope.callback(self.reset_message),
        )
        self._entry_fields = EntryQubitFields(
            form, on_changed=self._scope.callback(self.reset_message)
        )
        self._scope.add_cleanup(self._path.dispose)
        self._scope.add_cleanup(self._entry_fields.dispose)
        form.addRow(self._export)
        form.addRow(self._message)
        self._scope.connect(self._export.clicked, self._on_export)
        self.reset_message()

    def reset_message(self) -> None:
        """Drop the last export summary and refresh guidance from current inputs."""
        self._result = ""
        self._refresh()

    def dispose(self) -> None:
        """Retire chooser and form callbacks before window teardown."""
        self._scope.close()

    def _default_name(self) -> str:
        onetone = self._ctrl.state.onetone
        return default_output_name(onetone.name, "_dispersive.json") if onetone else ""

    def _refresh(self) -> None:
        reason = self._entry_fields.blocking_reason
        if not reason and not self._path.text:
            reason = "Enter an output path to export."
        if not reason and not self._ctrl.state.disp_fit.has_result:
            reason = "Accept g / r_f before exporting."
        self._export.setEnabled(not reason)
        self._message.setText(reason or self._result)

    def _on_export(self) -> None:
        path = self._path.text
        try:
            self._result = self._ctrl.export_params(
                path, self._entry_fields.export_target()
            )
        except OSError as exc:
            self._result = friendly_io_message("Export", path, exc)
        except (ValueError, RuntimeError, YAMLError) as exc:
            self._result = f"Export failed for {path}: {exc}"
        self._refresh()
