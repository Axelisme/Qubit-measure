"""Entry and qubit rows shared by the analysis apps' Export areas."""

from collections.abc import Callable
from pathlib import Path

from qtpy.QtCore import QSignalBlocker, Qt
from qtpy.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
)
from ruamel.yaml.error import YAMLError

from zcu_tools.gui.lifetime import LifetimeScope
from zcu_tools.gui.widgets.dialog_lifecycle import DialogRefStore
from zcu_tools.gui.widgets.file_dialog import nearest_existing
from zcu_tools.resources.entry import ResultEntry, snapshot
from zcu_tools.resources.entry.schema import ParameterDocument

from .core import ExportTarget, fluxonium_components, open_analysis_entry


def _alias_qubit(entry: ResultEntry, document: ParameterDocument) -> str:
    """Use a usable alias as a hint; alias failures do not block a manual choice."""
    try:
        aliases = entry.aliases().read()
        if aliases.error is None:
            return aliases.require_table().resolve("qubit", document)
    except (OSError, ValueError):
        pass
    return ""


class EntryQubitFields:
    """Add optional writeback controls to an analysis app's Export form."""

    def __init__(self, layout: QFormLayout, *, on_changed: Callable[[], None]) -> None:
        """Append rows to a widget-owned form and notify after each selection change.

        Both fields start blank. Reuse the rows across work-file changes to keep
        the operator's selection. Call dispose before deleting the form's widget.
        The callback reads blocking_reason to decide whether Export is usable.
        """
        self._scope = LifetimeScope(layout)
        self._on_changed = self._scope.callback(on_changed)
        self._parent = layout.parentWidget()
        self._refs = DialogRefStore()
        self._entry: ResultEntry | None = None
        self._target: ExportTarget | None = None
        self._path = QLineEdit()
        self._path.setObjectName("analysis.export.entry_path")
        self._path.setAccessibleName("Entry")
        browse = QPushButton("Browse…")
        browse.setObjectName("analysis.export.entry_browse")
        browse.setAccessibleName("Browse for entry")
        row = QHBoxLayout()
        row.addWidget(self._path, stretch=1)
        row.addWidget(browse)
        self._error = QLabel()
        self._error.setObjectName("analysis.export.entry_error")
        self._error.setWordWrap(True)
        self._error.setTextFormat(Qt.TextFormat.PlainText)
        self._error.hide()
        self._qubit = QComboBox()
        self._qubit.setObjectName("analysis.export.qubit")
        self._qubit.addItem("")
        self._qubit.setEnabled(False)
        layout.addRow("Entry:", row)
        layout.addRow("", self._error)
        layout.addRow("Qubit:", self._qubit)
        self._scope.connect(browse.clicked, self._browse)
        self._scope.connect(self._path.textChanged, self._load_entry)
        self._scope.connect(self._qubit.currentIndexChanged, self._select_qubit)

    @property
    def blocking_reason(self) -> str:
        """Return English guidance for an invalid/partial selection, otherwise ''."""
        if self._error.text():
            return "Choose a valid entry directory."
        if not self._path.text().strip() and self._qubit.currentText():
            return "Enter an entry directory or clear the qubit selection."
        if self._entry is not None and self._target is None:
            return (
                "Select a qubit to update, or clear Entry to export without writeback."
            )
        return ""

    def export_target(self) -> ExportTarget | None:
        """Return the selected target, or None when both fields are blank.

        A partial or invalid selection raises ValueError with operator guidance.
        The export owner still needs to validate the target against fresh global.
        """
        if self.blocking_reason:
            raise ValueError(self.blocking_reason)
        return self._target

    def dispose(self) -> None:
        """Stop handling form changes and deferred chooser callbacks."""
        self._scope.close()

    def _show_error(self, message: str) -> None:
        self._error.setText(message)
        self._error.setVisible(bool(message))

    def _load_entry(self, text: str) -> None:
        self._entry = None
        self._target = None
        self._show_error("")
        if not text.strip():
            # Keep the old selection visible so clearing Entry alone cannot
            # silently turn an intended writeback into a predictor-only export.
            self._on_changed()
            return
        with QSignalBlocker(self._qubit):
            self._qubit.clear()
            self._qubit.addItem("")
            self._qubit.setEnabled(False)
            self._populate_qubits(Path(text.strip()))
        self._select_qubit()

    def _populate_qubits(self, path: Path) -> None:
        try:
            entry = open_analysis_entry(path)
            document = snapshot(entry.parameters())
        except (OSError, ValueError, YAMLError) as exc:
            self._show_error(str(exc))
            return
        names = fluxonium_components(document)
        if not names:
            self._show_error(
                f"Entry {entry.result_path.name!r} has no fluxonium qubits."
            )
            return
        self._entry = entry
        self._qubit.addItems(names)
        self._qubit.setEnabled(True)
        default = _alias_qubit(entry, document)
        if default in names:
            self._qubit.setCurrentText(default)

    def _select_qubit(self) -> None:
        name = self._qubit.currentText()
        self._target = (
            ExportTarget(self._entry, name)
            if self._entry is not None and name
            else None
        )
        self._on_changed()

    def _browse(self) -> None:
        current = self._path.text().strip()
        start = nearest_existing(current) if current else str(Path.cwd())
        chooser = QFileDialog(self._parent, "Select entry directory", start)
        chooser.setOption(QFileDialog.Option.DontUseNativeDialog)
        chooser.setOption(QFileDialog.Option.ShowDirsOnly)
        chooser.setFileMode(QFileDialog.FileMode.Directory)
        chooser.setLabelText(QFileDialog.DialogLabel.Accept, "Choose")

        def finished(result: int) -> None:
            if result == QDialog.DialogCode.Accepted:
                (path,) = chooser.selectedFiles()
                if path == self._path.text():
                    self._load_entry(path)
                else:
                    self._path.setText(path)

        self._refs.open_transient(chooser, on_finished=self._scope.callback(finished))
