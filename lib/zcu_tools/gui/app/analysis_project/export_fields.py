"""Path and qubit rows shared by the analysis apps' Export areas."""

from collections.abc import Callable
from dataclasses import dataclass
from os.path import expanduser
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
from zcu_tools.gui.widgets.dialog_presenter import (
    DestructiveConfirmation,
    QtDialogPresenter,
)
from zcu_tools.gui.widgets.file_dialog import nearest_existing
from zcu_tools.resources.entry import ResultEntry, snapshot
from zcu_tools.resources.entry.schema import ParameterDocument

from .core import ExportTarget, fluxonium_components, open_analysis_entry


@dataclass(frozen=True, kw_only=True)
class SavePathLabels:
    """Visible labels and stable control names for one export path field."""

    label: str
    path_name: str
    browse_name: str
    chooser_title: str
    replace_title: str
    accessible_name: str = ""


class SavePathField:
    """Add a path and Browse button to an analysis app's Export form."""

    def __init__(
        self,
        form: QFormLayout,
        labels: SavePathLabels,
        *,
        default_name: Callable[[], str],
        on_changed: Callable[[], None],
    ) -> None:
        """Bind selection to a widget-owned form without writing any file.

        The field starts blank. Browse calls default_name only when the field
        is blank; return a basename, or an empty string to leave it blank.
        on_changed runs after the selection text changes.
        """
        parent = form.parentWidget()
        if parent is None:
            raise ValueError("SavePathField requires a widget-owned form")
        self._parent = parent
        self._scope = LifetimeScope(form)
        self._refs = DialogRefStore()
        self._dialogs = QtDialogPresenter(self._refs)
        self._labels = labels
        self._default_name = default_name

        self._path = QLineEdit()
        self._path.setObjectName(labels.path_name)
        browse = QPushButton("Browse…")
        browse.setObjectName(labels.browse_name)
        if labels.accessible_name:
            self._path.setAccessibleName(labels.accessible_name)
            browse.setAccessibleName(f"Browse for {labels.accessible_name.lower()}")
        row = QHBoxLayout()
        row.addWidget(self._path, stretch=1)
        row.addWidget(browse)
        form.addRow(labels.label, row)

        def changed(_text: str) -> None:
            on_changed()

        self._scope.connect(self._path.textChanged, changed)
        self._scope.connect(browse.clicked, self._browse)

    @property
    def text(self) -> str:
        """Return the trimmed user selection; controllers expand it for export."""
        return self._path.text().strip()

    def dispose(self) -> None:
        """Retire pending chooser and confirmation callbacks."""
        self._scope.close()

    def _browse(self) -> None:
        current = self.text
        previous = Path(expanduser(current))
        start = nearest_existing(str(previous.parent)) if current else str(Path.cwd())
        chooser = QFileDialog(
            self._parent,
            self._labels.chooser_title,
            start,
            "JSON (*.json);;All files (*)",
        )
        chooser.setOption(QFileDialog.Option.DontUseNativeDialog)
        # Confirm asynchronously after the chooser closes.
        chooser.setOption(QFileDialog.Option.DontConfirmOverwrite)
        chooser.setAcceptMode(QFileDialog.AcceptMode.AcceptSave)
        chooser.setFileMode(QFileDialog.FileMode.AnyFile)
        chooser.setDefaultSuffix("json")
        name = previous.name if current else self._default_name()
        if name:
            chooser.selectFile(name)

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

        confirm = self._scope.callback(decided)
        self._dialogs.destructive_confirm(
            self._parent,
            DestructiveConfirmation(
                title=self._labels.replace_title,
                message=f"Replace the existing file on Export?\n{name}",
                action_text="Replace",
            ),
            on_decision=lambda confirmed: confirm(confirmed=confirmed),
        )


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
            self._populate_qubits(Path(expanduser(text.strip())))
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
        start = nearest_existing(expanduser(current)) if current else str(Path.cwd())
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
