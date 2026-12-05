"""Shared Metadata block and Key/Value editor for module-entry hosts."""

from __future__ import annotations

import json
import sys
from collections import Counter
from collections.abc import Callable
from io import StringIO

from pydantic import JsonValue, TypeAdapter, ValidationError
from PyQt6.QtCore import pyqtSignal
from qtpy.QtCore import QEvent, QObject, QSignalBlocker, Qt
from qtpy.QtGui import QBrush, QFontDatabase, QKeyEvent, QPalette
from qtpy.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QStyledItemDelegate,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from ruamel.yaml import YAML, YAMLError

from zcu_tools.cfg_model import ModuleMetadata
from zcu_tools.gui.lifetime import LifetimeScope
from zcu_tools.gui.widgets import (
    error_colour,
    mixed_colour,
    secondary_colour,
    set_foreground,
)
from zcu_tools.gui.widgets.selectable_text import make_label_selectable

_METADATA = TypeAdapter(ModuleMetadata)


def _flow(value: JsonValue) -> str:
    yaml = YAML()
    yaml.default_flow_style = True
    yaml.width = sys.maxsize
    stream = StringIO()
    yaml.dump(value, stream)
    text = stream.getvalue().removesuffix("\n").removesuffix("\n...")
    # YAML can emit literal newlines inside quoted strings. A JSON spelling
    # keeps those values on one line and is also accepted as YAML flow.
    if text.splitlines() == [text]:
        return text
    return json.dumps(value, ensure_ascii=False).translate(
        {0x85: r"\u0085", 0x2028: r"\u2028", 0x2029: r"\u2029"}
    )


def _metadata_rows(
    rows: list[tuple[str, str]],
) -> tuple[ModuleMetadata, dict[int, str]]:
    counts = Counter(key for key, _ in rows)
    errors: dict[int, str] = {}
    result: ModuleMetadata = {}
    for row, (key, text) in enumerate(rows):
        if not key:
            errors[row] = "Key must not be empty."
        elif counts[key] > 1:
            errors[row] = f"Duplicate key {key!r}."
        else:
            try:
                # Use a fresh loader; a parse failure can leave its parser state dirty.
                value: object = YAML(typ="safe", pure=True).load(text)
            except (YAMLError, ValueError, OverflowError, RecursionError) as exc:
                errors[row] = f"Invalid YAML: {str(exc).splitlines()[0]}"
                continue
            try:
                result.update(_METADATA.validate_python({key: value}))
            except ValidationError as exc:
                errors[row] = exc.errors()[0]["msg"].removeprefix("Value error, ")
            except RecursionError:
                errors[row] = "Metadata is nested too deeply."
    return result, errors


class ModuleMetadataBlock(QGroupBox):
    """Show module metadata and delegate accepted replacements to the host.

    The block starts hidden; install a module with show_entry. OK passes a
    validated, detached mapping to commit. Returning None confirms the write
    or draft update; returning an error message keeps the popup and input open.
    The host owns any persistence. Cancel, Escape and Close never call commit.
    """

    def __init__(
        self, parent: QWidget, commit: Callable[[ModuleMetadata], str | None]
    ) -> None:
        """Attach the block to parent and use commit for each valid popup submission."""
        super().__init__("Metadata", parent)
        self._scope = LifetimeScope(self)
        self._commit = self._scope.callback(commit)
        self._name = ""
        self._metadata: ModuleMetadata = {}
        self._popup: _MetadataDialog | None = None
        layout = QHBoxLayout(self)
        self._summary = QPlainTextEdit()
        self._summary.setObjectName("moduleMetadata.summary")
        self._summary.setReadOnly(True)
        self._summary.setTabChangesFocus(True)
        self._summary.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self._summary.setFont(
            QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        )
        layout.addWidget(self._summary, stretch=1)
        self._edit = QPushButton("Edit…")
        self._edit.setAutoDefault(False)
        self._scope.connect(self._edit.clicked, self._open)
        self._scope.add_cleanup(self._close_popup)
        layout.addWidget(self._edit, alignment=Qt.AlignmentFlag.AlignTop)
        self.hide()

    def close(self) -> bool:
        """Retire the block and discard any open popup without committing."""
        self._scope.close()
        return super().close()

    def show_entry(self, name: str, metadata: ModuleMetadata) -> None:
        """Display the named module and its validated, host-owned metadata snapshot."""
        self._name = name
        self._metadata = metadata
        keys = list(metadata)
        if "desc" in metadata:
            keys.remove("desc")
            keys.insert(0, "desc")
        self._summary.setPlainText(
            "\n".join(
                f"{key if key.splitlines() == [key] else _flow(key)} = {_flow(metadata[key])}"
                for key in keys
            )
            or "(none)"
        )
        line_height = self._summary.fontMetrics().lineSpacing()
        self._summary.setFixedHeight(max(2, min(len(keys), 5)) * line_height + 12)
        self.show()

    def clear_entry(self) -> None:
        """Discard any popup input and hide the block before retiring its entry."""
        self._close_popup()
        self._metadata = {}
        self.hide()

    def set_read_only(self, *, read_only: bool) -> None:
        """Keep the summary readable; locking also discards any open popup."""
        if read_only:
            self._close_popup()
        self._edit.setEnabled(not read_only)

    def is_editing(self) -> bool:
        """Return whether the popup holds an open draft for this module."""
        return self._popup is not None

    def _close_popup(self) -> None:
        if self._popup is not None:
            self._popup.reject()

    def _open(self) -> None:
        if self._popup is not None:
            return
        popup = _MetadataDialog(self, self._name, self._metadata, self._replace)
        popup.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        popup.on_done(self._popup_closed)
        self._popup = popup
        popup.open()

    def _replace(self, metadata: ModuleMetadata) -> str | None:
        error = self._commit(metadata)
        if error is None and not self._scope.closed and self._popup is not None:
            self.show_entry(self._name, metadata)
        return error

    def _popup_closed(self) -> None:
        self._popup = None


class _CellEditor(QStyledItemDelegate):
    """Let Escape discard the popup even while Qt is editing a table cell."""

    dismissed = pyqtSignal()

    def eventFilter(self, object: QObject | None, event: QEvent | None) -> bool:
        if (
            isinstance(event, QKeyEvent)
            and event.type() == QEvent.Type.KeyPress
            and event.key() == Qt.Key.Key_Escape
        ):
            self.dismissed.emit()
            return True
        return super().eventFilter(object, event)


class _MetadataDialog(QDialog):
    def __init__(
        self,
        parent: QWidget,
        name: str,
        metadata: ModuleMetadata,
        commit: Callable[[ModuleMetadata], str | None],
    ) -> None:
        super().__init__(parent)
        self._commit = commit
        self._scope = LifetimeScope(self)
        self.setWindowTitle(f"Metadata — {name}")
        self.resize(520, 320)
        layout = QVBoxLayout(self)
        self._hint = QLabel(
            "Value accepts YAML flow: 0.9992, text, [0.9988, 0.9995], {p_ref: 0.998}"
        )
        self._hint.setWordWrap(True)
        layout.addWidget(self._hint)

        self._table = self._build_table()
        for key, value in metadata.items():
            self._insert_row(key, _flow(value))
        layout.addWidget(self._table, stretch=1)

        actions = QHBoxLayout()
        add = QPushButton("Add")
        self._remove = QPushButton("Remove")
        for button in (add, self._remove):
            button.setAutoDefault(False)
            actions.addWidget(button)
        actions.addStretch()
        layout.addLayout(actions)

        self._error = QLabel()
        self._error.setObjectName("moduleMetadata.errors")
        self._error.setTextFormat(Qt.TextFormat.PlainText)
        self._error.setWordWrap(True)
        make_label_selectable(self._error)
        layout.addWidget(self._error)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        ok = buttons.button(QDialogButtonBox.StandardButton.Ok)
        assert ok is not None
        self._ok = ok
        layout.addWidget(buttons)
        self._scope.connect(add.clicked, self._add_row)
        self._scope.connect(self._remove.clicked, self._remove_row)
        self._scope.connect(self._table.itemChanged, self._edited)
        self._scope.connect(self._table.currentCellChanged, self._update_remove)
        self._scope.connect(buttons.rejected, lambda: self.reject())
        self._scope.connect(buttons.accepted, self._submit)
        self._refresh_colours()
        self._update_remove()
        self._edited()

    def _build_table(self) -> QTableWidget:
        table = QTableWidget(0, 2)
        table.setObjectName("moduleMetadata.rows")
        table.setHorizontalHeaderLabels(["Key", "Value"])
        vertical = table.verticalHeader()
        horizontal = table.horizontalHeader()
        assert vertical is not None and horizontal is not None
        vertical.hide()
        horizontal.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        delegate = _CellEditor(table)
        table.setItemDelegate(delegate)
        self._scope.connect(delegate.dismissed, lambda: self.reject())
        table.setColumnWidth(0, 150)
        table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        return table

    def on_done(self, callback: Callable[[], None]) -> None:
        """Release the owner's popup reference on completion or retirement."""
        self._scope.add_cleanup(callback)

    def done(self, a0: int) -> None:
        self._scope.close()
        super().done(a0)

    def changeEvent(self, a0: QEvent | None) -> None:
        super().changeEvent(a0)
        if a0 is not None and a0.type() == QEvent.Type.PaletteChange:
            self._refresh_colours()
            self._edited()

    def _refresh_colours(self) -> None:
        set_foreground(self._hint, secondary_colour(self))
        set_foreground(self._error, error_colour(self))

    def _insert_row(self, key: str, value: str) -> QTableWidgetItem:
        row = self._table.rowCount()
        self._table.insertRow(row)
        item = QTableWidgetItem(key)
        self._table.setItem(row, 0, item)
        self._table.setItem(row, 1, QTableWidgetItem(value))
        return item

    def _add_row(self) -> None:
        with QSignalBlocker(self._table):
            key = self._insert_row("", "")
        self._table.setCurrentItem(key)
        self._table.editItem(key)
        self._edited()

    def _remove_row(self) -> None:
        row = self._table.currentRow()
        if row >= 0:
            self._table.removeRow(row)
            self._edited()

    def _update_remove(self) -> None:
        self._remove.setEnabled(self._table.currentRow() >= 0)

    def _row(self, row: int) -> tuple[QTableWidgetItem, QTableWidgetItem]:
        key, value = self._table.item(row, 0), self._table.item(row, 1)
        assert key is not None and value is not None
        return key, value

    def _validate(self) -> tuple[ModuleMetadata, dict[int, str]]:
        rows = [self._row(row) for row in range(self._table.rowCount())]
        return _metadata_rows([(key.text(), value.text()) for key, value in rows])

    def _edited(self) -> None:
        _, errors = self._validate()
        red = error_colour(self)
        base = self._table.palette().color(QPalette.ColorRole.Base)
        tint = QBrush(mixed_colour(base, red, 0.10))
        with QSignalBlocker(self._table):
            for row in range(self._table.rowCount()):
                for item in self._row(row):
                    item.setForeground(QBrush(red) if row in errors else QBrush())
                    item.setBackground(tint if row in errors else QBrush())
        self._ok.setEnabled(not errors)
        self._show_errors(
            "\n".join(f"Row {row + 1}: {error}" for row, error in errors.items())
        )

    def _show_errors(self, message: str) -> None:
        self._error.setText(message)
        self._error.setVisible(bool(message))

    def _submit(self) -> None:
        metadata, errors = self._validate()
        if errors:
            self._edited()
            return
        error = self._commit(metadata)
        if self._scope.closed:
            return
        if error is None:
            self.accept()
        else:
            self._show_errors(error)
