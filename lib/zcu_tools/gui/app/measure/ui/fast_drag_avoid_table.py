"""Qt table and numeric commit policy for the designer's RF avoidance windows."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from PyQt6.QtCore import pyqtSignal
from qtpy.QtCore import QAbstractTableModel, QModelIndex, QRegularExpression, Qt
from qtpy.QtGui import QRegularExpressionValidator
from qtpy.QtWidgets import (
    QAbstractItemView,
    QHeaderView,
    QLineEdit,
    QSizePolicy,
    QStyledItemDelegate,
    QTableView,
    QWidget,
)

from zcu_tools.analysis.fast_drag import AvoidLine
from zcu_tools.gui.lifetime import LifetimeScope

if TYPE_CHECKING:
    from qtpy.QtWidgets import QStyleOptionViewItem

_COLUMNS = ("頻率 (MHz)", "半寬 (MHz)", "權重", "光子數")
_PHOTONS = 3
_VISIBLE_ROWS = 8
_ROOT_INDEX = QModelIndex()
# Positive RF limit shared by the carrier and editable table frequencies.
MAX_FREQUENCY_MHZ = 100_000
_MAX_LINE_PARAMETER = 100_000
# Allow unfinished numeric prefixes through Qt's commit gate. The model
# accepts only complete values in range and otherwise keeps the previous cell.
_DECIMAL = r"[+-]?(?:(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]*)?|\.?)"
_INTEGER = r"[+-]?[0-9]*"


class _NumericDelegate(QStyledItemDelegate):
    def createEditor(
        self, parent: QWidget | None, option: QStyleOptionViewItem, index: QModelIndex
    ) -> QWidget:
        del option
        editor = QLineEdit(parent)
        expression = _INTEGER if index.column() == _PHOTONS else _DECIMAL
        editor.setValidator(
            QRegularExpressionValidator(QRegularExpression(expression), editor)
        )
        return editor


def _edit_photons(line: AvoidLine, text: str) -> AvoidLine:
    digits = text[1:] if text.startswith(("-", "+")) else text
    if not digits.isascii() or not digits.isdigit():
        return line
    # Clamp the signed integer even if it exceeds Python's digit limit.
    photons = 1 if text.startswith("-") or digits.lstrip("0") in ("", "1") else 2
    return replace(line, photons=photons)


def _edit_line(line: AvoidLine, column: int, text: str) -> AvoidLine:
    if column == _PHOTONS:
        return _edit_photons(line, text)
    try:
        number = float(text)
    except ValueError:
        return line
    lower, upper = (
        (-MAX_FREQUENCY_MHZ, MAX_FREQUENCY_MHZ)
        if column == 0
        else (0, _MAX_LINE_PARAMETER)
    )
    if not lower <= number <= upper:
        return line
    if column == 0:
        return replace(line, freq_mhz=number)
    if column == 1:
        return replace(line, half_width_mhz=number)
    return replace(line, weight=number)


class _AvoidLineModel(QAbstractTableModel):
    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.lines: list[AvoidLine] = []

    def rowCount(self, parent: QModelIndex = _ROOT_INDEX) -> int:
        return 0 if parent.isValid() else len(self.lines)

    def columnCount(self, parent: QModelIndex = _ROOT_INDEX) -> int:
        return 0 if parent.isValid() else len(_COLUMNS)

    def headerData(
        self,
        section: int,
        orientation: Qt.Orientation,
        role: int = Qt.ItemDataRole.DisplayRole,
    ) -> str | None:
        if (
            orientation == Qt.Orientation.Horizontal
            and role == Qt.ItemDataRole.DisplayRole
            and 0 <= section < len(_COLUMNS)
        ):
            return _COLUMNS[section]
        return None

    def data(
        self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole
    ) -> str | None:
        if not index.isValid() or role not in (
            Qt.ItemDataRole.DisplayRole,
            Qt.ItemDataRole.EditRole,
        ):
            return None
        line = self.lines[index.row()]
        values = (line.freq_mhz, line.half_width_mhz, line.weight, line.photons)
        return str(values[index.column()]).removesuffix(".0")

    def flags(self, index: QModelIndex) -> Qt.ItemFlag:
        base = super().flags(index)
        return base | Qt.ItemFlag.ItemIsEditable if index.isValid() else base

    def setData(
        self, index: QModelIndex, value: object, role: int = Qt.ItemDataRole.EditRole
    ) -> bool:
        if (
            not index.isValid()
            or role != Qt.ItemDataRole.EditRole
            or not isinstance(value, str)
        ):
            return False
        row = index.row()
        source = self.lines[row]
        updated = _edit_line(source, index.column(), value)
        if updated != source:
            self.lines[row] = updated
            self.dataChanged.emit(index, index, [role, Qt.ItemDataRole.DisplayRole])
        return True

    def append_line(self, line: AvoidLine) -> None:
        row = len(self.lines)
        self.beginInsertRows(QModelIndex(), row, row)
        self.lines.append(line)
        self.endInsertRows()

    def remove_line(self, row: int) -> None:
        self.beginRemoveRows(QModelIndex(), row, row)
        del self.lines[row]
        self.endRemoveRows()

    def replace_lines(self, lines: tuple[AvoidLine, ...]) -> None:
        self.beginResetModel()
        self.lines = list(lines)
        self.endResetModel()


class AvoidTable(QTableView):
    """Edit ordered AvoidLine windows; emit lines_changed on accepted changes.

    The model and transient cell editors belong to this view. The host calls
    dispose before destroying the table.
    """

    lines_changed = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("fast_drag.avoid")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._scope = LifetimeScope(self)
        self._lines = _AvoidLineModel(self)
        self.setModel(self._lines)
        self.setItemDelegate(_NumericDelegate(self))
        self.setEditTriggers(
            QAbstractItemView.EditTrigger.DoubleClicked
            | QAbstractItemView.EditTrigger.EditKeyPressed
            | QAbstractItemView.EditTrigger.AnyKeyPressed
        )
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        horizontal = self.horizontalHeader()
        vertical = self.verticalHeader()
        assert horizontal is not None and vertical is not None
        horizontal.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        vertical.hide()
        vertical.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        self._scope.connect(self._lines.dataChanged, self._notify_edit)
        self._fit_height()

    def _notify_edit(self) -> None:
        self.lines_changed.emit()

    def _fit_height(self) -> None:
        horizontal = self.horizontalHeader()
        vertical = self.verticalHeader()
        assert horizontal is not None and vertical is not None
        header_height = horizontal.sizeHint().height()
        rows_height = (
            min(len(self._lines.lines), _VISIBLE_ROWS) * vertical.defaultSectionSize()
        )
        self.setFixedHeight(header_height + rows_height + 2 * self.frameWidth())

    def lines(self) -> tuple[AvoidLine, ...]:
        """Return a detached, ordered snapshot of the committed windows."""
        return tuple(self._lines.lines)

    def append(self, carrier_mhz: float) -> None:
        """Append the default window for this carrier and publish the new table."""
        self._lines.append_line(AvoidLine(carrier_mhz, 3.0, 1.0, 1))
        self._fit_height()
        self.lines_changed.emit()

    def remove_selected(self) -> None:
        """Delete every selected row and publish once; no selection is a no-op."""
        selection = self.selectionModel()
        assert selection is not None
        rows = sorted((index.row() for index in selection.selectedRows()), reverse=True)
        if rows:
            for row in rows:
                self._lines.remove_line(row)
            self._fit_height()
            self.lines_changed.emit()

    def restore_lines(self, lines: tuple[AvoidLine, ...]) -> None:
        """Replace the table silently for the host's bulk restoration."""
        self._lines.replace_lines(lines)
        self._fit_height()

    def dispose(self) -> None:
        """Disconnect the model's edit notifications before terminal teardown."""
        self._scope.close()
