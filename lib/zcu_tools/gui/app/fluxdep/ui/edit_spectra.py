"""Window-modal editor for a Fluxdep work's ordered spectrum collection."""

from __future__ import annotations

from html import escape

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt6.QtCore import pyqtSignal
from qtpy.QtCore import QModelIndex, QSignalBlocker, Qt
from qtpy.QtGui import QFocusEvent, QWheelEvent
from qtpy.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from zcu_tools.gui.app.analysis_project import spectrum_display_name
from zcu_tools.gui.app.fluxdep.controller import Controller
from zcu_tools.gui.app.fluxdep.event_bus import (
    FluxJumpChangedPayload,
    SessionOpenedPayload,
    SpectrumAddedPayload,
    SpectrumChangedPayload,
    SpectrumDeviceChangedPayload,
    SpectrumOrderChangedPayload,
    SpectrumRemovedPayload,
)
from zcu_tools.gui.app.fluxdep.state import SpectrumEntry, SpecType
from zcu_tools.gui.event_bus import EventSubscriptions
from zcu_tools.gui.lifetime import LifetimeScope
from zcu_tools.gui.widgets.dialog_presenter import (
    DestructiveConfirmation,
    DialogPresenter,
)

FLUX_JUMP_SEPARATOR = "─────  flux jump  ─────"
_SPEC_TYPES: tuple[SpecType, ...] = ("OneTone", "TwoTone")
_REMOVE_STYLE = """
QPushButton { color: #c62828; border: 1px solid #c62828; border-radius: 4px;
              padding: 4px 12px; }
QPushButton:hover { background: palette(midlight); }
QPushButton:disabled { color: palette(mid); border-color: palette(mid); }
"""


class _FocusedCombo(QComboBox):
    """Scroll past an unfocused field without changing its value."""

    left_field = pyqtSignal()

    def focusOutEvent(self, e: QFocusEvent | None) -> None:
        super().focusOutEvent(e)
        # An editable combo can own focus itself after a popup selection.
        if e is not None and e.reason() != Qt.FocusReason.PopupFocusReason:
            self.left_field.emit()

    def wheelEvent(self, e: QWheelEvent | None) -> None:
        if e is not None and not self.hasFocus():
            e.ignore()
        else:
            super().wheelEvent(e)


class EditSpectraDialog(QDialog):
    """Edit the Controller's live collection without changing its active spectrum on selection."""

    def __init__(
        self, parent: QWidget, ctrl: Controller, dialogs: DialogPresenter
    ) -> None:
        """Use parent as the modal host, ctrl for immediate edits and dialogs for confirmations.

        Open with QDialog.open(). No edits are staged or rolled back on close.
        The dialog may be opened with an empty collection; edit controls stay disabled.
        """
        super().__init__(parent)
        self._ctrl = ctrl
        self._dialogs = dialogs
        self._scope = LifetimeScope(self)
        self.setWindowTitle("Edit spectra")
        self.resize(860, 520)

        self._list = QListWidget()
        self._list.setObjectName("fluxdep.edit.list")
        self._list.setMinimumWidth(290)
        self._list.setTextElideMode(Qt.TextElideMode.ElideNone)
        self._list.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self._up = QPushButton("↑")
        self._up.setAccessibleName("Move spectrum up")
        self._down = QPushButton("↓")
        self._down.setAccessibleName("Move spectrum down")
        self._remove = QPushButton("Remove")
        self._remove.setStyleSheet(_REMOVE_STYLE)
        self._close = QPushButton("Close")
        for button in (self._up, self._down, self._remove, self._close):
            button.setAutoDefault(False)
        self._up.setFixedWidth(44)
        self._down.setFixedWidth(44)
        self._figure = Figure(figsize=(4.4, 2.6), layout="constrained")
        self._canvas = FigureCanvasQTAgg(self._figure)
        self._title = QLabel()
        self._title.setWordWrap(True)
        self._type = _FocusedCombo()
        self._type.setObjectName("fluxdep.edit.type")
        self._type.addItems(_SPEC_TYPES)
        self._device = _FocusedCombo()
        self._device.setObjectName("fluxdep.edit.device")
        self._device.setEditable(True)
        self._device.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self._device_text = QLineEdit()
        self._device_text.setObjectName("fluxdep.edit.device_text")
        self._device.setLineEdit(self._device_text)
        for combo in (self._type, self._device):
            combo.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._jump = QCheckBox("Flux jump before this spectrum")

        self._build_layout()
        self._refresh(ctrl.state.active_spectrum)
        self._connect_inputs()
        self._subscribe()

    def _build_layout(self) -> None:
        root = QVBoxLayout(self)
        body = QHBoxLayout()
        left = QVBoxLayout()
        left.addWidget(QLabel("Drag to reorder"))
        left.addWidget(self._list, stretch=1)
        buttons = QHBoxLayout()
        buttons.addWidget(self._up)
        buttons.addWidget(self._down)
        buttons.addStretch()
        buttons.addWidget(self._remove)
        left.addLayout(buttons)
        body.addLayout(left)
        divider = QFrame()
        divider.setFrameShape(QFrame.Shape.VLine)
        body.addWidget(divider)
        right = QVBoxLayout()
        right.addWidget(self._title)
        right.addWidget(self._canvas, stretch=1)
        form = QFormLayout()
        form.setContentsMargins(9, 6, 9, 6)
        form.addRow("Type:", self._type)
        form.addRow("Device:", self._device)
        form.addRow("", self._jump)
        right.addLayout(form)
        body.addLayout(right, stretch=1)
        root.addLayout(body, stretch=1)
        root.addWidget(self._close, alignment=Qt.AlignmentFlag.AlignRight)

    def _connect_inputs(self) -> None:
        scope = self._scope
        scope.connect(self._list.currentItemChanged, self._show_details)
        model = self._list.model()
        if model is None:
            raise RuntimeError("spectrum list has no item model")
        scope.connect(model.rowsMoved, self._on_rows_moved)
        scope.connect(self._up.clicked, lambda: self._step(-1))
        scope.connect(self._down.clicked, lambda: self._step(1))
        scope.connect(self._remove.clicked, self._confirm_remove)
        scope.connect(self._close.clicked, lambda: self.accept())
        scope.connect(self._type.activated, self._change_type)
        scope.connect(self._device.activated, self._commit_device)
        scope.connect(self._device.left_field, self._commit_device)
        scope.connect(self._device_text.editingFinished, self._commit_device)
        scope.connect(
            self._jump.toggled, lambda checked: self._set_jump(checked=checked)
        )

    def _subscribe(self) -> None:
        subs = EventSubscriptions()
        self._scope.add_cleanup(subs.unsubscribe_all)
        refresh = self._scope.callback(lambda _fact: self._refresh())
        for fact in (
            SessionOpenedPayload,
            SpectrumAddedPayload,
            SpectrumChangedPayload,
            SpectrumDeviceChangedPayload,
            SpectrumOrderChangedPayload,
            FluxJumpChangedPayload,
            SpectrumRemovedPayload,
        ):
            subs.subscribe(self._ctrl.bus, fact, refresh)

    def done(self, a0: int) -> None:
        """Stop listening before Qt closes the dialog and its child prompts."""
        self._scope.close()
        super().done(a0)

    @staticmethod
    def _name(item: QListWidgetItem) -> str:
        name = item.data(Qt.ItemDataRole.UserRole)
        if not isinstance(name, str):
            raise TypeError("spectrum rows require a string identity")
        return name

    def _selected_name(self) -> str | None:
        item = self._list.currentItem()
        return self._name(item) if item is not None else None

    def _refresh(self, preferred: str | None = None) -> None:
        names = self._ctrl.list_spectrums()
        previous = self._selected_name() if preferred is None else preferred
        index = max(0, min(self._list.currentRow(), len(names) - 1))
        if previous in names:
            index = names.index(previous)
        listing = self._list
        # Qt has already moved the row for a drop. Do not reset its model during rowsMoved.
        with QSignalBlocker(listing):
            items = [listing.item(row) for row in range(listing.count())]
            if [self._name(item) for item in items if item is not None] != names:
                listing.clear()
                for name in names:
                    listing.addItem(self._make_item(name))
            for row, name in enumerate(names):
                entry = self._ctrl.state.get_spectrum(name)
                jump = f"{FLUX_JUMP_SEPARATOR}\n" if row and entry.flux_jump else ""
                item = listing.item(row)
                if item is not None:
                    item.setText(
                        f"{jump}{row + 1}   {spectrum_display_name(name)}\n"
                        f"      {entry.spec_type} · {entry.device}"
                    )
            listing.setCurrentRow(index if names else -1)
        self._show_details()

    @staticmethod
    def _make_item(name: str) -> QListWidgetItem:
        item = QListWidgetItem()
        item.setData(Qt.ItemDataRole.UserRole, name)
        item.setToolTip(name)
        return item

    def _show_details(self) -> None:
        name = self._selected_name()
        row = self._list.currentRow()
        self._up.setEnabled(row > 0)
        self._down.setEnabled(0 <= row < self._list.count() - 1)
        for control in (self._remove, self._type, self._device):
            control.setEnabled(name is not None)
        with (
            QSignalBlocker(self._type),
            QSignalBlocker(self._device),
            QSignalBlocker(self._jump),
        ):
            self._device.clear()
            self._jump.setEnabled(row > 0)
            if name is None:
                self._type.setCurrentIndex(-1)
                self._jump.setChecked(False)
                self._title.setText("No spectra")
                self._figure.clear()
                self._canvas.draw_idle()
                return
            entry = self._ctrl.state.get_spectrum(name)
            devices = [s.device for s in self._ctrl.state.spectrums.values()]
            devices.extend(entry.device_snapshot or {})
            self._device.addItems(list(dict.fromkeys(devices)))
            self._device.setCurrentText(entry.device)
            self._type.setCurrentText(entry.spec_type)
            self._jump.setChecked(entry.flux_jump)
        self._draw_preview(entry)

    def _draw_preview(self, entry: SpectrumEntry) -> None:
        label = escape(spectrum_display_name(entry.name))
        self._title.setText(f"<b>{label}</b> · {entry.point_count} points")
        self._figure.clear()
        ax = self._figure.add_subplot()
        if entry.native_grid_issue is None:
            dev, ghz = entry.raw["dev_values"], entry.raw["freqs"]
            ax.imshow(
                np.abs(entry.raw["signals"]).T,
                origin="lower",
                aspect="auto",
                interpolation="none",
                cmap="Greys",
                extent=(dev[0], dev[-1], ghz[0], ghz[-1]),
            )
        ax.set_xlabel(f"{entry.device} ({entry.unit})")
        ax.set_ylabel("GHz")
        self._canvas.draw_idle()

    def _step(self, delta: int) -> None:
        name = self._selected_name()
        if name is not None:
            self._ctrl.move_spectrum(name, self._list.currentRow() + delta)

    def _on_rows_moved(
        self,
        _source: QModelIndex,
        source: int,
        _last: int,
        _destination: QModelIndex,
        destination: int,
    ) -> None:
        # Qt reports a pre-move insertion slot, but the Controller takes a final index.
        index = destination - 1 if destination > source else destination
        item = self._list.item(index)
        if item is not None:
            self._ctrl.move_spectrum(self._name(item), index)

    def _commit_device(self) -> None:
        if (name := self._selected_name()) is None:
            return
        previous = self._ctrl.state.get_spectrum(name).device
        device = self._device.currentText().strip()
        if not device or device == previous:
            self._device.setCurrentText(previous)
        else:
            self._ctrl.set_device(name, device)

    def _set_jump(self, *, checked: bool) -> None:
        name = self._selected_name()
        if name is not None:
            self._ctrl.set_flux_jump(name, flux_jump=checked)

    def _change_type(self, index: int) -> None:
        name = self._selected_name()
        if name is None:
            return
        spec_type = _SPEC_TYPES[index]
        entry = self._ctrl.state.get_spectrum(name)
        if spec_type == entry.spec_type:
            return
        if not entry.point_count:
            self._ctrl.set_spec_type(name, spec_type)
            return
        self._type.setCurrentText(entry.spec_type)
        label = spectrum_display_name(name)
        self._dialogs.destructive_confirm(
            self,
            DestructiveConfirmation(
                title="Change type",
                message=f"{label}: {entry.point_count} points will be lost. Alignment is kept.",
                action_text="Change",
            ),
            on_decision=self._scope.callback(
                lambda accepted: (
                    self._ctrl.set_spec_type(name, spec_type) if accepted else None
                )
            ),
        )

    def _confirm_remove(self) -> None:
        name = self._selected_name()
        if name is None:
            return
        entry = self._ctrl.state.get_spectrum(name)
        losses = ["its alignment"] if entry.aligned else []
        if entry.point_count:
            losses.append(f"{entry.point_count} points")
        lost = " and ".join(losses) or "nothing"
        label = spectrum_display_name(name)
        self._dialogs.destructive_confirm(
            self,
            DestructiveConfirmation(
                title="Remove spectrum",
                message=f"Remove {label}?\n{lost.capitalize()} will be lost. The file on disk stays.",
                action_text="Remove",
            ),
            on_decision=self._scope.callback(
                lambda accepted: self._remove_spectrum(name) if accepted else None
            ),
        )

    def _remove_spectrum(self, name: str) -> None:
        successor = None
        if name == self._ctrl.state.active_spectrum:
            names = self._ctrl.list_spectrums()
            index = names.index(name)
            names.pop(index)
            if names:
                successor = names[min(index, len(names) - 1)]
        self._ctrl.remove_spectrum(name)
        if successor is not None:
            self._ctrl.set_active_spectrum(successor)
