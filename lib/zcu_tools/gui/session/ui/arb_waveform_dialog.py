from __future__ import annotations

import re
from datetime import datetime
from typing import TYPE_CHECKING

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from numpy.typing import NDArray
from PyQt6.QtCore import pyqtSignal
from qtpy import QtCore
from qtpy.QtCore import Qt, QTimer
from qtpy.QtGui import QPaintEvent, QShowEvent
from qtpy.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from zcu_tools.gui.lifetime import LifetimeScope
from zcu_tools.gui.widgets import (
    DialogPresenter,
    QtDialogPresenter,
    error_colour,
    secondary_colour,
    set_foreground,
    warning_colour,
)
from zcu_tools.gui.widgets.selectable_text import make_label_selectable
from zcu_tools.resources.waveform_assets import (
    ARB_WAVEFORM_RENDER_SAMPLES_PER_US,
    ArbWaveformData,
    ArbWaveformError,
    FormulaRecipe,
    prepare_preview_series,
    render_formula_recipe,
)

if TYPE_CHECKING:
    from zcu_tools.gui.session.arb_waveform import ArbWaveformPort


_DATA_KEY_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
# Evaluated once at import; from_raw is cheap (structure validation only, no render).
_DEFAULT_RECIPE: FormulaRecipe = FormulaRecipe.from_raw(
    {
        "segments": [
            {"duration": 0.2, "formula": "exp(-0.5*((t-0.2)/0.05)**2)"},
            {"duration": 0.6, "formula": "1"},
            {"duration": 0.2, "formula": "exp(-0.5*(t/0.05)**2)"},
        ],
        "normalize": "peak",
    }
)
_PREVIEW_DEBOUNCE_MS = 250


def _qt_owners(widget: QWidget) -> list[QWidget]:
    owners = [widget]
    while (parent := owners[-1].parentWidget()) is not None:
        owners.append(parent)
    return owners


class _OwnedQtAggCanvas(FigureCanvasQTAgg):
    redraw_requested = pyqtSignal()
    preview_changed = pyqtSignal()
    paint_requested = pyqtSignal()
    paint_returned = pyqtSignal()
    painting = False

    def draw_idle(self) -> None:
        # Backend resize and DPR changes use this same public entry point.
        self.redraw_requested.emit()

    def paintEvent(self, event: QPaintEvent | None) -> None:
        if self.painting:
            super().paintEvent(event)
            return
        # Qt grabs paint synchronously. Flush the owner's pending frame before
        # native QtAgg copies pixels, and pin Qt owners through the whole paint.
        _owners = _qt_owners(self)
        self.painting = True
        try:
            self.paint_requested.emit()
            super().paintEvent(event)
        finally:
            self.painting = False
            self.paint_returned.emit()


class _PreviewCanvas(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.figure = Figure(figsize=(7.0, 3.0), dpi=100, layout="constrained")
        self.canvas = _OwnedQtAggCanvas(self.figure)
        self._ax = self.figure.subplots()
        self._time: NDArray[np.float64] | None = None
        self._idata: NDArray[np.float64] | None = None
        self._qdata: NDArray[np.float64] | None = None
        self._abs_data: NDArray[np.float64] | None = None
        self._marker: Line2D | None = None
        self._i_line: Line2D | None = None
        self._q_line: Line2D | None = None
        self._abs_line: Line2D | None = None
        self._dragging = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.canvas)

        self.clear("No waveform selected")

    def connect_cursor(self, scope: LifetimeScope) -> None:
        self._dragging = False
        canvas = self.canvas
        press = canvas.mpl_connect("button_press_event", scope.callback(self._on_press))
        scope.add_cleanup(lambda: canvas.mpl_disconnect(press))
        move = canvas.mpl_connect("motion_notify_event", scope.callback(self._on_move))
        scope.add_cleanup(lambda: canvas.mpl_disconnect(move))
        release = canvas.mpl_connect(
            "button_release_event", scope.callback(self._on_release)
        )
        scope.add_cleanup(lambda: canvas.mpl_disconnect(release))

    def clear(self, message: str = "") -> None:
        self._time = None
        self._idata = None
        self._qdata = None
        self._abs_data = None
        self._marker = None
        self._i_line = None
        self._q_line = None
        self._abs_line = None
        self._ax.clear()
        self._ax.set_xlabel("Time (µs)")
        self._ax.set_ylabel("Normalized amplitude")
        self._ax.set_ylim(-1.05, 1.05)
        self._ax.grid(True, alpha=0.3)
        if message:
            self._ax.text(0.5, 0.5, message, transform=self._ax.transAxes, ha="center")
        self.canvas.preview_changed.emit()

    def plot(self, data_key: str, data: ArbWaveformData, *, normalize: bool) -> None:
        # Delegate normalize + I/Q/Abs computation to resources.waveform_assets.
        series = prepare_preview_series(data, normalize=normalize)

        self._time = series.time
        self._idata = series.idata
        self._qdata = series.qdata
        self._abs_data = series.abs_data

        self._ax.clear()
        (self._i_line,) = self._ax.plot(series.time, series.idata, label="I:0.00")
        (self._q_line,) = self._ax.plot(series.time, series.qdata, label="Q:0.00")
        (self._abs_line,) = self._ax.plot(
            series.time, series.abs_data, label="Abs:0.00"
        )
        self._marker = self._ax.axvline(
            float(series.time[0]), color="black", linewidth=1.0
        )
        self._ax.set_title(data_key)
        self._ax.set_xlabel("Time (µs)")
        self._ax.set_ylabel("Normalized amplitude" if normalize else "Amplitude")
        self._ax.set_xlim(float(series.time[0]), float(series.time[-1]))
        self._ax.set_ylim(self._data_ylim(series.idata, series.qdata, series.abs_data))
        self._ax.grid(True, alpha=0.3)
        self._move_marker(float(series.time[0]), draw=False)
        self.canvas.preview_changed.emit()

    @staticmethod
    def _data_ylim(
        idata: NDArray[np.float64],
        qdata: NDArray[np.float64],
        abs_data: NDArray[np.float64],
    ) -> tuple[float, float]:
        low = min(
            float(np.min(idata)), float(np.min(qdata)), float(np.min(abs_data)), 0.0
        )
        high = max(
            float(np.max(idata)), float(np.max(qdata)), float(np.max(abs_data)), 0.0
        )
        if low == high:
            pad = max(abs(low) * 0.05, 0.05)
        else:
            pad = max((high - low) * 0.05, 0.05)
        return low - pad, high + pad

    def _on_press(self, event: object) -> None:
        if getattr(event, "inaxes", None) is not self._ax:
            return
        xdata = getattr(event, "xdata", None)
        if xdata is None:
            return
        self._dragging = True
        self._move_marker(float(xdata), draw=True)

    def _on_move(self, event: object) -> None:
        if not self._dragging or getattr(event, "inaxes", None) is not self._ax:
            return
        xdata = getattr(event, "xdata", None)
        if xdata is not None:
            self._move_marker(float(xdata), draw=True)

    def _on_release(self, event: object) -> None:
        if self._dragging:
            xdata = getattr(event, "xdata", None)
            if xdata is not None:
                self._move_marker(float(xdata), draw=True)
        self._dragging = False

    def _move_marker(self, x: float, *, draw: bool) -> None:
        if (
            self._time is None
            or self._idata is None
            or self._qdata is None
            or self._abs_data is None
            or self._marker is None
            or self._i_line is None
            or self._q_line is None
            or self._abs_line is None
        ):
            return
        left = float(self._time[0])
        right = float(self._time[-1])
        x = min(max(x, left), right)
        self._marker.set_xdata([x, x])
        i_val = float(np.interp(x, self._time, self._idata))
        q_val = float(np.interp(x, self._time, self._qdata))
        abs_val = float(np.interp(x, self._time, self._abs_data))
        self._i_line.set_label(f"I:{i_val:.2f}")
        self._q_line.set_label(f"Q:{q_val:.2f}")
        self._abs_line.set_label(f"Abs:{abs_val:.2f}")
        self._ax.legend(loc="upper right")
        if draw:
            self.canvas.preview_changed.emit()


class ArbWaveformDialog(QDialog):
    """Qubit-scoped arbitrary waveform asset manager.

    Rename, overwrite and deletion require explicit modal confirmation.
    """

    def __init__(
        self,
        assets: ArbWaveformPort,
        parent: QWidget | None = None,
        *,
        dialog_presenter: DialogPresenter | None = None,
    ) -> None:
        """Manage assets with host-selected notification presentation.

        None uses Qt's modal notification default. Rename input and destructive
        confirmations remain modal regardless of the notification presenter.
        """
        super().__init__(parent)
        self._assets = assets
        self._dialog_presenter = dialog_presenter or QtDialogPresenter()
        self._read_only = False
        self._current_data_key: str | None = None
        self._suppress_segment_change = False
        # Cheap path state: updated synchronously on every structure/data_key change.
        # _valid_recipe is set by _validate_structure (cheap, no render).
        self._valid_recipe: FormulaRecipe | None = None
        self._data_key_error: str | None = None
        self._structure_error: str | None = None
        # Deep path state: updated only by the debounce timer callback.
        self._valid_data: ArbWaveformData | None = None
        self._render_error: str | None = None
        # Formula debounce and Agg redraw have separate deadlines, one owner.
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._redraw_timer = QtCore.QTimer(self)
        self._redraw_timer.setSingleShot(True)
        self._finish_timer = QtCore.QTimer(self)
        self._finish_timer.setSingleShot(True)
        self._drawing_geometry: tuple[float, float, float] | None = None
        self._redraw_pending = False
        self._finish_result: int | None = None
        self._resume_preview = False

        self.setWindowTitle("Arbitrary Waveforms")
        self.setMinimumSize(980, 560)

        root = QVBoxLayout(self)
        splitter = QSplitter(Qt.Orientation.Vertical)
        root.addWidget(splitter, stretch=1)

        top = QWidget()
        top_layout = QHBoxLayout(top)
        top_layout.setContentsMargins(0, 0, 0, 0)
        top_layout.addWidget(self._build_asset_group(), stretch=2)
        top_layout.addWidget(self._build_recipe_group(), stretch=3)
        splitter.addWidget(top)

        preview_group = QGroupBox("Preview")
        preview_layout = QVBoxLayout(preview_group)
        self._preview = _PreviewCanvas()
        preview_layout.addWidget(self._preview)
        splitter.addWidget(preview_group)
        splitter.setSizes([360, 360])

        footer = QHBoxLayout()
        footer.addStretch()
        self._close_btn = QPushButton("Close")
        footer.addWidget(self._close_btn)
        root.addLayout(footer)
        self._close_btn.clicked.connect(self.reject)
        self._connect_finish()
        self._connect_preview()
        self.refresh()
        self._reset_draft()

    def _connect_finish(self) -> None:
        # Finish delivery outlives preview retirement, not the dialog close.
        scope = self._finish_scope = LifetimeScope(self)
        scope.connect(
            self._preview.canvas.paint_returned, self._schedule_finish_after_paint
        )
        scope.connect(self._finish_timer.timeout, self._try_finish_close)
        scope.add_cleanup(self._finish_timer.stop)

    def _connect_preview(self) -> None:
        # ADR-0067: retire Qt and Matplotlib callbacks before finishing the dialog.
        scope = self._preview_scope = LifetimeScope(self)
        scope.connect(
            self._asset_table.itemSelectionChanged, self._on_asset_selection_changed
        )
        scope.connect(self._refresh_btn.clicked, self.refresh)
        scope.connect(self._rename_btn.clicked, self._rename_selected)
        scope.connect(self._delete_btn.clicked, self._delete_selected)
        scope.connect(self._data_key_edit.textChanged, self._on_data_key_changed)
        scope.connect(
            self._insert_before_btn.clicked, lambda: self._insert_segment(before=True)
        )
        scope.connect(
            self._insert_after_btn.clicked, lambda: self._insert_segment(before=False)
        )
        scope.connect(self._delete_segment_btn.clicked, self._delete_segment)
        scope.connect(self._save_btn.clicked, self._save_recipe)
        scope.connect(self._density_edit.textChanged, self._on_structure_changed)
        scope.connect(self._segment_table.cellChanged, self._on_structure_changed)
        scope.connect(self._normalize_check.toggled, self._on_structure_changed)
        self._preview.connect_cursor(scope)
        scope.connect(self._preview.canvas.redraw_requested, self._schedule_redraw)
        scope.connect(
            self._preview.canvas.preview_changed,
            lambda: self._schedule_redraw(preview_changed=True),
        )
        scope.connect(self._preview.canvas.paint_requested, self._draw_preview)
        scope.connect(self._preview_timer.timeout, self._render_preview)
        scope.connect(self._redraw_timer.timeout, self._draw_preview)
        scope.add_cleanup(self._preview_timer.stop)
        scope.add_cleanup(self._redraw_timer.stop)

    def _figure_geometry(self) -> tuple[float, float, float]:
        figure = self._preview.figure
        return figure.bbox.width, figure.bbox.height, figure.dpi

    def _schedule_redraw(self, *, preview_changed: bool = False) -> None:
        if self._drawing_geometry is not None:
            # A draw_event listener can ask for draw_idle on every frame. Only
            # changed preview content or native geometry needs a follow-up.
            if preview_changed or self._figure_geometry() != self._drawing_geometry:
                self._redraw_pending = True
            return
        self._redraw_pending = True
        self._redraw_timer.start(0)

    def _draw_preview(self) -> None:
        if not self._redraw_pending or self._drawing_geometry is not None:
            return
        self._redraw_pending = False
        self._redraw_timer.stop()
        canvas = self._preview.canvas
        if canvas.width() <= 0 or canvas.height() <= 0:
            return
        # Retain the dialog and its Qt parent chain for this draw, not while queued.
        _owners = _qt_owners(self)
        self._drawing_geometry = self._figure_geometry()
        try:
            canvas.draw()
        finally:
            self._drawing_geometry = None
            if self._redraw_pending:
                self._redraw_timer.start(0)
            self._try_finish_close()

    def _schedule_finish_after_paint(self) -> None:
        if self._finish_result is not None and self._drawing_geometry is None:
            # The native QWidget paint/grab still has our virtual on its stack.
            self._finish_timer.start(0)

    def _try_finish_close(self) -> None:
        if self._drawing_geometry is not None or self._preview.canvas.painting:
            return
        if (result := self._finish_result) is not None:
            self._finish_scope.close()
            self._finish_result = None
            super().done(result)

    def done(self, a0: int) -> None:
        """Retire queued preview work; finish after native draw and paint return."""
        if not self._preview_scope.closed:
            self._resume_preview = self._preview_timer.isActive()
        self._redraw_pending = False
        self._preview_scope.close()
        if self._finish_result is not None:
            return
        self._finish_result = a0
        self._try_finish_close()

    def showEvent(self, a0: QShowEvent | None) -> None:
        """Start fresh callback lifetimes when reusing a finished dialog."""
        if self._preview_scope.closed and self._finish_result is None:
            self._connect_finish()
            self._connect_preview()
            if self._resume_preview:
                self._resume_preview = False
                self._preview_timer.start(_PREVIEW_DEBOUNCE_MS)
            self._preview.canvas.draw_idle()
        super().showEvent(a0)

    def set_read_only(self, *, read_only: bool) -> None:
        """Lock or unlock editing and Save without replacing the current draft.

        Asset selection, Refresh, preview and Close remain available. Repeated
        calls are safe; unlocking restores Save only if validation allows it.
        """
        self._read_only = read_only
        self._data_key_edit.setReadOnly(read_only)
        self._density_edit.setReadOnly(read_only)
        self._segment_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
            if read_only
            else self._segment_edit_triggers
        )
        # NoEditTriggers prevents new editors; an already open string editor
        # must also stop accepting input without losing its uncommitted text.
        for editor in self._segment_table.findChildren(QLineEdit):
            editor.setReadOnly(read_only)
        for control in (
            self._rename_btn,
            self._delete_btn,
            self._insert_before_btn,
            self._insert_after_btn,
            self._delete_segment_btn,
            self._normalize_check,
        ):
            control.setEnabled(not read_only)
        self._apply_feedback()

    def refresh(self) -> None:
        scope = self._preview_scope
        if scope.closed:
            return
        selected = self._current_data_key
        infos = self._assets.list_infos()
        if scope.closed:
            return
        self._asset_table.setRowCount(0)
        self._empty_assets_hint.setVisible(not infos)
        for row, info in enumerate(infos):
            self._asset_table.insertRow(row)
            values = (
                info.data_key,
                f"{info.duration:.2f}",
                datetime.fromtimestamp(info.mtime).strftime("%Y-%m-%d %H:%M:%S"),
            )
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self._asset_table.setItem(row, col, item)
        if selected:
            self._select_data_key(selected)
        self._revalidate_cheap()

    def _build_asset_group(self) -> QGroupBox:
        group = QGroupBox("Assets")
        layout = QVBoxLayout(group)

        self._asset_table = QTableWidget(0, 3)
        self._asset_table.setObjectName("waveform_assets")
        self._asset_table.setHorizontalHeaderLabels(["data_key", "duration", "mtime"])
        self._asset_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self._asset_table.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )
        self._asset_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._asset_table.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        header = self._asset_table.horizontalHeader()
        assert header is not None
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self._asset_table)
        self._empty_assets_hint = QLabel("No waveforms saved yet")
        set_foreground(self._empty_assets_hint, secondary_colour(self))
        layout.addWidget(self._empty_assets_hint)

        btns = QHBoxLayout()
        self._refresh_btn = QPushButton("Refresh")
        self._rename_btn = QPushButton("Rename")
        self._delete_btn = QPushButton("Delete")
        btns.addWidget(self._refresh_btn)
        btns.addWidget(self._rename_btn)
        btns.addWidget(self._delete_btn)
        layout.addLayout(btns)

        return group

    def _build_recipe_controls(self) -> QHBoxLayout:
        key_row = QHBoxLayout()
        key_row.addWidget(QLabel("f(t) data_key:"))
        self._data_key_edit = QLineEdit()
        key_row.addWidget(self._data_key_edit, stretch=1)
        self._normalize_check = QCheckBox("Normalize")
        self._normalize_check.setChecked(True)
        key_row.addWidget(self._normalize_check)
        density_label = QLabel("Samples/µs")
        self._density_edit = QLineEdit()
        self._density_edit.setObjectName("render_samples_per_us")
        density_label.setBuddy(self._density_edit)
        key_row.addWidget(density_label)
        key_row.addWidget(self._density_edit)
        return key_row

    def _build_recipe_group(self) -> QGroupBox:
        group = QGroupBox("Formula Recipe")
        layout = QVBoxLayout(group)
        layout.addLayout(self._build_recipe_controls())

        self._segment_table = QTableWidget(0, 2)
        self._segment_table.setObjectName("formula_segments")
        self._segment_edit_triggers = self._segment_table.editTriggers()
        self._segment_table.setHorizontalHeaderLabels(["duration (us)", "formula"])
        segment_header = self._segment_table.horizontalHeader()
        assert segment_header is not None
        segment_header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        segment_header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self._segment_table)

        segment_btns = QHBoxLayout()
        self._insert_before_btn = QPushButton("Insert Before")
        self._insert_after_btn = QPushButton("Insert After")
        self._delete_segment_btn = QPushButton("Delete Segment")
        self._save_btn = QPushButton("Save")
        segment_btns.addWidget(self._insert_before_btn)
        segment_btns.addWidget(self._insert_after_btn)
        segment_btns.addWidget(self._delete_segment_btn)
        segment_btns.addStretch()
        segment_btns.addWidget(self._save_btn)
        layout.addLayout(segment_btns)

        symbols = QLabel(
            "Supported: <b>t</b>=segment time (us), <b>T</b>=total time (us), "
            "<b>pi</b>, <b>e</b>, <b>I</b>=imaginary unit; functions: "
            "<b>sin</b>, <b>cos</b>, <b>tan</b>, <b>exp</b>, <b>sqrt</b>, "
            "<b>Abs</b>/<b>abs</b>, <b>erf</b>."
        )
        symbols.setTextFormat(Qt.TextFormat.RichText)
        symbols.setWordWrap(True)
        layout.addWidget(symbols)

        self._warning = QLabel()
        make_label_selectable(self._warning)
        self._warning.setWordWrap(True)
        self._warning.setVisible(False)
        layout.addWidget(self._warning)

        return group

    def _validate_data_key(self) -> bool:
        data_key = self._data_key_edit.text().strip()
        if not _DATA_KEY_RE.fullmatch(data_key):
            self._data_key_error = "data_key must match ^[A-Za-z][A-Za-z0-9_]*$"
            return False
        self._data_key_error = None
        return True

    def _validate_structure(self) -> FormulaRecipe | None:
        """Construct FormulaRecipe from UI state (cheap: no render_formula_recipe).

        Sets _valid_recipe as a side effect so the cheap path always holds a
        fresh recipe object for save to use without triggering another render.
        """
        try:
            recipe = self._recipe_from_ui()
        except ValueError as exc:
            if (
                isinstance(exc, ArbWaveformError)
                and exc.reason == "invalid_recipe"
                and exc.data.get("path") == "render_samples_per_us"
            ):
                limit = exc.data.get("max_sample_count")
                if isinstance(limit, int):
                    self._structure_error = (
                        f"formula render exceeds {limit:,} samples; "
                        "reduce Samples/µs or the total duration"
                    )
                else:
                    self._structure_error = (
                        "Samples/µs must be a finite positive number"
                    )
            else:
                self._structure_error = str(exc)
            self._valid_recipe = None
            return None
        self._structure_error = None
        self._valid_recipe = recipe
        return recipe

    def _apply_feedback(self) -> None:
        """Push consolidated error/warning to the UI; gate the Save button.

        Priority: data_key > structure > render (single warning label).
        Save is enabled only when writable and all three error slots are None.
        """
        message = (
            self._data_key_error or self._structure_error or self._render_error or ""
        )
        self._set_warning(message)
        self._save_btn.setEnabled(
            not self._read_only
            and self._data_key_error is None
            and self._structure_error is None
            and self._render_error is None
        )

    def _revalidate_cheap(self) -> None:
        """Re-run cheap validation only; does not touch the timer or render."""
        self._validate_data_key()
        self._validate_structure()
        self._apply_feedback()

    def _on_structure_changed(self, *_: object) -> None:
        """Slot for edits to formula segments, normalization or density.

        Runs cheap validation immediately; clears old render verdict (pending);
        restarts debounce timer for the expensive render path if structure is valid.
        """
        if self._suppress_segment_change or self._preview_scope.closed:
            return
        recipe = self._validate_structure()
        # Structure changed → old render result is stale; mark pending.
        self._render_error = None
        self._apply_feedback()
        if recipe is None:
            # Broken structure: stop timer and clear deep-path cache.
            self._preview_timer.stop()
            self._valid_data = None
            return
        self._preview_timer.start(_PREVIEW_DEBOUNCE_MS)

    def _on_data_key_changed(self, *_: object) -> None:
        """Slot for data_key textChanged.

        Only re-validates the key; never touches the timer or renders.  data_key
        has no effect on the waveform shape, so triggering render here would be
        wasteful and confusing (preview title is not SSOT).
        """
        self._validate_data_key()
        self._apply_feedback()

    def _render_preview(self) -> None:
        """Expensive render triggered by debounce timer.

        Re-reads UI state (avoids relying on a snapshot taken at edit time).
        On failure: clears _valid_data, sets _render_error, disables Save.
        On success: sets _valid_data, clears _render_error, enables Save, plots preview.
        A render error shows a warning; read-only mode independently gates Save.
        """
        recipe = self._validate_structure()  # re-read; also updates _valid_recipe
        if recipe is None:
            self._valid_data = None
            self._render_error = None
            self._apply_feedback()
            return
        try:
            data = render_formula_recipe(recipe)
        except (ArbWaveformError, ValueError) as exc:
            # Render failure: no half-baked state — clear _valid_data.
            self._valid_data = None
            self._render_error = str(exc)
            self._apply_feedback()
            return
        self._valid_data = data
        self._render_error = None
        self._apply_feedback()
        self._preview.plot(
            self._data_key_edit.text().strip(),
            data,
            normalize=self._normalize_check.isChecked(),
        )

    def _selected_data_key(self) -> str | None:
        row = self._asset_table.currentRow()
        if row < 0:
            return None
        item = self._asset_table.item(row, 0)
        return item.text() if item is not None else None

    def _select_data_key(self, data_key: str) -> None:
        for row in range(self._asset_table.rowCount()):
            item = self._asset_table.item(row, 0)
            if item is not None and item.text() == data_key:
                self._asset_table.selectRow(row)
                return

    def _on_asset_selection_changed(self) -> None:
        scope = self._preview_scope
        data_key = self._selected_data_key()
        if data_key is None:
            return
        # Load before mutating editor state: ArbWaveformDatabase wraps every
        # expected load failure (missing / corrupt / invalid asset) in
        # ArbWaveformError, so this narrow catch is the correct fail-fast
        # boundary — anything else is an unexpected bug and propagates to the
        # global exception hook. On failure we must not leave the editor
        # pointing at an unloadable key with the previous draft still saveable.
        try:
            data = self._assets.load_data(data_key)
        except ArbWaveformError as exc:
            if not scope.closed:
                self._preview.clear(str(exc))
                self._set_warning(str(exc))
            return
        if scope.closed:
            return
        self._current_data_key = data_key
        self._data_key_edit.setText(data_key)
        if data.recipe is None:
            # Asset has no formula recipe; seed the editor with a placeholder.
            self._set_segments(
                FormulaRecipe.from_raw(
                    {
                        "segments": [
                            {"duration": max(data.duration, 1e-6), "formula": "0"}
                        ],
                        "normalize": "peak",
                    }
                )
            )
        else:
            self._set_segments(data.recipe)
        self._revalidate_cheap()
        # Use already-loaded data directly; no debounce render needed.
        self._preview.plot(data_key, data, normalize=self._normalize_check.isChecked())
        self._valid_data = data
        self._render_error = None
        if data.recipe is None:
            # Override apply_feedback's message with the no-recipe notice
            # (informational, not an error).
            self._set_warning(
                "Selected asset has no formula recipe; saving will overwrite its data.",
                is_error=False,
            )

    def _reset_draft(self) -> None:
        self._current_data_key = None
        self._data_key_edit.setText(self._next_data_key())
        self._set_segments(_DEFAULT_RECIPE)
        self._preview.clear("Preview updates after a valid recipe")
        # _on_structure_changed clears _render_error before re-validating.
        self._on_structure_changed()

    def _set_segments(self, recipe: FormulaRecipe) -> None:
        """Populate recipe controls without starting a preview render."""
        self._suppress_segment_change = True
        try:
            self._normalize_check.setChecked(recipe.normalize == "peak")
            density = recipe.render_samples_per_us
            if density is None:
                density = ARB_WAVEFORM_RENDER_SAMPLES_PER_US
            self._density_edit.setText(str(density).removesuffix(".0"))
            self._segment_table.setRowCount(0)
            for segment in recipe.segments:
                # from_raw guarantees ≥1 segment; no empty-table fallback needed.
                self._append_segment(duration=segment.duration, formula=segment.formula)
        finally:
            self._suppress_segment_change = False

    def _append_segment(self, *, duration: float, formula: str) -> None:
        row = self._segment_table.rowCount()
        self._segment_table.insertRow(row)
        self._segment_table.setItem(row, 0, QTableWidgetItem(str(duration)))
        self._segment_table.setItem(row, 1, QTableWidgetItem(str(formula)))

    def _insert_segment(self, *, before: bool) -> None:
        row = self._segment_table.currentRow()
        if row < 0:
            row = self._segment_table.rowCount()
        elif not before:
            row += 1
        # Suppress cellChanged from setItem; fire a single _on_structure_changed after.
        self._suppress_segment_change = True
        try:
            self._segment_table.insertRow(row)
            self._segment_table.setItem(row, 0, QTableWidgetItem("1.0"))
            self._segment_table.setItem(row, 1, QTableWidgetItem("0"))
        finally:
            self._suppress_segment_change = False
        self._segment_table.selectRow(row)
        self._on_structure_changed()

    def _delete_segment(self) -> None:
        if self._segment_table.rowCount() <= 1:
            return
        row = self._segment_table.currentRow()
        if row < 0:
            row = self._segment_table.rowCount() - 1
        self._segment_table.removeRow(row)
        self._on_structure_changed()

    def _recipe_from_ui(self) -> FormulaRecipe:
        """Read the recipe controls; leave domain validation to FormulaRecipe."""
        try:
            density = float(self._density_edit.text())
        except ValueError as exc:
            raise ValueError("Samples/µs must be a number") from exc
        raw_segments: list[dict[str, object]] = []
        for row in range(self._segment_table.rowCount()):
            duration_item = self._segment_table.item(row, 0)
            formula_item = self._segment_table.item(row, 1)
            duration_text = duration_item.text().strip() if duration_item else ""
            formula = formula_item.text().strip() if formula_item else ""
            raw_segments.append({"duration": duration_text, "formula": formula})
        raw: dict[str, object] = {
            "segments": raw_segments,
            "normalize": "peak" if self._normalize_check.isChecked() else "none",
        }
        if density != ARB_WAVEFORM_RENDER_SAMPLES_PER_US:
            raw["render_samples_per_us"] = density
        return FormulaRecipe.from_raw(raw)

    def _save_recipe(self) -> None:
        scope = self._preview_scope
        data_key = self._data_key_edit.text().strip()
        recipe = self._valid_recipe  # cheap path keeps this fresh
        if recipe is None or not _DATA_KEY_RE.fullmatch(data_key):
            return  # Save gate should have blocked; defensive return.
        exists = data_key in self._known_data_keys()
        if scope.closed:
            return
        if exists and data_key != self._current_data_key:
            answer = QMessageBox.question(
                self,
                "Overwrite waveform",
                f"Overwrite existing arbitrary waveform {data_key!r}?",
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        if scope.closed:
            return
        # Save try: service renders the recipe once and persists it.
        try:
            self._assets.set_formula(data_key, recipe, overwrite=exists)
        # tolerated: Isolate provider/render/I/O failures; keep the draft unsaved.
        except Exception as exc:  # noqa: BLE001
            if not scope.closed:
                self._dialog_presenter.critical(self, "Save failed", str(exc))
            return
        if scope.closed:
            return
        self._current_data_key = data_key
        # A pending debounce render would re-render the same recipe we just
        # persisted; cancel it (the reload below repaints the preview).
        self._preview_timer.stop()
        self._reload_saved_asset(data_key, scope)

    def _reload_saved_asset(self, data_key: str, scope: LifetimeScope) -> None:
        # Reload failure is distinct from save failure.
        try:
            data = self._assets.load_data(data_key)
        # tolerated: Keep the saved asset/revision on provider reload failure.
        except Exception as exc:  # noqa: BLE001
            if scope.closed:
                return
            self._dialog_presenter.critical(self, "Reload failed", str(exc))
        else:
            if scope.closed:
                return
            self._preview.plot(
                data_key, data, normalize=self._normalize_check.isChecked()
            )
        if not scope.closed:
            self.refresh()
            if not scope.closed:
                self._select_data_key(data_key)

    def _rename_selected(self) -> None:
        scope = self._preview_scope
        old_key = self._selected_data_key()
        if old_key is None:
            return
        new_key, accepted = QInputDialog.getText(
            self,
            "Rename waveform",
            "New data_key:",
            text=old_key,
        )
        new_key = new_key.strip()
        if not accepted or scope.closed or new_key == old_key:
            return
        if not _DATA_KEY_RE.fullmatch(new_key):
            self._dialog_presenter.warning(
                self,
                "Invalid data_key",
                "data_key must match ^[A-Za-z][A-Za-z0-9_]*$",
            )
            return
        exists = new_key in self._known_data_keys()
        if scope.closed:
            return
        if exists:
            self._dialog_presenter.warning(
                self,
                "Rename failed",
                f"Arbitrary waveform {new_key!r} already exists.",
            )
            return
        try:
            self._assets.rename(old_key, new_key)
        # tolerated: Isolate provider/I/O failures before changing draft or selection.
        except Exception as exc:  # noqa: BLE001
            if not scope.closed:
                self._dialog_presenter.critical(self, "Rename failed", str(exc))
            return
        if not scope.closed:
            self._current_data_key = new_key
            self._data_key_edit.setText(new_key)
            self.refresh()
            if not scope.closed:
                self._select_data_key(new_key)

    def _delete_selected(self) -> None:
        scope = self._preview_scope
        data_key = self._selected_data_key()
        if data_key is None:
            return
        answer = QMessageBox.question(
            self,
            "Delete waveform",
            f"Delete arbitrary waveform {data_key!r}?",
        )
        if answer != QMessageBox.StandardButton.Yes or scope.closed:
            return
        try:
            self._assets.delete(data_key)
        # tolerated: Isolate provider/I/O failures before clearing the selected draft.
        except Exception as exc:  # noqa: BLE001
            if not scope.closed:
                self._dialog_presenter.critical(self, "Delete failed", str(exc))
            return
        if not scope.closed:
            self._current_data_key = None
            self.refresh()
            if not scope.closed:
                self._reset_draft()

    def _set_warning(self, message: str, *, is_error: bool = True) -> None:
        # Error feedback is red; purely informational notices (e.g. the
        # no-recipe selection notice) use a non-alarming amber instead.
        set_foreground(
            self._warning, error_colour(self) if is_error else warning_colour(self)
        )
        self._warning.setText(message)
        self._warning.setVisible(bool(message))

    def _next_data_key(self) -> str:
        existing = self._known_data_keys()
        index = 1
        while f"arb_data{index}" in existing:
            index += 1
        return f"arb_data{index}"

    def _known_data_keys(self) -> set[str]:
        return set(self._assets.list_data_keys())
