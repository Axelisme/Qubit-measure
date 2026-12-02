"""Measure's standalone editor for a local FAST-DRAG pulse design."""

from __future__ import annotations

from time import perf_counter
from typing import Literal

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from pydantic import BaseModel, ConfigDict, Field
from qtpy.QtCore import QSignalBlocker
from qtpy.QtWidgets import (
    QDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from zcu_tools.analysis.failure import AnalysisFailed
from zcu_tools.analysis.fast_drag import (
    AvoidLine,
    DesignRequest,
    FastDragShape,
    design,
    render,
)
from zcu_tools.gui.lifetime import LifetimeScope
from zcu_tools.gui.session.persistence import PersistenceError, SingleFileCaretaker

from .fast_drag_avoid_table import MAX_FREQUENCY_MHZ, AvoidTable

_SUBSCRIPTS = "₁₂₃₄₅₆₇"


class _DesignerSnapshot(BaseModel):
    """Detached draft text; the number of weight entries is the harmonic count."""

    model_config = ConfigDict(extra="forbid")
    version: Literal[1] = 1
    duration: str = "100"
    carrier: str = ""
    weights: tuple[str, ...] = Field(
        default=("1", "0", "0"), min_length=1, max_length=len(_SUBSCRIPTS)
    )
    beta: str = "0"
    avoid: tuple[AvoidLine, ...] = ()


class _DesignerSnapshotCodec:
    def default(self) -> _DesignerSnapshot:
        return _DesignerSnapshot()

    def decode(self, raw: object) -> _DesignerSnapshot:
        return _DesignerSnapshot.model_validate(raw)

    def encode(self, state: _DesignerSnapshot) -> object:
        return state.model_dump(mode="json")


class FastDragDesigner(QDialog):
    """Edit and preview a FAST-DRAG design without touching session resources.

    Construct on the Qt owner thread. Reject hides the retained dialog;
    done is the terminal cleanup used by the owning registry.
    """

    def __init__(self, *, parent: QWidget) -> None:
        super().__init__(parent)
        self.setWindowTitle("FAST-DRAG designer")
        self._scope = LifetimeScope(self)
        self._duration = self._field("duration")
        self._carrier = self._field("carrier")
        self._harmonics = QSpinBox()
        self._harmonics.setObjectName("fast_drag.harmonics")
        self._harmonics.setRange(1, len(_SUBSCRIPTS))
        self._harmonics.setKeyboardTracking(False)
        self._displayed_count = 0
        self._weights = [self._field(f"c{i}") for i in range(1, len(_SUBSCRIPTS) + 1)]
        self._beta = self._field("beta")
        self._weight_fields = QFormLayout()
        self._avoid = AvoidTable()
        self._add_line_button = self._button("新增")
        self._remove_lines_button = self._button("刪除選取列")
        self._design_button = self._button("設計")
        self._status = QStatusBar()
        self._status.setSizeGripEnabled(False)

        figure = Figure(figsize=(7.0, 7.0), layout="constrained")
        self._canvas = FigureCanvasQTAgg(figure)
        self._waveform_ax = figure.add_subplot(311)
        self._envelope_ax = figure.add_subplot(312)
        self._squared_envelope_ax = figure.add_subplot(313)

        self._layout_designer()
        self._scope.add_cleanup(self._avoid.dispose)
        for field in (self._duration, self._carrier, *self._weights, self._beta):
            self._scope.connect(field.editingFinished, self._commit)
        self._scope.connect(self._harmonics.valueChanged, self._commit)
        self._scope.connect(self._add_line_button.clicked, self._add_avoid_line)
        self._scope.connect(
            self._remove_lines_button.clicked, self._avoid.remove_selected
        )
        self._scope.connect(self._avoid.lines_changed, self._commit)
        self._scope.connect(self._design_button.clicked, self._design)
        self._caretaker: SingleFileCaretaker[_DesignerSnapshot, None] = (
            SingleFileCaretaker(
                self, codec=_DesignerSnapshotCodec(), filename="fast_drag_designer.json"
            )
        )
        outcome = self._caretaker.restore_all()
        if outcome.load_error is not None:
            self._status.showMessage(str(outcome.load_error))
        self.resize(1160, 760)

    @staticmethod
    def _button(text: str) -> QPushButton:
        button = QPushButton(text)
        button.setAutoDefault(False)
        return button

    @staticmethod
    def _field(name: str) -> QLineEdit:
        field = QLineEdit()
        field.setObjectName(f"fast_drag.{name}")
        return field

    def _layout_designer(self) -> None:
        settings = QGroupBox("波形設定")
        fields = QFormLayout(settings)
        fields.addRow("時長 (ns)", self._duration)
        fields.addRow("載頻 (MHz)", self._carrier)
        fields.addRow("諧波數 N", self._harmonics)
        avoid = QGroupBox("避開頻率")
        avoid_fields = QVBoxLayout(avoid)
        avoid_fields.addWidget(self._avoid)
        row_buttons = QHBoxLayout()
        row_buttons.addWidget(self._add_line_button)
        row_buttons.addWidget(self._remove_lines_button)
        avoid_fields.addLayout(row_buttons)
        avoid_fields.addWidget(self._design_button)

        weights = QGroupBox("FAST-DRAG 權重")
        weights.setLayout(self._weight_fields)
        for subscript, field in zip(_SUBSCRIPTS, self._weights, strict=True):
            self._weight_fields.addRow(f"c{subscript}", field)
        self._weight_fields.addRow("β (ns)", self._beta)

        actions = QHBoxLayout()
        for caption in ("註冊波形", "存設計檔…", "載入設計檔…"):
            button = self._button(caption)
            button.setEnabled(False)
            actions.addWidget(button)

        form = QVBoxLayout()
        form.addWidget(settings)
        form.addWidget(avoid)
        form.addWidget(weights)
        form.addStretch()
        form.addLayout(actions)
        form.addWidget(self._status)

        body = QHBoxLayout(self)
        sidebar = QWidget()
        sidebar.setLayout(form)
        sidebar.setMinimumWidth(405)
        body.addWidget(sidebar)
        body.addWidget(self._canvas, stretch=1)

    def _read_carrier(self) -> float | None:
        try:
            carrier = float(self._carrier.text())
        except ValueError:
            return None
        return carrier if 0 <= carrier <= MAX_FREQUENCY_MHZ else None

    def _add_avoid_line(self) -> None:
        carrier = self._read_carrier()
        if carrier is not None:
            self._avoid.append(carrier)

    def _request(self) -> DesignRequest:
        carrier = self._read_carrier()
        if carrier is None:
            raise ValueError(f"請輸入載頻 (0–{MAX_FREQUENCY_MHZ} MHz)")
        return DesignRequest(
            float(self._duration.text()),
            carrier,
            self._harmonics.value(),
            self._avoid.lines(),
        )

    def _shape(self) -> FastDragShape:
        return FastDragShape(
            tuple(
                float(field.text())
                for field in self._weights[: self._harmonics.value()]
            ),
            beta_ns=float(self._beta.text()),
        )

    def _fill_shape(self, shape: FastDragShape) -> None:
        for i, coefficient in enumerate(shape.i_weights):
            self._weights[i].setText(str(coefficient))
        self._beta.setText(str(shape.beta_ns))

    def _sync_weight_fields(self) -> None:
        count = self._harmonics.value()
        for i, field in enumerate(self._weights):
            if count <= i < self._displayed_count:
                field.setText("0")
            self._weight_fields.setRowVisible(field, i < count)
        self._displayed_count = count

    def _clear_preview(self) -> None:
        for axis in (self._waveform_ax, self._envelope_ax, self._squared_envelope_ax):
            axis.clear()
            axis.set_axis_off()
        self._canvas.draw_idle()

    def _refresh_preview(self) -> None:
        self._sync_weight_fields()
        self._add_line_button.setEnabled(self._read_carrier() is not None)
        try:
            request = self._request()
        except ValueError as exc:
            self._design_button.setEnabled(False)
            self._clear_preview()
            self._status.showMessage(str(exc))
            return
        self._design_button.setEnabled(True)
        try:
            render(
                request,
                self._shape(),
                waveform_ax=self._waveform_ax,
                envelope_ax=self._envelope_ax,
                squared_envelope_ax=self._squared_envelope_ax,
            )
        except (ValueError, ArithmeticError) as exc:
            self._clear_preview()
            self._status.showMessage(str(exc))
            return
        for axis in (self._waveform_ax, self._envelope_ax, self._squared_envelope_ax):
            axis.set_axis_on()
        self._canvas.draw_idle()
        self._status.clearMessage()

    def _save_cache(self) -> None:
        try:
            self._caretaker.flush()
        except PersistenceError as exc:
            self._status.showMessage(str(exc))

    def _commit(self) -> None:
        self._refresh_preview()
        self._save_cache()

    def _design(self) -> None:
        started = perf_counter()
        try:
            result = design(self._request())
        except (AnalysisFailed, ValueError, ArithmeticError) as exc:
            self._status.showMessage(str(exc))
            return
        elapsed = perf_counter() - started
        self._fill_shape(result.shape)
        self._commit()
        if not self._status.currentMessage():
            message = f"設計完成 ({elapsed:.3f} s)"
            if result.warning:
                message = f"{message}；{result.warning}"
            self._status.showMessage(message)

    def capture_persisted_state(self) -> _DesignerSnapshot:
        """Return detached editor contents and committed RF rows for user-cache I/O."""
        return _DesignerSnapshot(
            duration=self._duration.text(),
            carrier=self._carrier.text(),
            weights=tuple(
                field.text() for field in self._weights[: self._harmonics.value()]
            ),
            beta=self._beta.text(),
            avoid=self._avoid.lines(),
        )

    def restore_persisted_state(self, state: _DesignerSnapshot) -> None:
        """Replace the entire local draft and redraw without writing the cache."""
        self._duration.setText(state.duration)
        self._carrier.setText(state.carrier)
        with QSignalBlocker(self._harmonics):
            self._harmonics.setValue(len(state.weights))
        for i, field in enumerate(self._weights):
            field.setText(state.weights[i] if i < len(state.weights) else "0")
        self._beta.setText(state.beta)
        self._avoid.restore_lines(state.avoid)
        self._refresh_preview()

    def _save_on_close(self) -> None:
        focused = self.focusWidget()
        if focused is not None:
            focused.clearFocus()
        self._save_cache()

    def reject(self) -> None:
        """Save and hide without finishing so the registry can show this instance again."""
        self._save_on_close()
        self.hide()

    def done(self, a0: int) -> None:
        """Save, retire editor callbacks and finish this retained dialog."""
        self._save_on_close()
        self._scope.close()
        super().done(a0)
