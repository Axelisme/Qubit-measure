"""Measure's standalone editor for a local FAST-DRAG pulse design."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Literal

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from pydantic import BaseModel, ConfigDict, Field
from qtpy.QtCore import QSignalBlocker
from qtpy.QtWidgets import (
    QDialog,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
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
    sample_asset_waveform,
)
from zcu_tools.gui.expected_error import FailedPreconditionError
from zcu_tools.gui.lifetime import LifetimeScope
from zcu_tools.gui.session.persistence import PersistenceError, SingleFileCaretaker
from zcu_tools.resources.fast_drag_design_file import (
    FastDragAvoidLine,
    FastDragDesignFile,
    FastDragDesignSource,
    default_fast_drag_name,
    load_fast_drag_design_file,
    save_fast_drag_design_file,
    unique_fast_drag_name,
)
from zcu_tools.resources.waveform_assets import ArbWaveformError

from .fast_drag_avoid_table import MAX_FREQUENCY_MHZ, AvoidTable

if TYPE_CHECKING:
    from zcu_tools.gui.session.arb_waveform import ArbWaveformPort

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
    """Edit, register, save and load a standalone FAST-DRAG design.

    Construct on the Qt owner thread. arb_waveforms writes to the current entry;
    the host supplies that entry's storage projection separately. Reject hides
    the retained dialog; done is terminal cleanup. No action edits a pulse.
    """

    def __init__(self, arb_waveforms: ArbWaveformPort, *, parent: QWidget) -> None:
        super().__init__(parent)
        self.setWindowTitle("FAST-DRAG designer")
        self._scope = LifetimeScope(self)
        self._arb_waveforms = arb_waveforms
        self._designs_path: Path | None = None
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
        self._register_button = self._button("註冊波形")
        self._save_button = self._button("存設計檔…")
        self._load_button = self._button("載入設計檔…")
        self._name_prompt = QInputDialog(self)
        self._name_prompt.setWindowTitle("註冊波形")
        self._name_prompt.setLabelText("波形名稱")
        self.set_entry_storage(None, writable=False)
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
        self._scope.connect(self._register_button.clicked, self._prompt_waveform_name)
        self._scope.connect(
            self._name_prompt.textValueSelected, self._register_waveform
        )
        self._scope.connect(self._save_button.clicked, self._save_design_file)
        self._scope.connect(self._load_button.clicked, self._load_design_file)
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
        for button in (self._register_button, self._save_button, self._load_button):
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

    def set_entry_storage(self, directory: Path | None, *, writable: bool) -> None:
        """Set the current entry's design directory, or None without an entry.

        writable is the host's current permission to mutate that entry.
        Entry and permission changes do not affect the editable local draft.
        """
        can_write = directory is not None and writable
        if not can_write or directory != self._designs_path:
            self._name_prompt.reject()
        self._designs_path = directory
        self._register_button.setEnabled(can_write)
        self._save_button.setEnabled(can_write)
        self._load_button.setEnabled(directory is not None)

    def _prompt_waveform_name(self) -> None:
        try:
            request = self._request()
        except ValueError as exc:
            self._status.showMessage(str(exc))
            return
        self._name_prompt.setTextValue(
            default_fast_drag_name(request.duration_ns, request.carrier_mhz)
        )
        self._name_prompt.open()
        # Qt sizes QInputDialog on open, without accounting for the default text.
        self._name_prompt.resize(360, self._name_prompt.height())

    def _register_waveform(self, base_name: str) -> None:
        if not self._register_button.isEnabled():
            return
        try:
            request = self._request()
            samples = sample_asset_waveform(request.duration_ns, self._shape())
            occupied = set(self._arb_waveforms.list_data_keys())
            while True:
                name = unique_fast_drag_name(base_name.strip(), occupied)
                try:
                    self._arb_waveforms.import_data(
                        name,
                        idata=samples.idata,
                        qdata=samples.qdata,
                        time=samples.time,
                    )
                except ArbWaveformError as exc:
                    if exc.reason != "data_key_exists":
                        raise
                    occupied.add(name)
                else:
                    break
        except (ValueError, ArithmeticError, OSError, FailedPreconditionError) as exc:
            if not self._scope.closed:
                self._status.showMessage(str(exc))
            return
        if not self._scope.closed:
            self._status.showMessage(f"已註冊波形：{name}")

    def _save_design_file(self) -> None:
        directory = self._designs_path
        if directory is None or not self._save_button.isEnabled():
            return
        try:
            request = self._request()
            shape = self._shape()
            record = FastDragDesignFile(
                duration_ns=request.duration_ns,
                design_carrier_mhz=request.carrier_mhz,
                avoid=tuple(
                    FastDragAvoidLine(
                        freq_mhz=line.freq_mhz,
                        half_width_mhz=line.half_width_mhz,
                        weight=line.weight,
                        photons=line.photons,
                    )
                    for line in request.avoid
                ),
                i_weights=shape.i_weights,
                beta_ns=shape.beta_ns,
                source=FastDragDesignSource(
                    created_at=datetime.now(timezone.utc).isoformat()
                ),
            )
            base_name = default_fast_drag_name(request.duration_ns, request.carrier_mhz)
            occupied = {path.stem for path in directory.glob("*.json")}
            while True:
                name = unique_fast_drag_name(base_name, occupied)
                path = directory / f"{name}.json"
                try:
                    save_fast_drag_design_file(path, record)
                except FileExistsError:
                    if not (path.exists() or path.is_symlink()):
                        raise
                    occupied.add(name)
                else:
                    break
        except (ValueError, OSError) as exc:
            self._status.showMessage(str(exc))
            return
        self._status.showMessage(f"已存設計檔：{path.name}")

    def _load_design_file(self) -> None:
        directory = self._designs_path
        if directory is None:
            return
        try:
            if not directory.is_dir():
                raise ValueError(f"找不到設計檔目錄：{directory}")
            filename, _ = QFileDialog.getOpenFileName(
                self,
                "載入設計檔",
                str(directory),
                "FAST-DRAG design (*.json)",
                options=(
                    QFileDialog.Option.DontUseNativeDialog | QFileDialog.Option.ReadOnly
                ),
            )
            if not filename or self._scope.closed or directory != self._designs_path:
                return
            path = Path(filename).resolve()
            if path.parent != directory.resolve():
                raise ValueError(f"請從目前 entry 的設計檔目錄選檔：{directory}")
            record = load_fast_drag_design_file(path)
            state = _DesignerSnapshot(
                duration=str(record.duration_ns),
                carrier=str(record.design_carrier_mhz),
                weights=tuple(map(str, record.i_weights)),
                beta=str(record.beta_ns),
                avoid=tuple(
                    AvoidLine(
                        line.freq_mhz, line.half_width_mhz, line.weight, line.photons
                    )
                    for line in record.avoid
                ),
            )
        except (ValueError, OSError) as exc:
            self._status.showMessage(str(exc))
            return
        self.restore_persisted_state(state)
        if not self._status.currentMessage():
            self._status.showMessage(f"已載入設計檔：{path.name}")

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
        self._name_prompt.reject()
        self._save_on_close()
        self.hide()

    def done(self, a0: int) -> None:
        """Save, retire editor callbacks and finish this retained dialog."""
        self._name_prompt.reject()
        self._save_on_close()
        self._scope.close()
        super().done(a0)
