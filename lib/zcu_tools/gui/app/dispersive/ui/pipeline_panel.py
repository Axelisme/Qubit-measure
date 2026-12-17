"""PipelinePanelWidget — the dispersive single-flow analysis panel.

A single tabbed figure area below the controls gives each plot the full width
and height. The pipeline is:

1. **Fit inputs** — choose a fluxonium predictor by path.
2. **Load one-tone** — choose a source and preprocess it automatically. A change
   to predictor parameters reruns preprocessing on the reprojected spectrum.
3. **Tune g / r_f** — type values in MHz, drag the sliders, or click "Auto tune"
   to fit against the sample-flux lines. Then "Use these
   g/r_f" runs the predictor off-main, draws the Tune tab, and records the result (the
   accepted values are the final fit). The button is disabled while computing.
   Export writes the chosen output path and optionally updates the selected
   component's global ext.g and ext.bare_rf in GHz.

The heavy work (preprocess, predict, auto-tune) runs off-main via the shared
``BackgroundRunner`` (pool strategy), calling only the pure ``compute_*`` /
``predict_*`` / ``auto_tune`` controller methods and returning plain data; the
runner's ``on_done`` callback — on the Qt main thread — records State and draws the
figure (the worker never touches Qt widgets or pyplot, per ADR-0067). The figures
live on local ``FigureCanvasQTAgg`` widgets in the tabs.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from math import isfinite
from os.path import expanduser
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from qtpy.QtCore import QSignalBlocker, Qt, QTimer
from qtpy.QtWidgets import (
    QDialog,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

if TYPE_CHECKING:
    from zcu_tools.datafile import Container

from zcu_tools.analysis.dispersive.models import PreprocessResult
from zcu_tools.gui.app.analysis_project import spectrum_display_name
from zcu_tools.gui.app.dispersive.controller import Controller
from zcu_tools.gui.app.dispersive.services.viz import (
    SampleArtists,
    add_sample_line,
    move_sample_line,
    remove_sample_line,
    render_tune_figure,
    set_dispersion_lines,
    update_bare_line,
    update_sample_dots,
)
from zcu_tools.gui.lifetime import LifetimeScope
from zcu_tools.gui.session.adapters.qt_background import BackgroundRunner
from zcu_tools.gui.session.ports import BackgroundError
from zcu_tools.gui.widgets.dialog_lifecycle import DialogRefStore
from zcu_tools.gui.widgets.file_dialog import nearest_existing
from zcu_tools.gui.widgets.input_feedback import RejectionLineEdit
from zcu_tools.gui.widgets.load_dialog import LoadLocation
from zcu_tools.gui.widgets.selectable_text import make_label_selectable

from ._fit_export import DispersiveExportBox
from .error_messages import friendly_fit_message, friendly_io_message
from .tune_canvas import TuneCanvasWidget

logger = logging.getLogger(__name__)

# The r_f slider has this many ticks across the data's frequency span, so its
# precision is (freq span) / _RF_TICKS independent of the span's width.
_RF_TICKS = 300

# The g slider spans a fixed 0..200 MHz in 1 MHz ticks (default 50 MHz).
_G_MIN_MHZ = 0
_G_MAX_MHZ = 200
_G_DEFAULT_MHZ = 50

# Keep the bare line live but debounce the heavier sample-dot recompute.
_DOT_DEBOUNCE_MS = 150


@dataclass(frozen=True)
class _TuneParams:
    g: float  # GHz
    bare_rf: float  # GHz


@dataclass(frozen=True)
class _TuneData:
    rf_0: np.ndarray
    rf_1: np.ndarray
    t_fluxs: np.ndarray
    g: float
    bare_rf: float


@dataclass(frozen=True)
class _AutoTuneParams:
    sample_fluxs: np.ndarray
    g0: float  # GHz
    bare_rf0: float  # GHz
    g_bounds: tuple[float, float]  # GHz
    rf_bounds: tuple[float, float]  # GHz


def _mhz_text(ghz: float) -> str:
    # Move the decimal point in the shortest round-trip text. Multiplying the
    # binary float first can introduce spurious digits in the field.
    return format(Decimal(str(ghz)).scaleb(3), "f")


def _submitted_ghz(field: RejectionLineEdit, *, allow_zero: bool) -> float | None:
    """Read a changed MHz field in GHz, leaving invalid text marked in place."""
    if not field.isModified():
        return None
    try:
        mhz = float(field.text())
    except ValueError:
        field.set_rejection("Enter a finite number in MHz.")
        return None
    if not isfinite(mhz):
        field.set_rejection("Enter a finite number in MHz.")
        return None
    ghz = mhz / 1e3
    if mhz < 0 or (not allow_zero and ghz == 0):
        relation = "at least zero" if allow_zero else "greater than zero"
        field.set_rejection(f"Enter a frequency {relation} in MHz.")
        return None
    return ghz


class PipelinePanelWidget(QWidget):
    """The dispersive single-flow analysis panel."""

    def __init__(
        self,
        ctrl: Controller,
        parent: QWidget | None = None,
        *,
        experiments: frozenset[str] = frozenset(),
        recorded_device: Callable[[Container], str | None] = lambda _source: None,
    ) -> None:
        """Build the predictor/fit views with native Skip names and Device reader.

        recorded_device reads the scanned instrument from a native run, or
        returns None to use the predictor's first eligible instrument.
        """
        super().__init__(parent)
        self._ctrl = ctrl
        self._experiments = experiments
        self._recorded_device = recorded_device
        self._scope = LifetimeScope(self)
        self._refs = DialogRefStore()
        self._runner = BackgroundRunner(self)
        self._load_location: LoadLocation | None = None
        self._tune_artists = None
        # Sliders project these GHz values, not the other way around, unless
        # the user moves a slider. The frequency span is set by preprocessing.
        self._g_ghz = _G_DEFAULT_MHZ / 1e3
        self._bare_rf_ghz = 5.5
        self._rf_lo_ghz = 5.0
        self._rf_hi_ghz = 6.0
        self._dot_debounce = QTimer(self)
        self._dot_debounce.setSingleShot(True)
        self._dot_debounce.setInterval(_DOT_DEBOUNCE_MS)
        self._scope.connect(self._dot_debounce.timeout, self._on_dot_debounce_fired)
        self._scope.add_cleanup(self._dot_debounce.stop)

        self._build_ui()
        self._sync_enabled()

    def quiesce_background_work(self, timeout_ms: int = 5000) -> bool:
        """Pump the Qt owner loop until panel workers and deliveries drain.

        Call only on the GUI owner thread. timeout_ms is one total deadline in
        milliseconds for all workers and their tracked terminal deliveries.
        Negative values raise ValueError; zero only checks current completion.
        Return True when workers and deliveries have finished. Timeout returns
        False without discarding live workers or queued deliveries; retain the
        panel and retry if completion is required before releasing it.

        Workers may synchronously call the owner while draining. The nested
        event loop permits normal Qt reentrancy and does not close admission,
        cancel work, or establish hardware safety. Repeated drains are allowed.
        """
        return self._runner.quiesce(timeout_ms=timeout_ms)

    def dispose(self) -> None:
        """Retire the panel's callbacks and export controls before the window closes."""
        self._scope.close()

    # --- construction ----------------------------------------------------

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        top_row = QHBoxLayout()
        top_row.addWidget(self._build_inputs_section(), stretch=1)
        top_row.addWidget(self._build_load_section(), stretch=1)
        root.addLayout(top_row)
        root.addWidget(self._build_info_row())
        root.addWidget(self._build_progress_row())
        root.addWidget(self._build_tune_section())
        root.addWidget(self._build_figure_tabs(), stretch=1)

    def _build_inputs_section(self) -> QWidget:
        box = QGroupBox("1. Fit inputs")
        self._inputs_box = box
        layout = QHBoxLayout(box)
        self._predictor_path = QLineEdit()
        self._predictor_path.setObjectName("dispersive.predictor_path")
        self._predictor_path.setAccessibleName("Predictor")
        self._predictor_path.setPlaceholderText("Type a path and press Enter")
        browse = QPushButton("Browse…")
        browse.setObjectName("dispersive.predictor_browse")
        browse.setAccessibleName("Browse for predictor")
        layout.addWidget(QLabel("Predictor:"))
        layout.addWidget(self._predictor_path, stretch=1)
        layout.addWidget(browse)
        self._scope.connect(
            self._predictor_path.returnPressed, self._submit_predictor_path
        )
        self._scope.connect(browse.clicked, self._browse_predictor)
        return box

    def _build_load_section(self) -> QWidget:
        # Button only — the loaded one-tone status shows in the shared info row below.
        self._load_box = QGroupBox("2. Load one-tone spectrum")
        layout = QVBoxLayout(self._load_box)
        row = QHBoxLayout()
        # The load dialog carries the file picker + transpose toggle + live preview,
        # so the user can judge the axis orientation before loading.
        self._browse_btn = QPushButton("Load one-tone…")
        self._scope.connect(self._browse_btn.clicked, self._on_load_onetone)
        row.addWidget(self._browse_btn)
        row.addStretch(1)
        layout.addLayout(row)
        return self._load_box

    def _build_progress_row(self) -> QWidget:
        row = QWidget()
        layout = QVBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        self._busy_row = QWidget()
        busy = QHBoxLayout(self._busy_row)
        busy.setContentsMargins(0, 0, 0, 0)
        self._progress_label = QLabel()
        progress = QProgressBar()
        progress.setRange(0, 0)
        busy.addWidget(self._progress_label)
        busy.addWidget(progress, stretch=1)
        self._busy_row.hide()
        layout.addWidget(self._busy_row)
        self._preprocess_error = QLabel()
        self._preprocess_error.setObjectName("dispersive.preprocess_error")
        self._preprocess_error.setTextFormat(Qt.TextFormat.PlainText)
        self._preprocess_error.setWordWrap(True)
        make_label_selectable(self._preprocess_error)
        self._preprocess_error.hide()
        layout.addWidget(self._preprocess_error)
        return row

    def _build_info_row(self) -> QWidget:
        """Show loaded inputs, the spectrum and any assumed-zero devices."""
        bar = QWidget()
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(4, 0, 4, 0)
        self._inputs_label = QLabel("(no predictor loaded)")
        self._inputs_label.setObjectName("predictorInfo")
        make_label_selectable(self._inputs_label)
        self._inputs_label.setWordWrap(True)
        self._onetone_label = QLabel("(no one-tone loaded)")
        self._zero_devices_label = QLabel()
        self._zero_devices_label.setTextFormat(Qt.TextFormat.PlainText)
        self._zero_devices_label.setObjectName("dispersive.zero_devices")
        self._zero_devices_label.setWordWrap(True)
        make_label_selectable(self._onetone_label)
        layout.addWidget(self._inputs_label, stretch=3)
        layout.addWidget(self._onetone_label, stretch=1)
        layout.addWidget(self._zero_devices_label, stretch=2)
        return bar

    def _build_tune_section(self) -> QWidget:
        box = QGroupBox("3. Tune g / r_f and export")
        outer = QHBoxLayout(box)
        self._tune_controls = QWidget()
        controls = QVBoxLayout(self._tune_controls)

        self._g_slider = QSlider(Qt.Orientation.Horizontal)
        self._g_slider.setObjectName("couplingSlider")
        self._g_slider.setRange(_G_MIN_MHZ, _G_MAX_MHZ)
        self._g_slider.setValue(_G_DEFAULT_MHZ)
        self._g_field = RejectionLineEdit("Coupling in MHz (g ≥ 0).")
        self._g_field.setObjectName("dispersive.g_mhz")
        self._g_field.setText(_mhz_text(self._g_ghz))
        self._scope.connect(self._g_slider.valueChanged, self._on_g_slider)
        self._scope.connect(self._g_field.editingFinished, self._on_g_edited)
        controls.addLayout(
            self._frequency_row("g (MHz)", self._g_slider, self._g_field)
        )

        self._rf_slider = QSlider(Qt.Orientation.Horizontal)
        self._rf_slider.setObjectName("resonatorSlider")
        self._rf_slider.setRange(0, _RF_TICKS)
        self._rf_slider.setValue(_RF_TICKS // 2)
        self._rf_field = RejectionLineEdit("Bare resonator frequency in MHz (r_f > 0).")
        self._rf_field.setObjectName("dispersive.bare_rf_mhz")
        self._scope.connect(self._rf_slider.valueChanged, self._on_rf_slider)
        self._scope.connect(self._rf_field.editingFinished, self._on_rf_edited)
        controls.addLayout(
            self._frequency_row("r_f (MHz)", self._rf_slider, self._rf_field)
        )

        # Keep tune actions disabled separately from the path fields.
        bottom = QHBoxLayout()
        self._add_sample_btn = QPushButton("Add sample flux")
        self._add_sample_btn.clicked.connect(self._on_add_sample)
        self._clear_samples_btn = QPushButton("Clear samples")
        self._clear_samples_btn.clicked.connect(self._on_clear_samples)
        # Auto tune optimises g / r_f against the sample lines; only meaningful once
        # at least one sample line exists, so it is enabled/disabled in _sync_enabled.
        self._auto_tune_btn = QPushButton("Auto tune")
        self._auto_tune_btn.clicked.connect(self._on_auto_tune)
        self._tune_btn = QPushButton("Use these g / r_f")
        self._tune_btn.clicked.connect(self._on_tune)
        bottom.addWidget(self._add_sample_btn)
        bottom.addWidget(self._clear_samples_btn)
        bottom.addWidget(self._auto_tune_btn)
        bottom.addWidget(self._tune_btn)
        bottom.addStretch(1)
        controls.addLayout(bottom)
        outer.addWidget(self._tune_controls, stretch=1)
        self._export_box = DispersiveExportBox(self._ctrl)
        self._scope.add_cleanup(self._export_box.dispose)
        outer.addWidget(self._export_box, stretch=1)
        return box

    def _frequency_row(
        self, name: str, slider: QSlider, field: RejectionLineEdit
    ) -> QHBoxLayout:
        row = QHBoxLayout()
        label = QLabel(name)
        label.setBuddy(field)
        label.setFixedWidth(65)
        slider.setAccessibleName(name)
        field.setFixedWidth(160)
        row.addWidget(label)
        row.addWidget(slider, stretch=1)
        row.addWidget(field)
        return row

    def _build_figure_tabs(self) -> QWidget:
        """The shared tabbed figure area: Preprocess / Tune."""
        from qtpy.QtWidgets import QTabWidget

        self._tabs = QTabWidget()

        # Preprocess diagnostic (3-panel, vertical).
        self._diag_figure = Figure(figsize=(6, 8))
        self._diag_canvas = FigureCanvasQTAgg(self._diag_figure)
        self._tabs.addTab(self._diag_canvas, "Preprocess")

        # Tune figure (g/r_f lines over the norm-phase image — the final result).
        self._tune_canvas = TuneCanvasWidget()
        self._tabs.addTab(self._tune_canvas, "Tune")
        return self._tabs

    # --- enable/disable gating ------------------------------------------

    def _sync_enabled(self) -> None:
        st = self._ctrl.state
        has_inputs = st.fit_inputs is not None
        has_preprocess = st.preprocess is not None
        self._sync_onetone_info()
        self._load_box.setEnabled(has_inputs)
        self._tune_controls.setEnabled(has_preprocess)
        self._export_box.reset_message()
        self._sync_auto_tune_enabled()

    def _sync_onetone_info(self) -> None:
        from .load_dialog import zero_devices_notice

        onetone = self._ctrl.state.onetone
        if onetone is None:
            self._onetone_label.setText("(no one-tone loaded)")
            self._onetone_label.setToolTip("")
            notice = ""
        else:
            self._onetone_label.setText(
                f"Loaded: {spectrum_display_name(onetone.name)}"
            )
            self._onetone_label.setToolTip(onetone.name)
            notice = zero_devices_notice(onetone.zero_devices)
        self._zero_devices_label.setText(notice)
        self._zero_devices_label.setVisible(bool(notice))

    def _sync_auto_tune_enabled(self) -> None:
        """Auto tune needs sample-flux lines to define its objective; enable it only
        when at least one exists (sample lines live in the artists, not State, so this
        is called on add/clear too, not just on _sync_enabled)."""
        has_samples = (
            self._tune_artists is not None and len(self._tune_artists.samples) > 0
        )
        self._auto_tune_btn.setEnabled(has_samples)

    # --- section 1: inputs ----------------------------------------------

    def _browse_predictor(self) -> None:
        current = self._predictor_path.text().strip()
        previous = Path(expanduser(current))
        start = nearest_existing(str(previous.parent)) if current else str(Path.cwd())
        chooser = QFileDialog(
            self, "Open predictor", start, "JSON (*.json);;All files (*)"
        )
        chooser.setOption(QFileDialog.Option.DontUseNativeDialog)
        chooser.setFileMode(QFileDialog.FileMode.ExistingFile)
        if current:
            chooser.selectFile(previous.name)

        def finished(result: int) -> None:
            if result == QDialog.DialogCode.Accepted and self._inputs_box.isEnabled():
                (name,) = chooser.selectedFiles()
                self._load_predictor(name)

        self._refs.open_transient(chooser, on_finished=self._scope.callback(finished))

    def _submit_predictor_path(self) -> None:
        self._load_predictor(self._predictor_path.text().strip())

    def _load_predictor(self, path: str) -> None:
        previous_inputs = self._ctrl.state.fit_inputs
        try:
            self._ctrl.load_fit_inputs(path)
        # tolerated: Keep arbitrary predictor I/O failures inside the Qt callback.
        except Exception as exc:  # noqa: BLE001
            self._predictor_path.setText(self._ctrl.state.predictor or "")
            self._warn("Load inputs failed", friendly_io_message("Load", path, exc))
            return
        self._predictor_path.setText(self._ctrl.state.predictor or path)
        inputs = self._ctrl.state.fit_inputs
        if inputs is previous_inputs:
            return
        assert inputs is not None
        ej, ec, el = inputs.params
        periods = ", ".join(
            f"{name}: period={period:.4g} {inputs.flux.unit[name]}/Φ0"
            for name, period in inputs.flux.period.items()
        )
        self._inputs_label.setText(
            f"EJ/EC/EL = {ej:.3f}/{ec:.3f}/{el:.3f} GHz · "
            f"offset={inputs.flux.offset:.4g} Φ0 · {periods}"
        )
        if self._ctrl.state.onetone is not None:
            self._start_preprocess()
        else:
            self._sync_enabled()

    # --- section 2: load onetone ----------------------------------------

    def _on_load_onetone(self) -> None:
        from .load_dialog import LoadOnetoneDialog

        inputs = self._ctrl.state.fit_inputs
        if inputs is None:
            return
        dialog = LoadOnetoneDialog(
            inputs.flux.to_frame(),
            self,
            experiments=self._experiments,
            recorded_device=self._recorded_device,
            location=self._load_location,
        )
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)

        def _on_accepted() -> None:
            req = dialog.result_request()
            if req is None:
                return
            try:
                self._ctrl.load_onetone(
                    req.filepath,
                    req.device,
                    transpose_axes=req.transpose_axes,
                    selection=req.selection,
                )
            # tolerated: Isolate arbitrary spectrum load failures from Qt.
            except Exception as exc:  # noqa: BLE001
                self._warn(
                    "Load one-tone failed",
                    friendly_io_message("Load", req.filepath, exc),
                )
                return
            self._start_preprocess()

        scope = LifetimeScope(dialog)

        def _on_finished() -> None:
            self._load_location = dialog.load_location()
            self._onetone_dialog = None
            scope.close()

        scope.connect(dialog.accepted, self._scope.callback(_on_accepted))
        scope.connect(dialog.finished, _on_finished)
        self._onetone_dialog = dialog  # hold a reference so it is not GC'd while open
        dialog.open()

    # --- automatic preprocessing ---------------------------------------

    def _start_preprocess(self) -> None:
        # Neither old plots nor a pending dot refresh describe the new input.
        self._dot_debounce.stop()
        self._diag_figure.clear()
        self._diag_canvas.draw_idle()
        self._tune_canvas.clear()
        self._tune_artists = None
        self._g_field.setText(_mhz_text(self._g_ghz))
        self._g_field.set_rejection(None)
        self._rf_field.clear()
        self._rf_field.set_rejection(None)
        self._preprocess_error.hide()
        self._sync_onetone_info()
        self._begin_progress("Preprocessing…")
        self._runner.submit(
            self._ctrl.compute_preprocess,
            on_done=self._scope.callback(self._on_preprocess_done),
            on_error=self._scope.callback(self._on_preprocess_failed),
            run_in_pool=True,
        )

    def _on_preprocess_done(self, result: PreprocessResult) -> None:
        self._ctrl.record_preprocess(result)
        self._render_diagnostic(result)
        self._init_tune_view(result)
        self._show_tab(self._diag_canvas)
        self._end_progress()

    def _init_tune_view(self, result: PreprocessResult) -> None:
        """Set up the Tune tab from a fresh preprocessing result.

        Start from the exact median peak frequency and show its nearest slider tick.
        The tune figure shows the norm-phase background and the r_f line before
        the user runs the full dispersion prediction.
        """
        self._rf_lo_ghz = float(result.sp_freqs.min())
        self._rf_hi_ghz = float(result.sp_freqs.max())
        self._set_bare_rf(result.median_rf)
        self._tune_artists = render_tune_figure(
            self._tune_canvas.figure,
            result.sp_fluxs,
            result.sp_freqs,
            result.norm_phases,
            self._bare_rf_ghz,
        )
        # A fresh background drops any prior sample lines; re-arm drag on the new
        # artists so dragging targets them (move on drag, recompute on drop).
        self._tune_canvas.bind_drag(
            self._tune_artists, self._on_sample_drag, self._on_sample_drop
        )
        self._tune_canvas.redraw()

    def _rf_tick_for(self, rf_ghz: float) -> int:
        """The slider tick nearest a GHz r_f value (clamped into range)."""
        if rf_ghz <= self._rf_lo_ghz:
            return 0
        if rf_ghz >= self._rf_hi_ghz:
            return _RF_TICKS
        frac = (rf_ghz - self._rf_lo_ghz) / (self._rf_hi_ghz - self._rf_lo_ghz)
        return round(frac * _RF_TICKS)

    def _on_preprocess_failed(self, exc: BackgroundError) -> None:
        logger.exception("preprocess worker failed", exc_info=exc)
        # A worker failure can arrive while close is draining Qt deliveries.
        # Show it inline so it cannot start a blocking dialog in that drain.
        self._preprocess_error.setText(friendly_fit_message("Preprocess", exc))
        self._preprocess_error.show()
        self._end_progress()

    def _render_diagnostic(self, result: PreprocessResult) -> None:
        """The 3-panel diagnostic (signal magnitude / edelay / norm phases)."""
        st = self._ctrl.state
        assert st.onetone is not None
        raw = st.onetone.raw
        fig = self._diag_figure
        fig.clear()
        # add_subplot (vs subplots) gives a precise Axes type to pyright, avoiding
        # the subplots() overload's "not iterable" unpacking error. Stacked
        # vertically so the three share the flux x-axis at a glance.
        ax1 = fig.add_subplot(3, 1, 1)
        ax2 = fig.add_subplot(3, 1, 2)
        ax3 = fig.add_subplot(3, 1, 3)
        extent = (
            float(result.sp_fluxs[0]),
            float(result.sp_fluxs[-1]),
            float(result.sp_freqs[0]),
            float(result.sp_freqs[-1]),
        )
        ax1.set_title("Signal magnitude")
        ax1.imshow(
            np.abs(raw["signals"]).T,
            aspect="auto",
            origin="lower",
            extent=extent,
            interpolation="none",
        )
        ax2.set_title("Fitted edelay")
        ax2.plot(result.sp_fluxs, result.edelays)
        ax2.axhline(result.edelay, color="k", linestyle="--")
        ax2.grid(True)
        ax3.set_title("Normalized phases")
        ax3.imshow(
            result.norm_phases.T,
            aspect="auto",
            origin="lower",
            extent=extent,
            interpolation="none",
        )
        fig.tight_layout()
        self._diag_canvas.draw_idle()

    # --- section 3: tune (predict on "Use these g/r_f") ------------------

    def _set_g(self, ghz: float) -> None:
        self._g_ghz = ghz
        self._g_field.setText(_mhz_text(ghz))
        self._g_field.setModified(False)
        self._g_field.set_rejection(None)
        with QSignalBlocker(self._g_slider):
            self._g_slider.setValue(round(min(1e3 * ghz, _G_MAX_MHZ)))
        if self._tune_artists is not None:
            self._dot_debounce.start()

    def _set_bare_rf(self, ghz: float) -> None:
        self._bare_rf_ghz = ghz
        self._rf_field.setText(_mhz_text(ghz))
        self._rf_field.setModified(False)
        self._rf_field.set_rejection(None)
        with QSignalBlocker(self._rf_slider):
            self._rf_slider.setValue(self._rf_tick_for(ghz))
        if self._tune_artists is not None:
            update_bare_line(self._tune_artists, ghz)
            self._tune_canvas.redraw()
            self._dot_debounce.start()

    def _on_g_slider(self, value: int) -> None:
        self._set_g(value / 1e3)

    def _on_rf_slider(self, tick: int) -> None:
        self._set_bare_rf(
            self._rf_lo_ghz + (tick / _RF_TICKS) * (self._rf_hi_ghz - self._rf_lo_ghz)
        )

    def _on_g_edited(self) -> None:
        ghz = _submitted_ghz(self._g_field, allow_zero=True)
        if ghz is not None:
            self._set_g(ghz)

    def _on_rf_edited(self) -> None:
        ghz = _submitted_ghz(self._rf_field, allow_zero=False)
        if ghz is not None:
            self._set_bare_rf(ghz)

    def _on_dot_debounce_fired(self) -> None:
        """Recompute all sample dots once the tuning inputs have settled."""
        if self._tune_artists is not None:
            self._refresh_sample_dots()
            self._tune_canvas.redraw()

    # --- sample-flux lines (draggable; live single-point dots) -----------

    def _on_add_sample(self) -> None:
        """Drop a new sample-flux line at the center of the flux axis + its dots."""
        if self._tune_artists is None or self._ctrl.state.preprocess is None:
            return
        sp_fluxs = self._ctrl.state.preprocess.sp_fluxs
        flux = float(0.5 * (sp_fluxs[0] + sp_fluxs[-1]))
        add_sample_line(self._tune_artists, flux)
        self._refresh_sample_dots()
        self._tune_canvas.redraw()
        self._sync_auto_tune_enabled()  # first sample enables Auto tune

    def _on_clear_samples(self) -> None:
        """Remove every sample line + its dots in place (keeps the dispersion lines)."""
        if self._tune_artists is None:
            return
        for sample in list(self._tune_artists.samples):
            remove_sample_line(self._tune_artists, sample)
        self._tune_canvas.redraw()
        self._sync_auto_tune_enabled()  # no samples left disables Auto tune

    def _on_sample_drag(self, sample: SampleArtists, flux: float) -> None:
        """Motion callback: move the grabbed line VISUALLY only (no compute while
        dragging — the dot is recomputed on release in ``_on_sample_drop``)."""
        if self._tune_artists is None or self._ctrl.state.preprocess is None:
            return
        sp_fluxs = self._ctrl.state.preprocess.sp_fluxs
        flux = float(np.clip(flux, sp_fluxs[0], sp_fluxs[-1]))
        move_sample_line(sample, flux)
        self._tune_canvas.redraw()

    def _on_sample_drop(self, sample: SampleArtists) -> None:
        """Release callback: recompute the dropped line's dot now the drag has ended."""
        if self._tune_artists is None or self._ctrl.state.preprocess is None:
            return
        self._compute_sample_dots([sample])
        self._tune_canvas.redraw()

    def _refresh_sample_dots(self) -> None:
        """Recompute every sample line's ground/excited dots for the current g/r_f."""
        if self._tune_artists is not None and self._tune_artists.samples:
            self._compute_sample_dots(self._tune_artists.samples)

    def _compute_sample_dots(self, samples: list[SampleArtists]) -> None:
        """Predict and set the dots for each sample line at the current g / r_f."""
        # A batched single-point predict is read-only and fast enough for the owner.
        if self._tune_artists is None or not samples:
            return
        fluxs = np.array([s.flux for s in samples], dtype=np.float64)
        try:
            rf_0, rf_1 = self._ctrl.predict_sample_points(
                fluxs, self._g_ghz, self._bare_rf_ghz
            )

        except Exception:  # a sample dot must not break tuning
            logger.exception("sample-point prediction failed")
            return
        for sample, r0, r1 in zip(samples, rf_0, rf_1, strict=False):
            update_sample_dots(self._tune_artists, sample, float(r0), float(r1))

    def _on_tune(self) -> None:
        """Run the predictor off-main at the current g / r_f, then draw and record.

        The manual tuning IS the final fit: the done slot records the accepted
        g/bare_rf and draws the dispersion lines. The button is disabled while the
        prediction is in flight, so a new run cannot start until it finishes.
        """
        if self._ctrl.state.preprocess is None:
            return
        params = _TuneParams(g=self._g_ghz, bare_rf=self._bare_rf_ghz)
        self._begin_progress("Predicting…")
        ctrl = self._ctrl

        def _predict() -> _TuneData:
            # The LRU-cached predictor reads State but does not write it, so it is
            # safe off-main; no routing/pbar scope, so enter=None.
            rf_0, rf_1 = ctrl.predict_dispersive(params.g, params.bare_rf, return_dim=2)
            t_fluxs = ctrl.predict_flux_axis()
            return _TuneData(rf_0, rf_1, t_fluxs, params.g, params.bare_rf)

        self._runner.submit(
            _predict,
            on_done=self._scope.callback(self._on_tune_done),
            on_error=self._scope.callback(self._on_tune_failed),
            run_in_pool=True,
        )

    def _on_tune_done(self, data: _TuneData) -> None:
        if self._tune_artists is None:
            self._end_progress()
            return
        # The accepted tuning IS the result: record g/bare_rf, then draw the
        # dispersion lines over the (already-drawn) background + r_f line.
        self._ctrl.set_manual_fit(data.g, data.bare_rf)
        set_dispersion_lines(
            self._tune_artists,
            data.t_fluxs,
            data.rf_0,
            data.rf_1,
            data.g,
            data.bare_rf,
        )
        self._tune_canvas.redraw()
        self._show_tab(self._tune_canvas)
        self._end_progress()

    def _on_tune_failed(self, exc: BackgroundError) -> None:
        logger.exception("predict worker failed", exc_info=exc)
        self._end_progress()
        self._warn("Tune failed", friendly_fit_message("Tune", exc))

    # --- auto tune (scipy optimiser over the sample lines) ---------------

    def _on_auto_tune(self) -> None:
        """Optimise g / r_f against the sample lines off-main without accepting a fit."""
        if self._tune_artists is None or self._ctrl.state.preprocess is None:
            return
        sample_fluxs = np.array(
            [s.flux for s in self._tune_artists.samples], dtype=np.float64
        )
        if sample_fluxs.size == 0:
            return
        g_lo, g_hi = _G_MIN_MHZ / 1e3, _G_MAX_MHZ / 1e3
        rf_lo, rf_hi = self._rf_lo_ghz, self._rf_hi_ghz
        # Limit the optimiser's seed, not the values entered for a manual fit.
        params = _AutoTuneParams(
            sample_fluxs=sample_fluxs,
            g0=min(max(self._g_ghz, g_lo), g_hi),
            bare_rf0=min(max(self._bare_rf_ghz, rf_lo), rf_hi),
            g_bounds=(g_lo, g_hi),
            rf_bounds=(rf_lo, rf_hi),
        )
        self._begin_progress("Auto tuning…")
        ctrl = self._ctrl

        def _optimise() -> _TuneParams:
            # The slow iterative scipy search reads State but does not write it, so
            # it is safe off-main; no routing/pbar scope, so enter=None.
            g, bare_rf = ctrl.auto_tune(
                params.sample_fluxs,
                params.g0,
                params.bare_rf0,
                params.g_bounds,
                params.rf_bounds,
            )
            return _TuneParams(g, bare_rf)

        self._runner.submit(
            _optimise,
            on_done=self._scope.callback(self._on_auto_tune_done),
            on_error=self._scope.callback(self._on_auto_tune_failed),
            run_in_pool=True,
        )

    def _on_auto_tune_done(self, result: _TuneParams) -> None:
        self._set_g(result.g)
        self._set_bare_rf(result.bare_rf)
        self._end_progress()

    def _on_auto_tune_failed(self, exc: BackgroundError) -> None:
        logger.exception("auto-tune worker failed", exc_info=exc)
        self._end_progress()
        self._warn("Auto tune failed", friendly_fit_message("Auto tune", exc))

    # --- tabs + export --------------------------------------------------

    def _show_tab(self, widget: QWidget) -> None:
        idx = self._tabs.indexOf(widget)
        if idx >= 0:
            self._tabs.setCurrentIndex(idx)

    # --- progress + messages --------------------------------------------

    def _begin_progress(self, action: str) -> None:
        """Freeze inputs while a worker is reading them and show its busy bar."""
        self._inputs_box.setEnabled(False)
        self._load_box.setEnabled(False)
        self._tune_controls.setEnabled(False)
        self._export_box.setEnabled(False)
        self._progress_label.setText(action)
        self._busy_row.show()

    def _end_progress(self) -> None:
        """Restore available actions for the results actually present."""
        self._busy_row.hide()
        self._inputs_box.setEnabled(True)
        self._export_box.setEnabled(True)
        self._sync_enabled()

    def _warn(self, title: str, message: str) -> None:
        QMessageBox.warning(self, title, message)
