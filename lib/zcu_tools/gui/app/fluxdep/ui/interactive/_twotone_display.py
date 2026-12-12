"""Presentation-only controls for the J3 spectrum."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Literal

import numpy as np
from matplotlib.backend_bases import MouseButton, MouseEvent
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from qtpy import QtWidgets

from zcu_tools.analysis.fluxdep.twotone_detect import TwoToneDetection
from zcu_tools.gui.lifetime import LifetimeScope
from zcu_tools.plotting.fluxdep.twotone import TwoTonePickDisplay

from .base import picker_object_name

_Signal = Literal["z", "S"]
_Bound = Literal[0, 1]
_Range = tuple[float, float]
_MAX_CUT = 1e6


class TwoToneDisplayPanel(QtWidgets.QGroupBox):
    """Own view preferences and notify the picker to redraw without an Action."""

    def __init__(self, scope: LifetimeScope, redraw: Callable[[], None]) -> None:
        """Register presentation callbacks in the picker's lifetime scope."""
        super().__init__("Display")
        self._redraw = redraw
        self._detection: TwoToneDetection | None = None
        self._ranges: dict[_Signal, _Range] = {}
        self._drag: _Bound | None = None
        form = QtWidgets.QFormLayout(self)
        self._signal = QtWidgets.QComboBox()
        self._signal.addItems(["|z|", "S"])
        self._signal.setObjectName(picker_object_name("display_signal"))
        self._signal.setAccessibleName("Background signal")
        form.addRow("Background signal", self._signal)
        scope.connect(self._signal.currentIndexChanged, self._switch_signal)

        self._fields = (QtWidgets.QLineEdit(), QtWidgets.QLineEdit())
        for bound, action, label in (
            (0, "gray_lower", "Gray lower (σ)"),
            (1, "gray_upper", "Gray upper (σ)"),
        ):
            field = self._fields[bound]
            field.setObjectName(picker_object_name(action))
            field.setAccessibleName(label)
            field.setToolTip("Enter ordered limits from −1,000,000 to 1,000,000 σ.")
            form.addRow(label, field)
            scope.connect(field.editingFinished, lambda bound=bound: self._edit(bound))

        form.addRow(self._build_histogram(scope))
        self._show_limits()

        def toggle(
            text: str, action: str, *, checked: bool = True
        ) -> QtWidgets.QCheckBox:
            control = QtWidgets.QCheckBox(text)
            control.setObjectName(picker_object_name(action))
            control.setChecked(checked)
            scope.connect(control.toggled, redraw)
            form.addRow(control)
            return control

        self._source1 = toggle("Show source 1 points", "show_source1")
        self._source2 = toggle("Show source 2 points", "show_source2")
        self._changes = toggle("Show changes", "show_changes")
        self._origin = toggle("Show origin", "show_origin")
        self._erased = toggle("Show erased area", "show_erased", checked=False)

    def _build_histogram(self, scope: LifetimeScope) -> FigureCanvasQTAgg:
        figure = Figure(figsize=(2.4, 1.5))
        figure.subplots_adjust(left=0.16, right=0.96, top=0.86, bottom=0.27)
        self._histogram = FigureCanvasQTAgg(figure)
        self._histogram.setObjectName(picker_object_name("display_histogram"))
        self._histogram.setMinimumHeight(150)
        self._histogram.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed
        )
        self._axes = figure.add_subplot()
        self._axes.set_title("Drag a line to adjust the range", fontsize=8)
        self._axes.set_xlabel("|z| (σ)", fontsize=8)
        self._axes.set_ylabel("Cells", fontsize=8)
        self._axes.set_yscale("log")
        self._axes.set_ylim(0.8, 10)
        self._axes.tick_params(labelsize=7)
        self._distribution = self._axes.stairs([], [0], color="#808080", fill=True)
        self._cuts = (
            self._axes.axvline(color="black"),
            self._axes.axvline(color="black"),
        )
        self._x_span = (0.0, 1.0)
        connect = self._histogram.mpl_connect
        for connection in (
            connect("button_press_event", scope.callback(self._press)),
            connect("motion_notify_event", scope.callback(self._move)),
            connect("button_release_event", scope.callback(self._release)),
        ):
            scope.add_cleanup(
                lambda connection=connection: self._histogram.mpl_disconnect(connection)
            )
        return self._histogram

    def options(self, *, show_points: bool) -> TwoTonePickDisplay:
        """Return the current presentation options; show_points is the global override."""
        return TwoTonePickDisplay(
            signal=self._active_signal(),
            value_range=self._ranges.get(self._active_signal()),
            show_source1=self._source1.isChecked(),
            show_source2=self._source2.isChecked(),
            show_points=show_points,
            show_changes=self._changes.isChecked(),
            show_origin=self._origin.isChecked(),
            show_erased=self._erased.isChecked(),
        )

    def project(self, detection: TwoToneDetection) -> None:
        """Refresh the histogram and reset only ranges with changed peak cutoffs."""
        previous = self._detection
        if detection is previous:
            return
        self._detection = detection
        for signal in ("z", "S"):
            source = detection.source1 if signal == "z" else detection.source2
            before = (
                None
                if previous is None
                else (previous.source1 if signal == "z" else previous.source2)
            )
            if before is None or (before.threshold, before.prominence) != (
                source.threshold,
                source.prominence,
            ):
                self._ranges[signal] = TwoTonePickDisplay.default_value_range(source)
        self._show_distribution()

    def _active_signal(self) -> _Signal:
        return "z" if self._signal.currentIndex() == 0 else "S"

    def _switch_signal(self) -> None:
        self._show_distribution()
        self._redraw()

    def _show_distribution(self) -> None:
        self._drag = None
        is_z = self._active_signal() == "z"
        self._axes.set_xlabel("|z| (σ)" if is_z else "S (σ)", fontsize=8)
        if self._detection is not None:
            signal = (
                self._detection.z_magnitude if is_z else self._detection.source2_signal
            )
            finite = signal[np.isfinite(signal)]
            counts, edges = np.histogram(finite, bins=60)
            self._distribution.set_data(values=counts, edges=edges, baseline=0.8)
            self._axes.set_ylim(0.8, max(10.0, int(counts.max()) * 1.2))
            self._x_span = float(edges[0]), float(edges[-1])
        self._show_limits(fit=True)

    def _show_limits(self, *, fit: bool = False) -> None:
        limits = self._ranges.get(self._active_signal())
        for field, cut in zip(self._fields, self._cuts, strict=True):
            field.setEnabled(limits is not None)
            cut.set_visible(limits is not None)
        if limits is not None:
            for field, cut, value in zip(self._fields, self._cuts, limits, strict=True):
                field.setText(f"{value:.9g}")
                cut.set_xdata([value, value])
            if fit:
                lower = min(self._x_span[0], limits[0])
                upper = max(self._x_span[1], limits[1])
                padding = 0.05 * (upper - lower)
                self._axes.set_xlim(lower - padding, upper + padding)
        self._histogram.draw_idle()

    def _edit(self, bound: _Bound) -> None:
        field = self._fields[bound]
        if not field.isModified():
            return
        try:
            value = float(field.text())
        except ValueError:
            self._show_limits()
            return
        self._set_limit(bound, value, fit=True)

    def _set_limit(self, bound: _Bound, value: float, *, fit: bool) -> None:
        signal = self._active_signal()
        lower, upper = self._ranges[signal]
        candidate = (value, upper) if bound == 0 else (lower, value)
        if (
            not math.isfinite(value)
            or abs(value) > _MAX_CUT
            or candidate[0] > candidate[1]
        ):
            self._show_limits()
            return
        self._ranges[signal] = candidate
        self._show_limits(fit=fit)
        self._redraw()

    def _press(self, event: MouseEvent) -> None:
        limits = self._ranges.get(self._active_signal())
        if (
            event.button != MouseButton.LEFT
            or event.inaxes is not self._axes
            or limits is None
        ):
            return
        transform = self._axes.get_xaxis_transform()
        x_lower, x_upper = (transform.transform((x, 0))[0] for x in limits)
        d_lower, d_upper = abs(event.x - x_lower), abs(event.x - x_upper)
        if min(d_lower, d_upper) <= 12:
            if x_lower == x_upper:
                self._drag = 0 if event.x < x_lower else 1
            else:
                self._drag = 0 if d_lower < d_upper else 1

    def _move(self, event: MouseEvent) -> None:
        if self._drag is None or event.inaxes is not self._axes or event.xdata is None:
            return
        lower, upper = self._ranges[self._active_signal()]
        value = min(event.xdata, upper) if self._drag == 0 else max(event.xdata, lower)
        # Leave the histogram viewport fixed while converting pointer pixels to values.
        self._set_limit(self._drag, value, fit=False)

    def _release(self, event: MouseEvent) -> None:
        if event.button == MouseButton.LEFT:
            self._move(event)
            self._drag = None
