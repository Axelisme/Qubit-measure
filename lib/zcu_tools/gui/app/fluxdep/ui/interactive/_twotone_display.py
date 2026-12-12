"""Presentation-only controls for the J3 spectrum."""

from __future__ import annotations

import math
from collections.abc import Callable
from enum import IntEnum
from functools import partial
from typing import Literal

import numpy as np
from matplotlib.backend_bases import MouseButton, MouseEvent
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from qtpy import QtWidgets

from zcu_tools.analysis.fluxdep.twotone_detect import TwoToneDetection, TwoToneInputs
from zcu_tools.gui.lifetime import LifetimeScope
from zcu_tools.plotting.fluxdep.twotone import (
    TwoToneBackground,
    TwoTonePickDisplay,
    default_background_range,
    twotone_background,
)

from .base import picker_object_name

_Bound = Literal[0, 1]
_Range = tuple[float, float]
_MAX_CUT = 1e6
_BACKGROUND_LABELS: dict[TwoToneBackground, str] = {"mag": "Mag", "z": "|z|", "S": "S"}


class DetectionTab(IntEnum):
    """Index of each tab in the Detection dock, in processing order."""

    SIGNAL = 0
    SOURCE1 = 1
    SOURCE2 = 2
    DISPLAY = 3


class TwoToneDisplayPanel(QtWidgets.QWidget):
    """Own view preferences and redraw without committing an Action.

    Place this widget in Display, `signal_background` in Signal, and
    `erased_area` and `origin` in the editor footer. All share the same state.
    """

    def __init__(
        self, scope: LifetimeScope, inputs: TwoToneInputs, redraw: Callable[[], None]
    ) -> None:
        """Use inputs as the spectrum and call redraw when presentation choices change."""
        super().__init__()
        self._inputs = inputs
        self._redraw = redraw
        self._signal: TwoToneBackground = "z"
        self._detection: TwoToneDetection | None = None
        self._ranges: dict[TwoToneBackground, _Range] = {}
        self._drag: _Bound | None = None
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._background_buttons: list[
            dict[TwoToneBackground, QtWidgets.QPushButton]
        ] = []
        self.signal_background = self._background_row(scope, "signal")
        layout.addWidget(self._background_row(scope, "display"))
        self._source1 = _toggle(
            scope, redraw, "S1 points", "show_source1", checked=True
        )
        self._source2 = _toggle(
            scope, redraw, "S2 points", "show_source2", checked=True
        )
        sources = QtWidgets.QHBoxLayout()
        sources.addWidget(QtWidgets.QLabel("Points"))
        sources.addWidget(self._source1)
        sources.addWidget(self._source2)
        sources.addStretch()
        layout.addLayout(sources)
        self.erased_area = _toggle(
            scope, redraw, "Erased area", "show_erased", checked=False
        )
        self.origin = _toggle(scope, redraw, "Origin", "show_origin", checked=True)
        layout.addLayout(self._gray_fields(scope))
        layout.addWidget(self._build_histogram(scope))
        self._show_limits()

    def _gray_fields(self, scope: LifetimeScope) -> QtWidgets.QHBoxLayout:
        gray = QtWidgets.QHBoxLayout()
        gray.addWidget(QtWidgets.QLabel("Gray"))
        self._fields = (QtWidgets.QLineEdit(), QtWidgets.QLineEdit())
        for bound, action, label in (
            (0, "gray_lower", "Gray lower"),
            (1, "gray_upper", "Gray upper"),
        ):
            field = self._fields[bound]
            field.setObjectName(picker_object_name(action))
            field.setAccessibleName(label)
            field.setToolTip(
                "Enter ordered limits from −1,000,000 to 1,000,000 in the histogram units."
            )
            field.setSizePolicy(
                QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed
            )
            if bound == 1:
                gray.addWidget(QtWidgets.QLabel("to"))
            gray.addWidget(field, 1)
            scope.connect(field.editingFinished, lambda bound=bound: self._edit(bound))
        return gray

    def _background_row(self, scope: LifetimeScope, page: str) -> QtWidgets.QWidget:
        row = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QtWidgets.QLabel("Background (V)"))
        group = QtWidgets.QButtonGroup(row)
        buttons: dict[TwoToneBackground, QtWidgets.QPushButton] = {}
        for signal, label in _BACKGROUND_LABELS.items():
            button = QtWidgets.QPushButton(label)
            button.setObjectName(
                picker_object_name(f"{page}_background_{signal.lower()}")
            )
            button.setCheckable(True)
            button.setChecked(signal == self._signal)
            button.setMaximumWidth(48)
            group.addButton(button)
            layout.addWidget(button)
            scope.connect(button.clicked, partial(self._set_background, signal))
            buttons[signal] = button
        layout.addStretch()
        self._background_buttons.append(buttons)
        return row

    def cycle_background(self) -> None:
        """Cycle the shared Signal/Display background in button order (Mag, |z|, S)."""
        signals = tuple(_BACKGROUND_LABELS)
        self._set_background(signals[(signals.index(self._signal) + 1) % len(signals)])

    def _set_background(self, signal: TwoToneBackground) -> None:
        self._signal = signal
        for buttons in self._background_buttons:
            buttons[signal].setChecked(True)
        self._show_distribution()
        self._redraw()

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

    def options(self, tab: DetectionTab, *, hide_points: bool) -> TwoTonePickDisplay:
        """Project this tab's background and source visibility without editing preferences.

        hide_points temporarily suppresses all point markers, regardless of tab.
        """
        signal: TwoToneBackground
        match tab:
            case DetectionTab.SIGNAL:
                signal, source1, source2 = self._signal, False, False
            case DetectionTab.SOURCE1:
                signal, source1, source2 = "z", True, False
            case DetectionTab.SOURCE2:
                signal, source1, source2 = "S", False, True
            case DetectionTab.DISPLAY:
                signal = self._signal
                source1, source2 = self._source1.isChecked(), self._source2.isChecked()
        return TwoTonePickDisplay(
            signal=signal,
            value_range=self._ranges.get(signal),
            show_source1=source1,
            show_source2=source2,
            show_points=not hide_points,
            show_origin=self.origin.isChecked(),
            show_erased=self.erased_area.isChecked(),
        )

    def project(self, detection: TwoToneDetection) -> None:
        """Refresh the histogram and reset |z| or S limits if their cutoffs change.

        Mag depends only on the raw spectrum and keeps its limits across detections.
        """
        previous = self._detection
        if detection is previous:
            return
        self._detection = detection
        if previous is None:
            self._ranges["mag"] = default_background_range(
                self._inputs, detection, "mag"
            )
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
                self._ranges[signal] = default_background_range(
                    self._inputs, detection, signal
                )
        self._show_distribution()

    def _show_distribution(self) -> None:
        self._drag = None
        unit = "a.u." if self._signal == "mag" else "σ"
        self._axes.set_xlabel(
            f"{_BACKGROUND_LABELS[self._signal]} ({unit})", fontsize=8
        )
        if self._detection is not None:
            values = twotone_background(self._inputs, self._detection, self._signal)
            finite = values[np.isfinite(values)]
            counts, edges = np.histogram(finite, bins=60)
            self._distribution.set_data(values=counts, edges=edges, baseline=0.8)
            self._axes.set_ylim(0.8, max(10.0, int(counts.max()) * 1.2))
            self._x_span = float(edges[0]), float(edges[-1])
        self._show_limits(fit=True)

    def _show_limits(self, *, fit: bool = False) -> None:
        limits = self._ranges.get(self._signal)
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
        signal = self._signal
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
        limits = self._ranges.get(self._signal)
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
        lower, upper = self._ranges[self._signal]
        value = min(event.xdata, upper) if self._drag == 0 else max(event.xdata, lower)
        # Leave the histogram viewport fixed while converting pointer pixels to values.
        self._set_limit(self._drag, value, fit=False)

    def _release(self, event: MouseEvent) -> None:
        if event.button == MouseButton.LEFT:
            self._move(event)
            self._drag = None


def _toggle(
    scope: LifetimeScope,
    redraw: Callable[[], None],
    text: str,
    action: str,
    *,
    checked: bool,
) -> QtWidgets.QCheckBox:
    control = QtWidgets.QCheckBox(text)
    control.setObjectName(picker_object_name(action))
    control.setChecked(checked)
    scope.connect(control.toggled, redraw)
    return control
