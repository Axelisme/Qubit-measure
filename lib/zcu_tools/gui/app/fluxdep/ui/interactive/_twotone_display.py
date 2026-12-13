"""Presentation-only controls for the J3 spectrum."""

from __future__ import annotations

import math
from collections.abc import Callable
from enum import IntEnum
from functools import partial
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from qtpy import QtWidgets

from zcu_tools.analysis.fluxdep.twotone_detect import (
    SourceDetection,
    TwoToneDetection,
    TwoToneInputs,
)
from zcu_tools.gui.lifetime import LifetimeScope
from zcu_tools.plotting.fluxdep.palette import (
    TWOTONE_SOURCE1_COLOR,
    TWOTONE_SOURCE2_COLOR,
)
from zcu_tools.plotting.fluxdep.twotone import (
    TwoToneBackground,
    TwoTonePickDisplay,
    default_background_range,
    twotone_background,
)

from ._twotone_histogram import GrayBound, TwoToneHistogram
from .base import picker_object_name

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

    Place this widget in Display. Place `signal_background` and
    `signal_histogram` in Signal, and `source1_histogram` and `source2_histogram`
    in their source tabs. Place `erased_area` and `origin` in the footer.
    All share the same per-background gray ranges.
    """

    def __init__(
        self,
        scope: LifetimeScope,
        inputs: TwoToneInputs,
        redraw: Callable[[], None],
        edit_threshold: Callable[[Literal[1, 2], float], None],
    ) -> None:
        """Use inputs as the spectrum and redraw on presentation changes.

        A source threshold release calls edit_threshold with source number
        and noise-unit value; the caller owns detector edits and Undo.
        """
        super().__init__()
        self._inputs = inputs
        self._redraw = redraw
        self._signal: TwoToneBackground = "z"
        self._detection: TwoToneDetection | None = None
        self._ranges: dict[TwoToneBackground, _Range] = {}
        self._reset_on_detection: set[Literal["z", "S"]] = set()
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
        self.signal_histogram = TwoToneHistogram(
            scope, "signal_histogram", self._change_current_limit
        )
        self.source1_histogram = TwoToneHistogram(
            scope,
            "source1_histogram",
            partial(self._set_limit, "z"),
            partial(edit_threshold, 1),
            threshold_color=TWOTONE_SOURCE1_COLOR,
        )
        self.source2_histogram = TwoToneHistogram(
            scope,
            "source2_histogram",
            partial(self._set_limit, "S"),
            partial(edit_threshold, 2),
            threshold_color=TWOTONE_SOURCE2_COLOR,
        )
        self._display_histogram = TwoToneHistogram(
            scope, "display_histogram", self._change_current_limit
        )
        layout.addWidget(self._display_histogram)
        self._show_background_histograms()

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
        self._show_background_histograms()
        self._redraw()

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
        """Show the latest distributions and source cutoffs; preserve existing gray ranges."""
        if detection is self._detection and not self._reset_on_detection:
            return
        self._detection = detection
        for signal in _BACKGROUND_LABELS:
            if signal not in self._ranges or signal in self._reset_on_detection:
                self._restore_range(signal, detection)
        self._reset_on_detection.clear()
        source_histograms: tuple[
            tuple[TwoToneHistogram, TwoToneBackground, SourceDetection], ...
        ] = (
            (self.source1_histogram, "z", detection.source1),
            (self.source2_histogram, "S", detection.source2),
        )
        for histogram, signal, source in source_histograms:
            histogram.set_distribution(
                self._background_values(signal),
                label=_label(signal),
                threshold=source.threshold,
                noise=source.noise_level,
            )
        self._show_background_histograms()

    def reset_source_range(
        self, signal: Literal["z", "S"], *, wait_for_detection: bool
    ) -> None:
        """Restore |z| or S gray limits without committing detector settings.

        When settings are pending (or the first detection is not available),
        apply the defaults on delivery unless the caller cancels the reset
        after a parameter change or the user edits that background's limits.
        """
        if wait_for_detection or self._detection is None:
            self._reset_on_detection.add(signal)
            return
        self._restore_range(signal, self._detection)
        self._show_limits()
        self._redraw()

    def cancel_pending_resets(self) -> None:
        """Drop deferred gray resets when their detector settings are superseded."""
        self._reset_on_detection.clear()

    def _restore_range(
        self, signal: TwoToneBackground, detection: TwoToneDetection
    ) -> None:
        self._ranges[signal] = default_background_range(self._inputs, detection, signal)

    def _show_background_histograms(self) -> None:
        values = self._background_values(self._signal)
        for histogram in (self.signal_histogram, self._display_histogram):
            histogram.set_distribution(values, label=_label(self._signal))
        self._show_limits()

    def _background_values(self, signal: TwoToneBackground) -> NDArray[np.float32]:
        detection = self._detection
        if detection is None:
            return np.empty(0, dtype=np.float32)
        return twotone_background(
            self._inputs, signal, signal=detection.signal, scan=detection.scan
        )

    def _show_limits(self) -> None:
        limits = self._ranges.get(self._signal)
        for field in self._fields:
            field.setEnabled(limits is not None)
        if limits is not None:
            for field, value in zip(self._fields, limits, strict=True):
                field.setText(f"{value:.9g}")
        self.signal_histogram.set_limits(limits)
        self._display_histogram.set_limits(limits)
        self.source1_histogram.set_limits(self._ranges.get("z"))
        self.source2_histogram.set_limits(self._ranges.get("S"))

    def _edit(self, bound: GrayBound) -> None:
        field = self._fields[bound]
        if not field.isModified():
            return
        try:
            value = float(field.text())
        except ValueError:
            self._show_limits()
            return
        self._change_current_limit(bound, value)

    def _change_current_limit(self, bound: GrayBound, value: float) -> None:
        self._set_limit(self._signal, bound, value)

    def _set_limit(
        self, signal: TwoToneBackground, bound: GrayBound, value: float
    ) -> None:
        lower, upper = self._ranges[signal]
        candidate = (value, upper) if bound == 0 else (lower, value)
        if (
            not math.isfinite(value)
            or abs(value) > _MAX_CUT
            or candidate[0] > candidate[1]
        ):
            self._show_limits()
            return
        if signal != "mag":
            self._reset_on_detection.discard(signal)
        self._ranges[signal] = candidate
        self._show_limits()
        self._redraw()


def _label(signal: TwoToneBackground) -> str:
    unit = "a.u." if signal == "mag" else "σ"
    return f"{_BACKGROUND_LABELS[signal]} ({unit})"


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
