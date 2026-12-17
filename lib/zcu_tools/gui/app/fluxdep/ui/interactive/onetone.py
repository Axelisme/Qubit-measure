"""One-tone Qt controls and disposable presentation of an app-owned Session."""

from __future__ import annotations

import logging
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray
from qtpy import QtCore, QtWidgets

from zcu_tools.analysis.fluxdep.models import NativePoints
from zcu_tools.analysis.fluxdep.onetone import (
    OneTonePickState,
    analyze_onetone_pick,
    pick_onetone_state,
)
from zcu_tools.gui.app.fluxdep.interactive import OneTonePickContext
from zcu_tools.gui.expected_error import FailedPreconditionError, InvalidInputError
from zcu_tools.gui.widgets.selectable_text import make_label_selectable
from zcu_tools.plotting.fluxdep.onetone import OneTonePickPlot

from .base import InteractiveMplWidget, picker_object_name

logger = logging.getLogger(__name__)


class OneToneWidget(InteractiveMplWidget):
    """Present the published threshold and peaks with Undo and Redo."""

    def __init__(
        self, context: OneTonePickContext, *, saved_points: NativePoints | None = None
    ) -> None:
        """Attach an open context without taking domain ownership.

        Teardown detaches only presentation. The owner
        handles publication on commit and retires input when the spectrum is removed.
        saved_points supplies the actual published device/GHz points until a
        new threshold is committed. Closed input raises FailedPreconditionError.
        """
        context.session.ensure_input_open()
        super().__init__()
        self.canvas.setObjectName(picker_object_name("spectrum"))
        self._context = context
        self._saved_points = saved_points
        self._detached = False
        self._plot = OneTonePickPlot(self.figure, context.plugin.inputs)
        self._redraw_timer = QtCore.QTimer(self)
        self._redraw_timer.setSingleShot(True)
        self._redraw_timer.setInterval(50)
        self._redraw_timer.timeout.connect(self.redraw)
        self._threshold_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self._threshold_slider.setRange(0, 10_000)
        self.bind_commit_slider(
            self._threshold_slider,
            preview=self._preview_threshold,
            commit=lambda value: self._execute(
                lambda: context.plugin.set_threshold.execute(
                    context.session, value / 100
                )
            ),
        )
        self.add_labelled("Threshold", "threshold", self._threshold_slider)
        self._undo = QtWidgets.QPushButton("Undo")
        self._undo.setObjectName(picker_object_name("undo"))
        self._undo.clicked.connect(lambda: self._execute(context.session.undo))
        self.controls_layout.addWidget(self._undo)
        self._redo = QtWidgets.QPushButton("Redo")
        self._redo.setObjectName(picker_object_name("redo"))
        self._scope.connect(
            self._redo.clicked, lambda: self._execute(context.session.redo)
        )
        self.controls_layout.addWidget(self._redo)
        self._info = QtWidgets.QLabel()
        make_label_selectable(self._info)
        self._info.setObjectName(picker_object_name("status"))
        self._info.setWordWrap(True)
        self.controls_layout.addWidget(self._info)
        self._committed = context.session.snapshot()
        self._unsubscribe = context.session.subscribe(self._show_committed)
        self._show_committed()

    def _input_open(self) -> bool:
        if self._detached:
            return False
        try:
            self._context.session.ensure_input_open()
        except FailedPreconditionError:
            self._present_committed()
            for control in (self._threshold_slider, self._undo, self._redo):
                control.setEnabled(False)
            return False
        return True

    def _execute(self, operation: Callable[[], object]) -> None:
        if not self._input_open():
            return
        try:
            operation()
        except (InvalidInputError, FailedPreconditionError) as exc:
            self._show_committed()
            self._info.setText(str(exc))
        except Exception as exc:
            # Isolate Qt callback failures while preserving a visible error.
            logger.exception("one-tone control failed")
            self._show_committed()
            self._info.setText(str(exc))

    def _show_committed(self) -> None:
        if self._input_open():
            state = self._context.session.snapshot()
            if state != self._committed:
                self._saved_points = None
            self._committed = state
            self._present_committed()
            self._undo.setEnabled(self._context.session.can_undo())
            self._redo.setEnabled(self._context.session.can_redo())

    def _present_committed(self) -> None:
        with QtCore.QSignalBlocker(self._threshold_slider):
            visible = min(
                self._committed.threshold, self._threshold_slider.maximum() / 100
            )
            self._threshold_slider.setValue(round(visible * 100))
        self._show_state(self._committed)

    def _preview_threshold(self, value: int) -> None:
        if not self._input_open():
            return
        state = self._committed
        if value != self._threshold_slider.value():
            state = pick_onetone_state(self._context.plugin.inputs, value / 100)
        self._show_state(state)

    def _show_state(self, state: OneTonePickState) -> None:
        published = self._saved_points if state == self._committed else None
        self._plot.show_state(state, saved_points=published)
        self._info.setText(
            f"Threshold: {state.threshold:g}, points: {len(state.peak_indices)}"
        )
        if not self._redraw_timer.isActive():
            self._redraw_timer.start()

    def get_result(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return committed native device/GHz points, including an empty result."""
        if self._saved_points is not None:
            return self._saved_points["dev_values"].copy(), self._saved_points[
                "freqs"
            ].copy()
        result = analyze_onetone_pick(
            self._context.plugin.inputs, self._context.session.snapshot()
        )
        return result.dev_values, result.freqs

    def teardown(self) -> None:
        """Idempotently stop redraw and detach controls without closing input."""
        if self._detached:
            return
        self._detached = True
        self._scope.close()
        self._redraw_timer.stop()
        self._unsubscribe()
        for control in (self._threshold_slider, self._undo, self._redo):
            control.setEnabled(False)
