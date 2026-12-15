"""Measure-only Qt frontend: click-follow preview and click-to-place commit."""

from __future__ import annotations

import logging
from collections.abc import Callable
from math import isfinite
from typing import cast

from matplotlib.backend_bases import MouseButton, MouseEvent
from matplotlib.figure import Figure
from qtpy.QtCore import QEvent, QObject, Qt
from qtpy.QtGui import QHideEvent, QKeyEvent
from qtpy.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from zcu_tools.analysis.fluxdep.line_picker import TwoLinePicker
from zcu_tools.analysis.fluxdep.line_state import FluxLineRole, FluxPickState, move_line
from zcu_tools.gui.app.measure.core import FluxPickResult
from zcu_tools.gui.app.measure.flux_pick_plugin import FluxPickPlugin
from zcu_tools.gui.app.measure.ui.figure_tile import FigureTileCanvas
from zcu_tools.gui.app.measure.ui.interactive_frontend import (
    InteractiveFrontend,
    InteractiveFrontendEnv,
)
from zcu_tools.gui.expected_error import FailedPreconditionError, InvalidInputError
from zcu_tools.gui.interactive import PluginDefinition, Session
from zcu_tools.gui.widgets.flux_pick_fields import FluxPickFields
from zcu_tools.gui.widgets.selectable_text import make_label_selectable
from zcu_tools.plotting.plots import Plots

logger = logging.getLogger(__name__)


class FluxPickFrontend[R: FluxPickResult](InteractiveFrontend):
    """Render committed picker state with disposable click-follow line previews.

    plugin supplies spectrum/actions; session is an open owner-loop Session;
    env supplies frontend services. request_finish/request_cancel ask the owning
    analysis service to settle, returning terminal success. parent is the Qt
    widget parent. Construction subscribes to session/alignment and creates a
    Qt canvas; use on the Qt owner thread and call teardown on retirement.
    Preview artists never supply terminal analysis data."""

    def __init__(
        self,
        plugin: FluxPickPlugin[R],
        session: Session[FluxPickState],
        env: InteractiveFrontendEnv,
        request_finish: Callable[[], bool],
        request_cancel: Callable[[], bool],
        *,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._plugin = plugin
        self._session = session
        self._env = env
        self._request_finish = request_finish
        self._request_cancel = request_cancel
        self._figure = Figure()
        self._canvas = FigureTileCanvas(self._figure)
        self._canvas.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        state = session.snapshot()
        inputs = plugin.inputs
        self._picker = TwoLinePicker(
            self._figure,
            inputs.signals,
            inputs.dev_values,
            inputs.freqs,
            flux_half=state.flux_half,
            flux_int=state.flux_int,
            force_magnitude=state.magnitude_only,
        )
        self._picker.show_state(state)
        self._committed = state
        self._preview_active = False
        self._read_only = False
        self._alignment_busy = False

        root = QHBoxLayout(self)
        root.addWidget(self._canvas, stretch=1)
        root.addWidget(self._build_controls(state))
        self._connect_interaction()
        self._scope.add_cleanup(
            session.subscribe(self._scope.callback(self._on_committed))
        )
        self._scope.add_cleanup(
            plugin.subscribe_alignment(self._scope.callback(self._on_alignment))
        )
        self._scope.add_cleanup(self._retire_controls)
        self._canvas.draw_idle()

    def _build_controls(self, state: FluxPickState) -> QWidget:
        controls = QWidget(self)
        buttons = QVBoxLayout(controls)
        controls.setMinimumWidth(200)
        controls.setSizePolicy(
            QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred
        )
        hint = QLabel(
            "Left-click near a line to select it. Move to preview, then click "
            "to place it. Press Esc to cancel the preview."
        )
        hint.setWordWrap(True)
        buttons.addWidget(hint)
        self._line_values = FluxPickFields(
            self._scope, "measure.flux_pick", self._move_value, self._refresh_status
        )
        self._line_values.show_committed(state.flux_half, state.flux_int)
        buttons.addWidget(self._line_values)
        self._info = QLabel(self._picker.info_text())
        self._info.setObjectName("measure.flux_pick.status")
        make_label_selectable(self._info)
        self._info.setWordWrap(True)
        self._conjugate = QCheckBox("Conjugate Line")
        self._conjugate.setChecked(state.conjugate)
        self._scope.connect(self._conjugate.toggled, self._set_conjugate)
        self._align = QPushButton("Auto Align")
        self._scope.connect(self._align.clicked, self._auto_align)
        self._swap = QPushButton("Swap Lines")
        self._scope.connect(self._swap.clicked, self._swap_lines)
        self._done = QPushButton("Done")
        self._scope.connect(self._done.clicked, self._finish)
        self._cancel = QPushButton("Cancel")
        self._scope.connect(self._cancel.clicked, self._cancel_analysis)
        for widget in (self._conjugate, self._align, self._swap, self._info):
            buttons.addWidget(widget)
        buttons.addStretch(1)
        buttons.addWidget(self._done)
        buttons.addWidget(self._cancel)
        return controls

    def _connect_interaction(self) -> None:
        self._scope.install_event_filter(self._canvas, self._on_canvas_event)
        press = self._canvas.mpl_connect(
            "button_press_event", self._scope.callback(self._on_press)
        )
        self._scope.add_cleanup(lambda: self._canvas.mpl_disconnect(press))
        move = self._canvas.mpl_connect(
            "motion_notify_event", self._scope.callback(self._on_move)
        )
        self._scope.add_cleanup(lambda: self._canvas.mpl_disconnect(move))

    def set_read_only(self, *, read_only: bool) -> None:
        """Set command/pointer editing permission without blocking figure viewing.

        read_only=True discards preview and disables commands; False re-enables
        only non-retired controls, retaining alignment's busy gate."""
        self._read_only = read_only
        if read_only:
            self.cancel_preview()
        for widget in (
            self._line_values,
            self._conjugate,
            self._swap,
            self._done,
            self._cancel,
        ):
            widget.setEnabled(not read_only and not self._scope.closed)
        self._align.setEnabled(
            not read_only and not self._scope.closed and not self._alignment_busy
        )

    @property
    def figure(self) -> Figure:
        """Return the borrowed preview Figure, not the terminal result figure."""
        return self._figure

    @property
    def preview_active(self) -> bool:
        """Report an uncommitted pointer preview on a non-retired frontend."""
        return self._preview_active and not self._scope.closed

    def _refresh_status(self) -> None:
        self._info.setText(
            self._line_values.rejection_message or self._picker.info_text()
        )

    def _repaint(self) -> None:
        self._refresh_status()
        self._canvas.draw_idle()

    def _move_value(self, role: FluxLineRole, position: float) -> None:
        self._plugin.execute_command(
            self._session, "move_line", {"role": role, "position": position}
        )

    def _show_committed(self, state: FluxPickState) -> None:
        self._picker.show_state(state)
        self._line_values.show_committed(state.flux_half, state.flux_int)
        self._committed = state
        self._preview_active = False
        self._conjugate.blockSignals(True)
        self._conjugate.setChecked(state.conjugate)
        self._conjugate.blockSignals(False)
        self._repaint()

    def _on_committed(self) -> None:
        if not self._scope.closed:
            self._show_committed(self._session.snapshot())

    def cancel_preview(self) -> None:
        """Restore latest committed session state; do nothing after teardown."""
        if not self._scope.closed:
            self._show_committed(self._session.snapshot())

    def _on_press(self, event: MouseEvent) -> None:
        if self._read_only or self._scope.closed or event.button != MouseButton.LEFT:
            return
        role = self._picker.selected_role
        if role is None:
            if self._picker.is_main_axes(event.inaxes):
                self._picker.on_press(event.xdata)
                if self._picker.selected_role is not None:
                    self._canvas.setFocus(Qt.FocusReason.MouseFocusReason)
            return
        x = event.xdata
        if (
            not self._picker.is_main_axes(event.inaxes)
            or x is None
            or event.ydata is None
            or not isfinite(x)
        ):
            self.cancel_preview()
            return
        # Recalculate against the latest committed snapshot; preview artists
        # never supply the replacement state.
        try:
            candidate = move_line(
                self._session.snapshot(),
                role,
                x,
                min_distance=self._plugin.inputs.min_distance,
            )
            committed = self._plugin.actions.set_lines.execute(
                self._session, (candidate.flux_half, candidate.flux_int)
            )
        except (InvalidInputError, ValueError) as exc:
            self.cancel_preview()
            self._info.setText(str(exc))
            return
        position = committed.flux_half if role == "half" else committed.flux_int
        self._picker.show_loss(role, position, event.ydata)
        self._repaint()

    def _on_move(self, event: MouseEvent) -> None:
        if (
            self._read_only
            or self._scope.closed
            or not self._picker.is_main_axes(event.inaxes)
        ):
            return
        x = event.xdata
        role = self._picker.selected_role
        if role is not None and x is not None and isfinite(x):
            try:
                self._picker.on_move(x)
            except ValueError:
                return
            self._preview_active = True
            self._line_values.show_preview(*self._picker.positions())
            self._repaint()

    # tolerated: Qt toggled(bool) delivers the checked state positionally.
    def _set_conjugate(self, enabled: bool) -> None:  # noqa: FBT001
        if not self._read_only and not self._scope.closed:
            self._plugin.actions.conjugate.execute(self._session, enabled)

    def _swap_lines(self) -> None:
        if self._read_only or self._scope.closed:
            return
        state = self._session.snapshot()
        try:
            self._plugin.actions.set_lines.execute(
                self._session, (state.flux_int, state.flux_half)
            )
        except InvalidInputError as exc:
            self.cancel_preview()
            self._info.setText(str(exc))

    # tolerated: Shared alignment subscriptions deliver positional busy/error values.
    def _on_alignment(self, busy: bool, error: str | None) -> None:  # noqa: FBT001
        if self._scope.closed:
            return
        self._alignment_busy = busy
        self._align.setEnabled(not self._read_only and not busy)
        if error is not None:
            self._info.setText(error)

    def _auto_align(self) -> None:
        if self._read_only or self._scope.closed:
            return
        try:
            self._plugin.start_alignment(self._session)
        except FailedPreconditionError as exc:
            self._info.setText(str(exc))
        except Exception as exc:
            logger.exception("Auto Align submission failed")
            self._info.setText(str(exc))

    def _finish(self) -> None:
        if self._read_only or self._scope.closed:
            return
        self.cancel_preview()
        try:
            terminal = self._request_finish()
        except FailedPreconditionError as exc:
            self._info.setText(str(exc))
            return
        if terminal:
            self.teardown()

    def _cancel_analysis(self) -> None:
        if not self._read_only and not self._scope.closed:
            self.cancel_preview()
            self._request_cancel()
            self.teardown()

    def _retire_controls(self) -> None:
        self._picker.show_state(self._committed)
        self._line_values.show_committed(*self._picker.positions())
        for widget in (
            self._line_values,
            self._conjugate,
            self._align,
            self._swap,
            self._done,
            self._cancel,
        ):
            widget.setEnabled(False)

    def _on_canvas_event(self, a0: QObject | None, a1: QEvent | None) -> bool:
        """Discard preview on canvas focus loss/Esc; leave other Qt events unconsumed.

        a0 is the watched object and a1 the Qt event, either may be None. Returns
        True only when Escape is consumed. Must run on the Qt owner thread."""
        if a0 is self._canvas and a1 is not None:
            if a1.type() == QEvent.Type.FocusOut:
                self.cancel_preview()
            elif a1.type() == QEvent.Type.KeyPress:
                # tolerated(cast): Qt sends QKeyEvent for KeyPress, but the stubs
                # cannot narrow QEvent by type() while preserving the override signature.
                key_event = cast(QKeyEvent, a1)
                if key_event.key() == Qt.Key.Key_Escape:
                    self.cancel_preview()
                    return True
        return False

    def hideEvent(self, a0: QHideEvent | None) -> None:
        """Discard local preview and forward the optional Qt hide event to QWidget."""
        self.cancel_preview()
        super().hideEvent(a0)


def make_flux_pick_frontend[R: FluxPickResult](
    plugin: PluginDefinition[FluxPickState, R],
    session: Session[FluxPickState],
    env: InteractiveFrontendEnv,
    request_finish: Callable[[], bool],
    request_cancel: Callable[[], bool],
    *,
    plots: Plots,
) -> InteractiveFrontend:
    """Build the measure frontend for a FluxPickPlugin and its open session.

    env supplies frontend services; request_finish/request_cancel settle the
    owning analysis operation. plots is that operation's terminal figure owner,
    not the preview owner. A different plugin raises TypeError. Returns the Qt
    frontend, whose caller owns teardown; this does not open/close the session."""
    if not isinstance(plugin, FluxPickPlugin):
        raise TypeError("flux-pick adapter requires a FluxPickPlugin")
    # The preview is disposable; the plugin writes final figures into these plots.
    del plots
    return FluxPickFrontend(
        plugin,
        session,
        env,
        request_finish,
        request_cancel,
    )
