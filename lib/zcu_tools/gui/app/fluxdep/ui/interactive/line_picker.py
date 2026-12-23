"""Session-backed fluxdep line picking, with disposable pointer preview."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import replace

from matplotlib.backend_bases import MouseButton, MouseEvent
from qtpy import QtCore, QtGui, QtWidgets

from zcu_tools.analysis.fluxdep import ALIGN_SIGNAL_LABELS, TwoLinePicker
from zcu_tools.analysis.fluxdep.line_state import FluxLineRole, move_line
from zcu_tools.gui.app.fluxdep.interactive import LinePickContext
from zcu_tools.gui.app.fluxdep.ui.interactive.base import (
    InteractiveMplWidget,
    picker_object_name,
)
from zcu_tools.gui.expected_error import FailedPreconditionError, InvalidInputError
from zcu_tools.gui.widgets.flux_pick_fields import FluxPickFields
from zcu_tools.gui.widgets.selectable_text import make_label_selectable
from zcu_tools.plotting.fluxdep.pick import configure_flux_pick_axes

__all__ = ["LinePickerWidget"]
logger = logging.getLogger(__name__)


class LinePickerWidget(InteractiveMplWidget):
    """Present one owner's live context, without owning committed line state.

    Controls use the plugin's actions and session history; commits publish.
    Invalid moves restore the snapshot and display their error without committing.
    """

    def __init__(
        self,
        context: LinePickContext,
        *,
        onetone: bool,
    ) -> None:
        """Attach to an open context and capture its immutable rendering inputs.

        onetone is True for a OneTone spectrum: its background is drawn like
        the OneTone sample picker (dip depth, dark on white); a TwoTone
        background is the alignment projection.
        Closing the context rejects input. Teardown detaches only presentation;
        the owner may mount another view of the same session.
        """
        context.session.ensure_input_open()
        super().__init__(controls_width=260)
        self._context = context
        self._detached = False
        self._page_active = True
        self._refresh_on_resume = False
        inputs = context.plugin.inputs
        state = context.session.snapshot()
        self._picker = TwoLinePicker(
            self.figure,
            inputs.signals,
            inputs.dev_values,
            inputs.freqs,
            flux_half=state.flux_half,
            flux_int=state.flux_int,
            force_magnitude=state.magnitude_only,
            align_signal=state.align_signal,
            onetone=onetone,
        )
        configure_flux_pick_axes(self.figure)
        self._sources = QtWidgets.QComboBox()
        self._selected_source: str | None = None
        self.add_labelled("Alignment source:", "alignment_source", self._sources)
        self.show_alignment_sources({}, None)
        self._flux_jump = QtWidgets.QCheckBox("Flux jump before this spectrum")
        self._flux_jump.setObjectName(picker_object_name("flux_jump"))
        self._flux_jump.setEnabled(False)
        self.controls_layout.addWidget(self._flux_jump)
        self._line_values = FluxPickFields(
            self._scope, "fluxdep.picker", self._move_value, self._refresh_controls
        )
        self.controls_layout.addWidget(self._line_values)
        self._conjugate = QtWidgets.QCheckBox("Conjugate Line")
        self._conjugate.setObjectName(picker_object_name("conjugate"))
        self._conjugate.toggled.connect(
            lambda enabled: self._execute(
                lambda: context.plugin.actions.conjugate.execute(
                    context.session, enabled
                )
            )
        )
        self.controls_layout.addWidget(self._conjugate)
        self._magnitude = QtWidgets.QCheckBox("Magnitude only")
        self._magnitude.setObjectName(picker_object_name("magnitude_only"))
        self._scope.connect(
            self._magnitude.toggled,
            lambda enabled: self._set_magnitude(enabled=enabled),
        )
        self.controls_layout.addWidget(self._magnitude)
        self._magnitude.setVisible(not onetone)
        self._swap = self._add_button("Swap Lines", "swap", self._swap_lines)
        self._align_signal = QtWidgets.QComboBox()
        for signal, label in ALIGN_SIGNAL_LABELS.items():
            self._align_signal.addItem(label, userData=signal)
        self._align_signal.setToolTip(
            "What Auto Align and the mirror loss compare. Magnitude ignores phase "
            "drift during the scan. The spectrum above does not change."
        )
        self.add_labelled("Align on:", "align_signal", self._align_signal)
        self._scope.connect(self._align_signal.activated, self._set_align_signal)
        self._align = self._add_button(
            "Auto Align",
            "auto_align",
            lambda: context.plugin.start_alignment(context.session),
        )
        self._undo = self._add_button(
            "Undo", "undo", lambda: self._restore_lines(context.session.undo)
        )
        self._redo = self._add_button(
            "Redo", "redo", lambda: self._restore_lines(context.session.redo)
        )
        self._info = QtWidgets.QLabel()
        make_label_selectable(self._info)
        self._info.setObjectName(picker_object_name("status"))
        self._info.setWordWrap(True)
        self.controls_layout.addWidget(self._info)
        self._scope.add_cleanup(
            context.session.subscribe(self._scope.callback(self._show_committed))
        )
        self._scope.add_cleanup(
            context.plugin.subscribe_alignment(
                self._scope.callback(lambda _busy, _error: self._refresh_controls())
            )
        )
        self.canvas.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        self.canvas.installEventFilter(self)
        self.installEventFilter(self)
        self._show_committed()

    def bind_alignment_source(self, select: Callable[[str | None], None]) -> None:
        """Bind the view once to the owner's source-selection command.

        The command receives the chosen spectrum identity or None. If it fails,
        the displayed source stays at its published value and status shows why.
        """

        def choose(index: int) -> None:
            source = self._sources.itemData(index)
            self._sources.setCurrentIndex(self._sources.findData(self._selected_source))
            self._execute(lambda: select(source))

        self._scope.connect(self._sources.activated, choose)

    def show_alignment_sources(
        self, candidates: Mapping[str, str], selected: str | None
    ) -> None:
        """Show eligible names and captions in caller order, plus None.

        selected is the published source, or None for independent alignment.
        Refreshing the list never dispatches a selection command.
        """
        self._selected_source = selected
        with QtCore.QSignalBlocker(self._sources):
            self._sources.clear()
            self._sources.addItem("None", userData=None)
            for name, caption in candidates.items():
                self._sources.addItem(caption, userData=name)
                self._sources.setItemData(
                    self._sources.count() - 1, name, QtCore.Qt.ItemDataRole.ToolTipRole
                )
            self._sources.setCurrentIndex(self._sources.findData(selected))

    def bind_flux_jump(self, change: Callable[[bool], None]) -> None:
        """Send user clicks to the owner's jump-marker command, outside line Undo."""
        self._scope.connect(self._flux_jump.clicked, change)

    def show_flux_jump(self, *, checked: bool, has_predecessor: bool) -> None:
        """Show the saved marker without sending a command.

        If there is no predecessor in the current order, show the value but disable editing.
        """
        self._flux_jump.setChecked(checked)
        self._flux_jump.setEnabled(has_predecessor)
        self._flux_jump.setToolTip(
            "" if has_predecessor else "The first spectrum has no preceding spectrum."
        )

    def _add_button(
        self, label: str, action: str, operation: Callable[[], object]
    ) -> QtWidgets.QPushButton:
        button = QtWidgets.QPushButton(label)
        button.setObjectName(picker_object_name(action))
        self._scope.connect(button.clicked, lambda: self._execute(operation))
        self.controls_layout.addWidget(button)
        return button

    def _input_open(self) -> bool:
        if self._detached:
            return False
        try:
            self._context.session.ensure_input_open()
        except FailedPreconditionError:
            for control in (
                self._sources,
                self._line_values,
                self._conjugate,
                self._swap,
                self._align_signal,
                self._align,
                self._undo,
                self._redo,
                self._magnitude,
            ):
                control.setEnabled(False)
            return False
        return True

    def _execute(self, operation: Callable[[], object]) -> None:
        if not self._input_open():
            return
        self.cancel_preview()
        try:
            operation()
        except (InvalidInputError, FailedPreconditionError) as exc:
            self._show_committed()
            self._info.setText(str(exc))
        except Exception as exc:
            # Qt input callbacks isolate failures rather than aborting the GUI loop.
            logger.exception("line-picker control failed")
            self._show_committed()
            self._info.setText(str(exc))

    def _set_magnitude(self, *, enabled: bool) -> None:
        self._execute(
            lambda: self._context.session.commit(
                lambda state: replace(state, magnitude_only=enabled), record_undo=False
            )
        )

    def _set_align_signal(self, index: int) -> None:
        signal = self._align_signal.itemData(index)
        self._execute(
            lambda: self._context.session.commit(
                lambda state: replace(state, align_signal=signal), record_undo=False
            )
        )

    def _restore_lines(self, restore: Callable[[], object]) -> None:
        session = self._context.session
        before = session.snapshot()
        restore()
        restored = session.snapshot()
        # Replaying a line edit must not change the current display or alignment choice.
        kept = replace(
            restored,
            magnitude_only=before.magnitude_only,
            align_signal=before.align_signal,
        )
        if kept != restored:
            session.commit(lambda _state: kept, record_undo=False)

    def _refresh_controls(self) -> None:
        if not self._input_open():
            return
        self._undo.setEnabled(self._context.session.can_undo())
        self._redo.setEnabled(self._context.session.can_redo())
        self._align.setEnabled(not self._context.plugin.alignment_busy)
        error = self._context.plugin.info()["alignment_error"]
        self._info.setText(
            self._line_values.rejection_message
            or (error if error is not None else self._picker.info_text())
        )

    def _move_value(self, role: FluxLineRole, position: float) -> None:
        context = self._context
        context.plugin.execute_command(
            context.session, "move_line", {"role": role, "position": position}
        )

    def _show_committed(self) -> None:
        if self._detached:
            return
        if not self._page_active:
            self._refresh_on_resume = True
            return
        self._refresh_on_resume = False
        state = self._context.session.snapshot()
        self._picker.show_state(state)
        self._line_values.show_committed(state.flux_half, state.flux_int)
        self._conjugate.blockSignals(True)
        self._conjugate.setChecked(state.conjugate)
        self._conjugate.blockSignals(False)
        with QtCore.QSignalBlocker(self._magnitude):
            self._magnitude.setChecked(state.magnitude_only)
        self._align_signal.setCurrentIndex(
            self._align_signal.findData(state.align_signal)
        )
        self._refresh_controls()
        self.redraw()

    def on_press(self, event: MouseEvent) -> None:
        """Select a line on the main spectrum axes; do not commit."""
        if (
            self._input_open()
            and event.button == MouseButton.LEFT
            and self._picker.is_main_axes(event.inaxes)
        ):
            self._picker.on_press(event.xdata)

    def on_move(self, event: MouseEvent) -> None:
        """Preview a valid device position while a line is selected."""
        if not self._input_open() or not self._picker.is_main_axes(event.inaxes):
            return
        try:
            self._picker.on_move(event.xdata)
        except ValueError as exc:
            self.cancel_preview()
            self._info.setText(str(exc))
        else:
            self._line_values.show_preview(*self._picker.positions())
            self._refresh_controls()
            self.redraw()

    def on_release(self, event: MouseEvent) -> None:
        """Push the released line away from its neighbor and commit the pair."""
        if not self._input_open():
            return
        role = self._picker.selected_role
        if (
            not self._picker.is_main_axes(event.inaxes)
            or event.xdata is None
            or event.ydata is None
            or event.button != MouseButton.LEFT
        ):
            self.cancel_preview()
            return
        if role is not None:
            position = float(event.xdata)
            self._execute(lambda: self._place_line(role, position))

    def _place_line(self, role: FluxLineRole, position: float) -> None:
        context = self._context
        try:
            candidate = move_line(
                context.session.snapshot(),
                role,
                position,
                min_distance=context.plugin.inputs.min_distance,
            )
        except ValueError as exc:
            raise InvalidInputError(str(exc)) from exc
        context.plugin.actions.set_lines.execute(
            context.session, (candidate.flux_half, candidate.flux_int)
        )

    def _swap_lines(self) -> None:
        context = self._context
        context.plugin.execute_command(context.session, "swap_lines", {})

    def get_result(self) -> tuple[float, float]:
        """Read committed half/integer device positions, not pointer preview."""
        state = self._context.session.snapshot()
        return state.flux_half, state.flux_int

    def cancel_preview(self) -> None:
        """Restore the latest snapshot on focus loss, hide or Escape."""
        self._show_committed()

    def set_page_active(self, *, active: bool) -> None:
        """Defer loss-plot updates while hidden and show the latest lines on return."""
        if self._page_active and not active and self._picker.selected_role is not None:
            self.cancel_preview()
        self._page_active = active
        if active and self._refresh_on_resume:
            self._show_committed()

    def teardown(self) -> None:
        """Idempotently detach subscriptions and controls, leaving context open."""
        if self._detached:
            return
        self.cancel_preview()
        self._scope.close()
        self._detached = True
        self.canvas.removeEventFilter(self)
        self.removeEventFilter(self)
        for control in (
            self._sources,
            self._flux_jump,
            self._line_values,
            self._conjugate,
            self._swap,
            self._align_signal,
            self._align,
            self._undo,
            self._redo,
            self._magnitude,
        ):
            control.setEnabled(False)

    def eventFilter(self, a0: QtCore.QObject | None, a1: QtCore.QEvent | None) -> bool:
        """Discard presentation-only gestures on focus loss, hide or Escape."""
        if a1 is not None:
            if a1.type() in (QtCore.QEvent.Type.FocusOut, QtCore.QEvent.Type.Hide):
                # A page switch must not repaint the retained canvas without a gesture.
                if self._picker.selected_role is not None:
                    self.cancel_preview()
            elif (
                isinstance(a1, QtGui.QKeyEvent) and a1.key() == QtCore.Qt.Key.Key_Escape
            ):
                self.cancel_preview()
                return True
        return super().eventFilter(a0, a1)
