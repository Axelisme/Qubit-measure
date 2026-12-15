"""Qt numeric controls shared by the two flux-pick frontends."""

from __future__ import annotations

import logging
from collections.abc import Callable

from qtpy.QtWidgets import QFormLayout, QWidget

from zcu_tools.analysis.fluxdep.line_state import FluxLineRole
from zcu_tools.gui.expected_error import FailedPreconditionError, InvalidInputError
from zcu_tools.gui.lifetime import LifetimeScope

from .input_feedback import RejectionLineEdit

logger = logging.getLogger(__name__)


class FluxPickFields(QWidget):
    """Project line positions and send edited device values to the owning command."""

    def __init__(
        self,
        scope: LifetimeScope,
        name_prefix: str,
        move: Callable[[FluxLineRole, float], None],
        refresh_status: Callable[[], None],
    ) -> None:
        """Bind Enter until scope closes; call show_committed before accepting input.

        Fields use `<name_prefix>.half` and `.integer` as object names. `move`
        must project any changed positions via show_committed before returning,
        or raise InvalidInputError or FailedPreconditionError to reject the edit.
        `refresh_status` can read rejection_message after an Enter attempt.
        """
        super().__init__()
        self._scope = scope
        self._move = move
        self._refresh_status = refresh_status
        self._committed: tuple[float, float] | None = None
        self._shown: tuple[float, float] | None = None
        self._rejections: dict[FluxLineRole, str] = {}
        self._fields: dict[FluxLineRole, RejectionLineEdit] = {}
        form = QFormLayout(self)
        form.setContentsMargins(0, 0, 0, 0)
        labels: dict[FluxLineRole, str] = {"half": "Half:", "integer": "Integer:"}
        for role, label in labels.items():
            field = RejectionLineEdit(
                "Position in native device units. Press Enter to move the line."
            )
            field.setObjectName(f"{name_prefix}.{role}")
            field.setAccessibleName(label)
            form.addRow(label, field)
            self._fields[role] = field
            scope.connect(field.returnPressed, lambda role=role: self._submit(role))

    @property
    def rejection_message(self) -> str | None:
        """Return the most recent uncleared field rejection for the host status."""
        return next(reversed(self._rejections.values()), None)

    def show_committed(self, half: float, integer: float) -> None:
        """Restore committed device positions, clearing rejections on line changes.

        A redraw or a change to the other line keeps this field's unsubmitted text.
        Canceling a pointer preview restores the numeric projection without a write.
        """
        positions = (half, integer)
        changed = positions != self._committed
        for index, (role, field) in enumerate(self._fields.items()):
            value = positions[index]
            if changed and field.is_rejected:
                field.set_rejection(None)
                self._rejections.pop(role)
                field.setText(_format_value(value))
            elif not field.is_rejected and (
                self._shown is None
                or self._shown[index] != value
                or (self._committed is not None and self._committed[index] != value)
            ):
                field.setText(_format_value(value))
        self._committed = self._shown = positions

    def show_preview(self, half: float, integer: float) -> None:
        """Display moving device positions without committing or clearing errors."""
        positions = (half, integer)
        for index, field in enumerate(self._fields.values()):
            value = positions[index]
            if not field.is_rejected and (
                self._shown is None or self._shown[index] != value
            ):
                field.setText(_format_value(value))
        self._shown = positions

    def _submit(self, role: FluxLineRole) -> None:
        field = self._fields[role]
        positions = self._committed
        if positions is None or not field.isEnabled():
            return
        index = 0 if role == "half" else 1
        committed = positions[index]
        text = field.text()
        # Check display text first so re-submitting a rounded value cannot move a line.
        edited = text != _format_value(committed)
        if not edited and not field.is_rejected:
            return
        try:
            if edited:
                value = _parse_value(text)
                if value != committed:
                    self._move(role, value)
        except (InvalidInputError, FailedPreconditionError) as exc:
            self._reject(role, str(exc))
        except Exception as exc:
            logger.exception("flux pick field submission failed")
            self._reject(role, str(exc))
        else:
            if not self._scope.closed and self._committed is not None:
                field.set_rejection(None)
                self._rejections.pop(role, None)
                field.setText(_format_value(self._committed[index]))
        if not self._scope.closed:
            self._refresh_status()

    def _reject(self, role: FluxLineRole, reason: str) -> None:
        if not self._scope.closed:
            field = self._fields[role]
            field.set_rejection(reason)
            self._rejections.pop(role, None)
            self._rejections[role] = reason


def _parse_value(text: str) -> float:
    try:
        return float(text)
    except ValueError as exc:
        raise InvalidInputError("Enter a number in native device units") from exc


def _format_value(value: float) -> str:
    return f"{value:.12g}"
