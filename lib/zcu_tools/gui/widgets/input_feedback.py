"""Presentation for rejected Qt line edits; the caller owns validation."""

from qtpy.QtWidgets import QLineEdit, QWidget

from .colours import error_colour


class RejectionLineEdit(QLineEdit):
    """A line edit that can show why its last submission was rejected."""

    def __init__(self, tooltip: str = "", parent: QWidget | None = None) -> None:
        """Set the normal tooltip and optional Qt parent without adding validation."""
        super().__init__(parent)
        self._normal_tooltip = tooltip
        self._normal_style = ""
        self._is_rejected = False
        self.setToolTip(tooltip)

    @property
    def is_rejected(self) -> bool:
        """Return whether the field is displaying a rejection."""
        return self._is_rejected

    def set_rejection(self, reason: str | None) -> None:
        """Show a red border and reason, or restore the normal appearance with None.

        Text and focus are unchanged. The caller decides when to restore a
        committed value and how to report the reason outside the field.
        """
        if reason is None:
            if self._is_rejected:
                self.setStyleSheet(self._normal_style)
                self.setToolTip(self._normal_tooltip)
        else:
            if not self._is_rejected:
                self._normal_style = self.styleSheet()
            colour = error_colour(self).name()
            self.setStyleSheet(
                self._normal_style
                + f"\nQLineEdit {{ border: 1px solid {colour}; padding: 0 2px; }}"
            )
            self.setToolTip(reason)
        self._is_rejected = reason is not None
