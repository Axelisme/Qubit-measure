"""Edit transition pairs by category; the fit panel edits frequencies separately."""

from __future__ import annotations

from PyQt6.QtCore import pyqtSignal
from qtpy.QtWidgets import (
    QFormLayout,
    QLineEdit,
    QWidget,
)

from zcu_tools.analysis.fluxdep.models import TransitionDict
from zcu_tools.gui.lifetime import LifetimeScope

# The editable categories as TransitionDict wire keys. r_f/sample_f are scalars
# handled elsewhere, so they are not in this list.
CATEGORIES: tuple[str, ...] = (
    "transitions",
    "mirror",
    "red side",
    "blue side",
)

# Row label per category: the frequency each (i, j) pair plots, with f = E_j - E_i.
_CATEGORY_LABELS: dict[str, str] = {
    "transitions": "Direct (f)",
    "mirror": "Mirror (sample_f − f)",
    "red side": "Red sideband (r_f − f)",
    "blue side": "Blue sideband (r_f + f)",
}


def format_pairs(pairs: list[tuple[int, int]]) -> str:
    """Render ``[(0,1),(0,2)]`` as ``(0,1),(0,2)`` for a line edit."""
    return ",".join(f"({i},{j})" for i, j in pairs)


def parse_pairs(text: str) -> list[tuple[int, int]]:
    """Parse ``(0,1),(0,2)`` back to ``[(0,1),(0,2)]`` (fast-fails on garbage).

    Empty / whitespace text yields an empty list. Accepts pairs with or without
    surrounding parentheses and tolerates spaces; anything that is not an
    int-pair raises ``ValueError``.
    """
    text = text.strip()
    if not text:
        return []
    # Split on '),(' boundaries after normalising: strip outer parens per token.
    tokens = [t for t in text.replace(" ", "").split("),(") if t]
    pairs: list[tuple[int, int]] = []
    for tok in tokens:
        tok = tok.strip("()")
        parts = tok.split(",")
        if len(parts) != 2:
            raise ValueError(f"transition pair must be 'i,j', got {tok!r}")
        try:
            i, j = int(parts[0]), int(parts[1])
        except ValueError as exc:
            raise ValueError(f"transition pair must be integers, got {tok!r}") from exc
        pairs.append((i, j))
    return pairs


class TransitionsForm(QWidget):
    """Edit one list of ``(i, j)`` level pairs per transition category.

    Fields start empty. The fit panel fills them with ``set_transitions``.
    ``changed`` fires after any field text changes, whether typed or set.
    """

    changed = pyqtSignal()

    def __init__(
        self, parent: QWidget | None = None, *, name_prefix: str = "fluxdep.transitions"
    ) -> None:
        """Build the form; field object names use name_prefix and the category key."""
        super().__init__(parent)
        self._layout = QFormLayout(self)
        self._name_prefix = name_prefix
        self._rows: dict[str, tuple[QLineEdit, LifetimeScope]] = {}
        for category in CATEGORIES:
            self._add_field(category)

    def _add_field(self, category: str) -> None:
        edit = QLineEdit()
        edit.setObjectName(f"{self._name_prefix}.{category}")
        scope = LifetimeScope(edit)
        scope.connect(edit.textChanged, lambda: self.changed.emit())
        self._rows[category] = edit, scope
        self._layout.addRow(_CATEGORY_LABELS.get(category, category), edit)

    def set_transitions(self, transitions: TransitionDict) -> None:
        """Fill the fields, adding rows for extra categories such as transitions2."""
        for category, (edit, scope) in tuple(self._rows.items()):
            if category not in CATEGORIES and category not in transitions:
                scope.close()
                self._layout.removeRow(edit)
                del self._rows[category]
        for category, pairs in transitions.items():
            if isinstance(pairs, list) and category not in self._rows:
                self._add_field(category)
        for cat, (edit, _) in self._rows.items():
            pairs = transitions.get(cat, [])
            edit.setText(format_pairs(list(pairs)))

    def get_transitions(self) -> TransitionDict:
        """Parse nonempty categories; malformed pairs raise ``ValueError``."""
        result: TransitionDict = {}
        for cat, (edit, _) in self._rows.items():
            pairs = parse_pairs(edit.text())
            if pairs:
                result[cat] = pairs
        return result
