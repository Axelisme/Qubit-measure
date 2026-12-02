"""Place current Form diagnostics on mounted fields or in the summary."""

from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from qtpy.QtWidgets import QLabel, QWidget

from zcu_tools.gui.form import FormErrors, FormPath, FormWritePath
from zcu_tools.gui.widgets import error_colour, set_foreground

from ._controls import FieldRow, GroupBlock


@dataclass(frozen=True)
class EditorErrors(FormErrors):
    """Current editor diagnostics, with distinct reasons for coincident paths.

    unmapped_overlaps holds summary-only native reasons whose paths are also
    used by local text errors in messages. Those paths do not identify the
    same field.
    """

    unmapped_overlaps: Mapping[FormPath, str] = field(
        default_factory=lambda: MappingProxyType({})
    )

    @property
    def count(self) -> int:
        """Number of current reasons after replacing same-field errors."""
        return len(self.messages) + len(self.unmapped_overlaps)


def render_errors(
    errors: EditorErrors | None,
    local_paths: Collection[FormWritePath],
    rows: Mapping[FormWritePath, FieldRow],
    groups: Collection[GroupBlock],
    content: QWidget,
    summary_label: QLabel,
) -> None:
    """Show reasons inline and the first reason without a visible field.

    errors is the editor's combined snapshot. local_paths identifies text
    rows whose effective values must clear and legacy row-local rejections.
    rows and groups belong to content, the visibility boundary for folds and
    element pickers. summary_label displays the first reason without a row.
    This changes appearance only, not the draft, folds or selection.
    """
    # ADR-0065: each reason goes inline or into the summary, not both.
    inline: dict[FormWritePath, list[str]] = {}
    descendants: dict[FormWritePath, list[str]] = {}
    summary = ""
    reasons = _presentation_reasons(errors)
    for path, message, mapped in reasons:
        row = _visible_ancestor(path, rows, content) if mapped else None
        location = ".".join(str(part) for part in path)
        detail = f"{location}: {message}" if location else message
        if row is not None:
            target = row.field.path
            if _shows_inline(row, path, local_paths):
                inline.setdefault(target, []).append(
                    message if target == path else detail
                )
                continue
            if row.field.section:
                hint = (
                    _element_text(row, path)
                    if row.picker is not None and target != path
                    else location
                )
                descendants.setdefault(target, []).append(hint)
        if not summary:
            summary = detail
    summary_label.setText(summary)
    set_foreground(summary_label, error_colour(summary_label))
    summary_label.setVisible(bool(summary))
    for path, row in rows.items():
        names = ", ".join(descendants.get(path, ()))
        row.set_error(
            "\n".join(inline.get(path, ())),
            descendant_hint=f"Contains errors: {names}" if names else "",
        )
        if path in local_paths:
            row.clear_value()
    mapped_paths = tuple(path for path, _, mapped in reasons if mapped)
    for block in groups:
        block.set_errors(mapped_paths)


def _presentation_reasons(
    errors: EditorErrors | None,
) -> list[tuple[FormPath, str, bool]]:
    """Return path, message and whether that path locates a Form field."""
    if errors is None:
        return []
    return [
        (path, message, path not in errors.unmapped_paths)
        for path, message in errors.messages.items()
    ] + [(path, message, False) for path, message in errors.unmapped_overlaps.items()]


def _shows_inline(
    row: FieldRow, path: FormPath, local_paths: Collection[FormWritePath]
) -> bool:
    # A JSON editor owns its elements; model sections only mark their location.
    return row.field.kind == "json" or (
        row.field.path == path and (not row.field.section or path in local_paths)
    )


def _visible_ancestor(
    path: FormPath, rows: Mapping[FormWritePath, FieldRow], content: QWidget
) -> FieldRow | None:
    for length in range(len(path), 0, -1):
        row = rows.get(path[:length])
        if (
            row is not None
            and not row.label.isHidden()
            and row.widget.isVisibleTo(content)
        ):
            return row
    return None


def _element_text(row: FieldRow, path: FormPath) -> str:
    """Name the element and field a path below a picker row addresses."""
    index = path[len(row.field.path)]
    name = next(
        (item.name for item in row.field.elements or () if item.index == index),
        str(index),
    )
    return ".".join((name, *(str(part) for part in path[len(row.field.path) + 1 :])))
