"""Project Run activity and the current data source into the experiment tab header."""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import TYPE_CHECKING

from qtpy.QtGui import QColor

if TYPE_CHECKING:
    from zcu_tools.gui.app.measure.services import RunPaneSnapshot

_ACTIVITY_MARKER_PREFIX = "● "
_ACTIVITY_MARKER_COLOR = "#286ac7"
_ACTIVITY_MARKER_TOOLTIP = "Run in progress"


def tab_header_presentation(
    label: str, *, active: bool, run: RunPaneSnapshot | None
) -> tuple[str, QColor, str]:
    """Return the caption, color and tooltip from activity and the Run read model.

    label may already carry the activity marker. The tooltip keeps the full
    unmarked caption (the tab bar may elide it) and any Run-in-progress hint.
    Source lines describe published data only.
    """
    if label.startswith(_ACTIVITY_MARKER_PREFIX):
        label = label[len(_ACTIVITY_MARKER_PREFIX) :]
    caption = f"{_ACTIVITY_MARKER_PREFIX}{label}" if active else label
    color = QColor(_ACTIVITY_MARKER_COLOR) if active else QColor()
    heading = f"{label} — {_ACTIVITY_MARKER_TOOLTIP}" if active else label
    if run is None or run.result is None:
        return caption, color, heading

    # ADR-0069: the tab tooltip describes the committed Run/Load, not Analyze.
    source = (
        f"Loaded file — {Path(run.source_path).name}"
        if run.source_path is not None
        else "This Run"
    )
    lines = [heading, f"Source: {source}"]
    if (selection := run.source_snapshot) is not None:
        if selection.entry_name is not None:
            lines.append(f"Entry: {selection.entry_name}")
        point = selection.point if selection.point is not None else "Global"
        lines.append(f"Point: {point}")
    if run.acquisition_run_id is not None:
        lines.append(f"Run ID: {run.acquisition_run_id}")
    tooltip = "<qt>" + "<br>".join(escape(line) for line in lines) + "</qt>"
    return caption, color, tooltip
