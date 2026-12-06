"""Project Run activity and the current data source into the experiment tab header."""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import TYPE_CHECKING

from qtpy.QtGui import QColor

if TYPE_CHECKING:
    from zcu_tools.gui.app.measure.services import RunPaneSnapshot

_ACTIVITY_MARKER_PREFIX = "● "
_ACTIVITY_MARKER_COLOR = "#286ac7"
_ACTIVITY_MARKER_TOOLTIP = "Run in progress"


@dataclass(frozen=True, slots=True)
class TabHeaderPresentation:
    """Experiment tab caption, foreground override, and escaped Qt tooltip.

    caption includes the activity marker while Run is active. color is invalid
    for the default foreground, or the Run marker color. tooltip retains the
    full unmarked label, with activity and any available committed source facts.
    """

    caption: str
    color: QColor
    tooltip: str


def tab_header_presentation(
    label: str, *, active: bool, run: RunPaneSnapshot | None, tab_identity: int
) -> TabHeaderPresentation:
    """Format a tab header from its caption, activity and current Run read model.

    label may already carry the activity marker. active controls the marker and
    Run-in-progress hint. run=None or a Run with no published result omits source
    lines. tab_identity is stable and unique among live tab widgets; Qt exposes
    visible tooltip text but not its owner, so the HTML carries the identity
    in an invisible comment to identify which popup to refresh.
    """
    if label.startswith(_ACTIVITY_MARKER_PREFIX):
        label = label[len(_ACTIVITY_MARKER_PREFIX) :]
    caption = f"{_ACTIVITY_MARKER_PREFIX}{label}" if active else label
    color = QColor(_ACTIVITY_MARKER_COLOR) if active else QColor()
    heading = f"{label} — {_ACTIVITY_MARKER_TOOLTIP}" if active else label
    lines = [heading]
    if run is not None and run.result is not None:
        lines.extend(_source_lines(run))
    tooltip = (
        f'<div style="white-space: pre-wrap"><!--measure-tab:{tab_identity}-->'
        + "<br>".join(escape(line) for line in lines)
        + "</div>"
    )
    return TabHeaderPresentation(caption=caption, color=color, tooltip=tooltip)


def _source_lines(run: RunPaneSnapshot) -> list[str]:
    # ADR-0069: the tab tooltip describes the committed Run/Load, not Analyze.
    source = (
        f"Loaded file — {Path(run.source_path).name}"
        if run.source_path is not None
        else "This Run"
    )
    lines = [f"Source: {source}"]
    if (selection := run.source_selection) is not None:
        if selection.entry_name is not None:
            lines.append(f"Entry: {selection.entry_name}")
        if selection.point_is_global:
            lines.append("Point: Global")
        elif selection.point_name is not None:
            lines.append(f"Point: {selection.point_name}")
    if run.acquisition_run_id is not None:
        lines.append(f"Run ID: {run.acquisition_run_id}")
    return lines
