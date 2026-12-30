"""Build declared artifact facts for view-only widget specimens.

State and SaveManager own the real lifecycle. These specimens reuse the public
layout without serializing payloads or writing files.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from matplotlib.figure import Figure
from qtpy.QtWidgets import QLabel, QPushButton, QWidget
from zcu_tools.gui.app.measure.adapter import AnalysisMode
from zcu_tools.gui.app.measure.artifacts import (
    ArtifactSnapshot,
    OutputSnapshot,
    SaveStatus,
)
from zcu_tools.gui.app.measure.services import TabSnapshot
from zcu_tools.plotting.plots import NonPresentingHost, Plots
from zcu_tools.resources.entry import SaveLayout


def ready_figures(figure: Figure | None) -> Plots | None:
    """Wrap a named fit figure in a finished, non-presenting collection, or None."""
    if figure is None:
        return None
    plots = Plots(NonPresentingHost())
    plots.adopt("fit", figure)
    plots.finish()
    return plots


def with_artifacts(snapshot: TabSnapshot) -> TabSnapshot:
    """Replace specimen artifact facts with current Not saved declarations.

    Requires capabilities, raising ValueError if absent. A Run result declares
    measurement data. Each supported successful analysis pane declares its JSON
    and named figures, including JSON-only results. Missing results declare
    nothing. Paths come from SaveLayout under the worktree's pytest-tmp tree;
    planning may inspect existing paths but never creates directories or files.
    The input snapshot and its pane resources remain unchanged.
    """
    caps = snapshot.capabilities
    if caps is None:
        raise ValueError("View specimen requires capabilities")
    root = Path("pytest-tmp/view-artifacts/Database").resolve()
    labber = root / "Labber/synthetic.hdf5"
    layout = SaveLayout(root / "runs/synthetic", labber)

    def artifact(name: str, *paths: Path) -> ArtifactSnapshot:
        files = tuple(OutputSnapshot(path, "reserved", None) for path in paths)
        return ArtifactSnapshot(name, files, SaveStatus.NOT_SAVED)

    artifacts = []
    if snapshot.run is not None and snapshot.run.result is not None:
        artifacts.append(artifact("data", layout.data, labber))
    for stage, enabled, pane in (
        ("analysis", caps.analysis is not AnalysisMode.NONE, snapshot.analysis),
        ("post_analysis", caps.post_analysis, snapshot.post_analysis),
    ):
        if enabled and pane is not None and pane.has_result:
            figures = [layout.figure(stage, name) for name in pane.figures or ()]
            artifacts.append(artifact(stage, *figures, layout.analysis(stage)))
    return replace(snapshot, artifacts=tuple(artifacts))


def shown_artifacts(widget: QWidget) -> list[str]:
    """Return the artifact titles listed inside widget, in creation order."""
    titles = ("Measurement data", "Analysis results", "Post-analysis results")
    labels = [label.text() for label in widget.findChildren(QLabel)]
    return [text for text in labels if text in titles]


def save_all_button(widget: QWidget) -> QPushButton:
    """Return the Save All button inside widget; StopIteration if there is none."""
    buttons = widget.findChildren(QPushButton)
    return next(button for button in buttons if button.text() == "Save All")
