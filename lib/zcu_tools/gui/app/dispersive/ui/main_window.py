"""MainWindow — the dispersive-fit-gui shell.

A thin QMainWindow holding the single ``PipelinePanelWidget`` as its central
widget (no list / stacked-editor — dispersive is a single linear flow, not a
collection). The panel owns the pipeline; the window just frames it.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from qtpy.QtGui import QCloseEvent
from qtpy.QtWidgets import QMainWindow, QWidget

from zcu_tools.gui.app.dispersive.controller import Controller

from .pipeline_panel import PipelinePanelWidget

if TYPE_CHECKING:
    from zcu_tools.datafile import Container


class MainWindow(QMainWindow):
    """The dispersive-fit-gui main window: one single-flow pipeline panel."""

    def __init__(
        self,
        ctrl: Controller,
        parent: QWidget | None = None,
        *,
        experiments: frozenset[str] = frozenset(),
        recorded_device: Callable[[Container], str | None] = lambda _source: None,
    ) -> None:
        """Mount the pipeline with native run names and an optional Device reader.

        experiments governs one-tone Skip. recorded_device reads the native
        run's scanned instrument; omit it to use the predictor fallback.
        """
        super().__init__(parent)
        self._ctrl = ctrl
        self._close_timed_out = False
        self.setWindowTitle("dispersive-fit-gui")
        self.resize(1100, 900)
        self._panel = PipelinePanelWidget(
            ctrl, experiments=experiments, recorded_device=recorded_device
        )
        self.setCentralWidget(self._panel)

    def force_exit_pending(self) -> bool:
        """Check without waiting whether a timed-out close left work behind."""
        return self._close_timed_out and not self._panel.quiesce_background_work(
            timeout_ms=0
        )

    def dispose(self) -> None:
        """Retire the panel's owner scope without waiting for background work."""
        self._panel.dispose()

    def closeEvent(self, a0: QCloseEvent | None) -> None:
        """Attempt the panel's default background drain before continuing Qt close."""
        # Preserve the existing close policy: a drain timeout does not veto close.
        self._close_timed_out = not self._panel.quiesce_background_work()
        self.dispose()
        super().closeEvent(a0)
