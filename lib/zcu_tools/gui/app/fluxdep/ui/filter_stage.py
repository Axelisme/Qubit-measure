"""Attach the live Filter editor when the joint point cloud is available."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from qtpy.QtWidgets import QLabel, QVBoxLayout, QWidget

from zcu_tools.gui.app.fluxdep.controller import Controller
from zcu_tools.gui.app.fluxdep.event_bus import (
    SpectrumAddedPayload,
    SpectrumChangedPayload,
    SpectrumRemovedPayload,
)
from zcu_tools.gui.app.fluxdep.ui.interactive.base import PlotViewport
from zcu_tools.gui.app.fluxdep.ui.interactive.selector import SelectorWidget
from zcu_tools.gui.event_bus import EventSubscriptions
from zcu_tools.gui.lifetime import LifetimeScope

if TYPE_CHECKING:
    from zcu_tools.analysis.fluxdep.cross_selection import CrossSelectionView
    from zcu_tools.gui.session.adapters.qt_background import BackgroundRunner
    from zcu_tools.gui.session.ports import BackgroundError


class FilterStage(QWidget):
    """Keep one global Filter editor and refresh its sources when shown."""

    def __init__(
        self,
        ctrl: Controller,
        parent: QWidget | None = None,
        *,
        preview_runner: BackgroundRunner | None = None,
    ) -> None:
        """Build the detached stage, borrowing preview_runner if provided.

        Construct and attach on the State-owner Qt thread. The caller owns
        drain for a borrowed runner; otherwise the Selector owns its worker.
        """
        super().__init__(parent)
        self._ctrl = ctrl
        self._preview_runner = preview_runner
        self._shown = False
        self._sources_dirty = True
        self._selector: SelectorWidget | None = None
        self._viewport: PlotViewport | None = None
        self._show_changes = True
        self._show_erased_area = False
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._status = QLabel()
        self._status.setAccessibleName("Filter status")
        self._layout.addWidget(self._status)
        self._scope = LifetimeScope(self)
        subs = EventSubscriptions()
        self._scope.add_cleanup(subs.unsubscribe_all)
        for fact in (SpectrumAddedPayload, SpectrumChangedPayload):
            subs.subscribe(ctrl.bus, fact, self._scope.callback(self._refresh_sources))
        subs.subscribe(
            ctrl.bus,
            SpectrumRemovedPayload,
            self._scope.callback(self._release_sources),
        )

    def attach(self) -> None:
        """Show Filter and refresh changed sources, publishing any missing masks."""
        self._shown = True
        missing_masks = any(
            entry.point_count and entry.region_mask is None
            for entry in self._ctrl.state.spectrums.values()
        )
        if self._sources_dirty or missing_masks or self._selector is None:
            if self._unavailable_reason() is None:
                self._ctrl.interactive.begin_cross_selection()
            self._refresh()
        elif not self._selector.isHidden():
            self._selector.set_preview_paused(paused=False)

    def detach(self) -> None:
        """Pause preview scheduling while keeping the editor and its session."""
        self._shown = False
        if self._selector is not None:
            self._selector.set_preview_paused(paused=True)

    def quiesce(self) -> None:
        """Drain the attached Selector's preview worker, if any."""
        if self._selector is not None:
            self._selector.quiesce()

    def stop_input(self) -> None:
        """Stop scheduling previews, without unmounting the current plot."""
        self._scope.close()
        if self._selector is not None:
            self._selector.stop_input()

    def dispose(self) -> None:
        """Retire the stage and release its subscriptions and attached view."""
        self._scope.close()
        self._retire_selector()

    def _unavailable_reason(self) -> str | None:
        if self._ctrl.state.has_unaligned_points:
            return "Align all spectra with points to use Filter."
        if not any(entry.point_count for entry in self._ctrl.state.spectrums.values()):
            return "Select points on a spectrum first."
        return self._ctrl.state.filter_grid_issue

    def _refresh(self) -> None:
        reason = self._unavailable_reason()
        live = self._ctrl.interactive.current_cross_selection()
        if reason is not None or live is None:
            if self._selector is not None:
                self._selector.set_preview_paused(paused=True)
                self._selector.hide()
            self._status.setText(reason or "Reopen Filter to initialize the selection.")
            self._status.show()
            return
        incomplete = any(
            entry.point_count
            and entry.session_grid is not None
            and not entry.session_grid.complete.all()
            for entry in self._ctrl.state.spectrums.values()
        )
        self._status.setText(
            "Incomplete traces have no IQ background; their saved cells and points remain."
            if incomplete
            else ""
        )
        self._status.setVisible(incomplete)
        if self._selector is None:
            self._selector = SelectorWidget(
                live,
                show_changes=self._show_changes,
                submit_preview=(
                    self._submit_preview if self._preview_runner is not None else None
                ),
            )
            self._selector.set_show_erased_area(visible=self._show_erased_area)
            if self._viewport is not None:
                self._selector.restore_viewport(self._viewport)
            self._layout.addWidget(self._selector, stretch=1)
        elif self._sources_dirty:
            self._selector.refresh_sources()
        self._sources_dirty = False
        self._selector.show()
        self._selector.set_preview_paused(paused=False)

    def _submit_preview(
        self,
        compute: Callable[[], CrossSelectionView],
        on_done: Callable[[CrossSelectionView], None],
        on_error: Callable[[BackgroundError], None],
    ) -> None:
        runner = self._preview_runner
        if runner is None:
            raise RuntimeError("Filter preview runner was not supplied")
        runner.submit(compute, on_done=on_done, on_error=on_error)

    def _retire_selector(self) -> None:
        selector = self._selector
        if selector is None:
            return
        self._viewport = selector.viewport()
        self._show_changes = selector.show_changes
        self._show_erased_area = selector.show_erased_area
        selector.teardown()
        self._layout.removeWidget(selector)
        selector.hide()
        selector.deleteLater()
        self._selector = None

    def _refresh_sources(self, _fact: object) -> None:
        self._sources_dirty = True
        if self._shown:
            self._refresh()

    def _release_sources(self, fact: SpectrumRemovedPayload) -> None:
        # The global Selector holds backgrounds and preview arrays for the old set.
        self._retire_selector()
        self._refresh_sources(fact)
