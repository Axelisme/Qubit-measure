"""MainWindow — the fluxdep-gui shell.

  ┌───────────────────────────────────────────────────────────────┐
  │                                     Add spectrum… Open… Save… │
  ├───────────────────────────────────────────────────────────────┤
  │ [Spectra] [Fit]                                               │
  │ Spectrum [ a ▾ ] [Edit…]    [1 Align ✓] → [2 Sample]           │
  │                                                               │
  │ Editing area: active spectrum's picker or result preview       │
  └───────────────────────────────────────────────────────────────┘

The Spectra page shows the active spectrum's picker or published preview.
Click a stage to edit; commits publish without replacing the editor. The
Fit page hosts the AnalyzePanel singleton (Filter -> Search -> Show).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from .analyze_panel import AnalyzePanelWidget

from qtpy.QtCore import QDeadlineTimer, QModelIndex, QSignalBlocker, Qt, QTimer
from qtpy.QtGui import QCloseEvent, QStandardItem, QStandardItemModel
from qtpy.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QStackedWidget,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from zcu_tools.gui.app.analysis_project import spectrum_display_name
from zcu_tools.gui.app.fluxdep.controller import Controller, SpectrumRow
from zcu_tools.gui.app.fluxdep.event_bus import (
    ActiveSpectrumChangedPayload,
    FluxJumpChangedPayload,
    InteractiveChangedPayload,
    SelectionChangedPayload,
    SessionOpenedPayload,
    SpectrumAddedPayload,
    SpectrumChangedPayload,
    SpectrumOrderChangedPayload,
    SpectrumRemovedPayload,
)
from zcu_tools.gui.app.fluxdep.interactive import (
    CrossSelectionContext,
    LinePickContext,
    OneTonePickContext,
    TwoTonePickContext,
)
from zcu_tools.gui.app.fluxdep.lab import SpectrumLoadLab
from zcu_tools.gui.app.fluxdep.state import SpecType
from zcu_tools.gui.app.fluxdep.ui.interactive.base import PlotViewport
from zcu_tools.gui.app.fluxdep.ui.interactive.find_points import (
    FindPointsWidget,
    TwoToneViewSettings,
)
from zcu_tools.gui.app.fluxdep.ui.interactive.line_picker import LinePickerWidget
from zcu_tools.gui.app.fluxdep.ui.interactive.onetone import OneToneWidget
from zcu_tools.gui.app.fluxdep.ui.interactive.result_preview import ResultPreviewWidget
from zcu_tools.gui.app.fluxdep.ui.session_commands import SessionCommands
from zcu_tools.gui.app.fluxdep.ui.stage_bar import StageBar, stage_status
from zcu_tools.gui.event_bus import EventSubscriptions
from zcu_tools.gui.lifetime import LifetimeScope
from zcu_tools.gui.session.adapters.qt_background import BackgroundRunner
from zcu_tools.gui.widgets.dialog_lifecycle import DialogRefStore
from zcu_tools.gui.widgets.dialog_presenter import (
    DestructiveConfirmation,
    DialogPresenter,
    QtDialogPresenter,
)
from zcu_tools.gui.widgets.load_dialog import LoadLocation

from ._predictor_export import PredictorExportBox
from .edit_spectra import FLUX_JUMP_SEPARATOR, EditSpectraDialog

logger = logging.getLogger(__name__)
_SpectrumStage = Literal["align", "sample"]
_PickerWidget = LinePickerWidget | OneToneWidget | FindPointsWidget


class _SpectrumCaptionDelegate(QStyledItemDelegate):
    """Keep both ends of the spectrum name and leave room for its details."""

    def initStyleOption(
        self, option: QStyleOptionViewItem | None, index: QModelIndex
    ) -> None:
        super().initStyleOption(option, index)
        # Qt can also ask the delegate to paint the unselected placeholder.
        if option is None or not index.isValid() or option.rect.isEmpty():
            return
        identity = index.data(Qt.ItemDataRole.UserRole)
        if identity is None:
            option.displayAlignment = Qt.AlignmentFlag.AlignCenter
            return
        if not isinstance(identity, str):
            raise TypeError("spectrum options need a string name")
        # Only shorten the name; keep both the ordinal and the stage details.
        ordinal, _, caption = str(option.text).partition(" · ")
        prefix = f"{ordinal} · "
        name = spectrum_display_name(identity)
        suffix = caption[len(name) :]
        width = option.rect.width()
        style = QApplication.style()
        if style is not None:
            margin = style.pixelMetric(QStyle.PixelMetric.PM_FocusFrameHMargin)
            width -= 2 * (margin + 1)
        metrics = option.fontMetrics
        name = metrics.elidedText(
            name,
            Qt.TextElideMode.ElideMiddle,
            max(0, width - metrics.horizontalAdvance(prefix + suffix)),
        )
        option.text = prefix + name + suffix


def _spectrum_caption(row: SpectrumRow) -> str:
    details = [row.spec_type, row.stage, f"{row.point_count} pts"]
    if row.filter_excluded_count:
        details.append(f"{row.filter_excluded_count} excluded")
    return f"{spectrum_display_name(row.name)} — {' · '.join(details)}"


class MainWindow(QMainWindow):
    """The fluxdep analysis window shell."""

    def __init__(
        self,
        ctrl: Controller,
        *,
        load_lab: SpectrumLoadLab | None = None,
        interactive_runner: BackgroundRunner | None = None,
        search_runner: BackgroundRunner | None = None,
        dialog_presenter: DialogPresenter | None = None,
        close_timeout_ms: int = 5000,
    ) -> None:
        """Mount views and retain app-owned interactive/search Qt runners.

        load_lab supplies native run names for Type and Skip, and reads a
        recorded Device. Without it, native runs have no lab-provided defaults.
        Runners become child QObjects. If interactive_runner is omitted, the
        window creates one for Filter previews. The caller keeps any external
        controller executors alive until their accepted work settles. After
        unsaved changes are resolved, Close requests search cancellation and
        waits up to close_timeout_ms in total for these runners. A negative
        timeout raises ValueError.
        """
        if close_timeout_ms < 0:
            raise ValueError("close timeout must be nonnegative")
        super().__init__()
        self._close_timeout_ms = close_timeout_ms
        self._ctrl = ctrl
        self._load_lab = load_lab or SpectrumLoadLab({}, lambda _source: None)
        self._dialogs = dialog_presenter or QtDialogPresenter()
        self._load_location: LoadLocation | None = None
        self._edit_dialogs = DialogRefStore()
        self._last_load_type: SpecType = "TwoTone"
        self._close_requested = False
        self._force_close_selected = False
        # Set once an accepted close starts disposing views and owners.
        self._shutting_down = False
        self._disposed = False
        self._interactive_runner = interactive_runner or BackgroundRunner()
        self._search_runner = search_runner
        if search_runner is not None:
            search_runner.setParent(self)
        self._interactive_runner.setParent(self)
        self._event_scope = LifetimeScope(self)
        self._session_commands = SessionCommands(
            self,
            ctrl,
            dialogs=self._dialogs,
            scope=self._event_scope,
            show_io_error=self._show_io_error,
        )
        self._editor_spectrum: str | None = None
        self._pickers: dict[int, _PickerWidget] = {}
        self._picker_viewports: dict[int, PlotViewport] = {}
        self._twotone_views: dict[int, TwoToneViewSettings] = {}
        # The stage whose picker the editing area shows; None for a preview.
        self._editor_stage: _SpectrumStage | None = None
        self.setWindowTitle("fluxdep-gui")
        self.resize(1100, 760)

        self._build_ui()
        self._subscribe_events()
        self._refresh_spectrum_choices()
        self._rebuild_editor(open_picker=self._ctrl.session_path is None)

    def deleteLater(self) -> None:
        """Retire view callbacks before direct Qt deletion, without domain shutdown."""
        self._dispose_view()
        super().deleteLater()

    def _build_ui(self) -> None:
        central = QWidget()
        root = QVBoxLayout(central)
        root.addLayout(self._build_top_bar())

        # Main area: Spectra and Fit pages. Spectrum work never replaces Fit.
        self._pages = QTabWidget()
        self._pages.setObjectName("fluxdep.pages")
        self._spectra_page = self._build_spectra_page()
        self._pages.addTab(self._spectra_page, "Spectra")
        # The Fit page hosts the AnalyzePanel SINGLETON: built on first use and
        # kept until Open replaces the work. Export selections belong to the window.
        self._fit_page = QWidget()
        self._fit_page.setObjectName("fluxdep.page.fit")
        self._fit_layout = QVBoxLayout(self._fit_page)
        self._fit_layout.setContentsMargins(0, 0, 0, 0)
        self._analyze_panel: AnalyzePanelWidget | None = None
        self._export_box = PredictorExportBox(self._ctrl, parent=self)
        self._event_scope.add_cleanup(self._export_box.dispose)
        self._export_box.hide()
        self._pages.addTab(self._fit_page, "Fit")
        self._pages.currentChanged.connect(self._on_page_changed)
        root.addWidget(self._pages, stretch=1)
        self.setCentralWidget(central)

    def _build_top_bar(self) -> QHBoxLayout:
        """Put collection commands on the right."""
        bar = QHBoxLayout()
        bar.addStretch(1)
        self._add_spectrum = self._command_button(
            "fluxdep.spectrum.add", "Add spectrum…", self._on_load_clicked
        )
        self._open_button = self._command_button(
            "fluxdep.session.open", "Open…", self._session_commands.open
        )
        self._save_button = self._command_button(
            "fluxdep.session.save", "Save…", self._session_commands.save
        )
        for button in (self._add_spectrum, self._open_button, self._save_button):
            bar.addWidget(button)
        return bar

    def _command_button(
        self, object_name: str, text: str, on_click: Callable[[], None]
    ) -> QPushButton:
        button = QPushButton(text)
        button.setObjectName(object_name)
        self._event_scope.connect(button.clicked, on_click)
        return button

    def _build_spectra_page(self) -> QWidget:
        """Put Spectrum, Edit and the stages in a row over the full editor."""
        row = QHBoxLayout()
        label = QLabel("Spectrum")
        self._spectrum_choice = QComboBox()
        self._spectrum_choice.setObjectName("fluxdep.spectrum.select")
        self._spectrum_choice.setAccessibleName(label.text())
        self._spectrum_choice.setMinimumContentsLength(55)
        self._spectrum_choice.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self._spectrum_choice.setItemDelegate(
            _SpectrumCaptionDelegate(self._spectrum_choice)
        )
        self._event_scope.connect(
            self._spectrum_choice.activated, self._on_spectrum_selected
        )
        label.setBuddy(self._spectrum_choice)
        row.addWidget(label)
        row.addWidget(self._spectrum_choice)
        self._spectrum_model = QStandardItemModel(self._spectrum_choice)
        self._spectrum_choice.setModel(self._spectrum_model)
        self._edit_button = self._command_button(
            "fluxdep.spectrum.edit", "Edit…", self._on_edit_clicked
        )
        row.addWidget(self._edit_button)

        # The stage bar above the editing area marks the active spectrum's
        # stages; a click opens the corresponding picker.
        self._stage_bar: StageBar[_SpectrumStage] = StageBar(
            "fluxdep.stage",
            (("align", "Align"), ("sample", "Sample")),
            on_click=self._event_scope.callback(self._on_stage_clicked),
        )
        row.addWidget(self._stage_bar)
        row.addStretch(1)
        # Only the active spectrum's Align and Sample widgets live in this stack.
        # Switching spectra releases their canvases but leaves their sessions open.
        self._editor_stack = QStackedWidget()
        self._editor_stack.setObjectName("fluxdep.editor")
        self._placeholder = QLabel("Select or load a spectrum to begin.")
        self._placeholder.setEnabled(False)
        self._editor_stack.addWidget(self._placeholder)
        self._current_editor: QWidget | None = None
        page = QWidget()
        page.setObjectName("fluxdep.page.spectra")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(row)
        self._grid_notice = QLabel()
        self._grid_notice.setObjectName("fluxdep.spectrum.grid_notice")
        self._grid_notice.setWordWrap(True)
        layout.addWidget(self._grid_notice)
        layout.addWidget(self._editor_stack, stretch=1)
        return page

    def _subscribe_events(self) -> None:
        bus = self._ctrl.bus
        subs = EventSubscriptions()
        self._event_scope.add_cleanup(subs.unsubscribe_all)
        callback = self._event_scope.callback
        subs.subscribe(bus, SessionOpenedPayload, callback(self._on_session_opened))
        subs.subscribe(bus, SpectrumAddedPayload, callback(self._on_spectrum_added))
        subs.subscribe(bus, SpectrumRemovedPayload, callback(self._on_spectrum_removed))
        subs.subscribe(bus, SpectrumChangedPayload, callback(self._on_spectrum_changed))
        for fact in (FluxJumpChangedPayload, SpectrumOrderChangedPayload):
            subs.subscribe(bus, fact, callback(self._on_order_or_jump_changed))
        subs.subscribe(
            bus, ActiveSpectrumChangedPayload, callback(self._on_active_changed)
        )
        subs.subscribe(
            bus, InteractiveChangedPayload, callback(self._on_interactive_changed)
        )
        # Filter publication changes the excluded counts in spectrum options.
        subs.subscribe(
            bus, SelectionChangedPayload, callback(self._on_selection_changed)
        )

    def _on_interactive_changed(self, payload: InteractiveChangedPayload) -> None:
        if payload.phase == "updated":
            if payload.kind != "selection":
                self._refresh_stage_bar()
            return
        if payload.phase == "closed":
            context_id = payload.context_id
            picker = self._pickers.get(context_id)
            if picker is not None and picker is self._current_editor:
                self._show_editor(None)
                # The owner is still emitting; refill once this event returns.
                QTimer.singleShot(
                    0, self._event_scope.callback(self._show_after_closed_context)
                )
            self._release_picker(context_id)
            self._picker_viewports.pop(context_id, None)
            self._twotone_views.pop(context_id, None)
        self._refresh_stage_bar()

    def _on_selection_changed(self, _payload: SelectionChangedPayload) -> None:
        self._refresh_spectrum_choices()

    def _on_session_opened(self, _payload: SessionOpenedPayload) -> None:
        self._release_spectrum_editors()
        self._picker_viewports.clear()
        self._twotone_views.clear()
        self._show_spectra_page()
        if self._analyze_panel is not None:
            self._analyze_panel.dispose()
            self._export_box.clear_result()
            self._fit_layout.removeWidget(self._analyze_panel)
            self._analyze_panel.deleteLater()
            self._analyze_panel = None
        self._refresh_spectrum_choices()
        self._rebuild_editor()
        if (status := self.statusBar()) is not None:
            status.showMessage(f"Opened {self._ctrl.session_path}")

    def _on_spectrum_added(self, _payload: SpectrumAddedPayload) -> None:
        self._refresh_spectrum_choices()
        self._refresh_line_sources()

    def _on_spectrum_removed(self, _payload: SpectrumRemovedPayload) -> None:
        self._refresh_spectrum_choices()
        name = self._ctrl.state.active_spectrum
        if self._editor_spectrum != name:
            self._rebuild_editor()
        else:
            self._refresh_line_sources()
            if name is not None and isinstance(self._current_editor, LinePickerWidget):
                self._show_flux_jump(self._current_editor, name)
            self._refresh_stage_bar()

    def _on_spectrum_changed(self, payload: SpectrumChangedPayload) -> None:
        self._refresh_spectrum_choices()
        self._refresh_line_sources()
        if payload.name == self._ctrl.state.active_spectrum:
            if payload.type_changed:
                self._release_spectrum_editors()
                self._rebuild_editor()
            # Other publications update status without replacing a live editor.
            elif isinstance(self._current_editor, ResultPreviewWidget) or (
                self._current_editor is None
                and self._ctrl.interactive.inspect(payload.name) is None
            ):
                self._rebuild_editor()
            else:
                self._refresh_stage_bar()

    def _refresh_line_sources(self) -> None:
        name = self._ctrl.state.active_spectrum
        if name is not None and isinstance(self._current_editor, LinePickerWidget):
            self._show_line_sources(self._current_editor, name)

    def _show_line_sources(self, widget: LinePickerWidget, name: str) -> None:
        widget.show_alignment_sources(
            {
                source: spectrum_display_name(source)
                for source in self._ctrl.alignment_source_candidates(name)
            },
            self._ctrl.state.get_spectrum(name).alignment_source,
        )

    def _on_order_or_jump_changed(self, _payload: object) -> None:
        self._refresh_spectrum_choices()
        self._refresh_line_sources()
        name = self._ctrl.state.active_spectrum
        if name is not None and isinstance(self._current_editor, LinePickerWidget):
            self._show_flux_jump(self._current_editor, name)

    def _show_flux_jump(self, widget: LinePickerWidget, name: str) -> None:
        state = self._ctrl.state
        widget.show_flux_jump(
            checked=state.get_spectrum(name).flux_jump,
            has_predecessor=name != next(iter(state.spectrums)),
        )

    # --- top bar and spectrum choices ---------------------------------------

    def _refresh_spectrum_choices(self) -> None:
        """Show the Controller's latest captions with the active spectrum selected."""
        rows = self._ctrl.spectrum_rows()
        active = self._ctrl.state.active_spectrum
        choice = self._spectrum_choice
        with QSignalBlocker(choice):
            choice.clear()
            choice.setPlaceholderText(
                "Select a spectrum" if rows else "No spectra loaded"
            )
            for index, row in enumerate(rows, 1):
                if index > 1 and self._ctrl.state.get_spectrum(row.name).flux_jump:
                    separator = QStandardItem(FLUX_JUMP_SEPARATOR)
                    separator.setFlags(Qt.ItemFlag.NoItemFlags)
                    self._spectrum_model.appendRow(separator)
                choice.addItem(
                    f"{index}/{len(rows)} · {_spectrum_caption(row)}", userData=row.name
                )
                choice.setItemData(
                    choice.count() - 1, row.name, Qt.ItemDataRole.ToolTipRole
                )
            choice.setCurrentIndex(
                choice.findData(active) if active is not None else -1
            )
        # The Qt style draws the placeholder; the delegate elides selected names.
        choice.setLabelDrawingMode(
            QComboBox.LabelDrawingMode.UseStyle
            if choice.currentIndex() == -1
            else QComboBox.LabelDrawingMode.UseDelegate
        )
        choice.setToolTip(active or "")
        self._refresh_publication_controls()

    # --- actions ---------------------------------------------------------

    def _on_spectrum_selected(self, index: int) -> None:
        name = self._spectrum_choice.itemData(index)
        if not isinstance(name, str):
            raise TypeError("spectrum options need a string name")
        # Selecting a spectrum only shows its existing context or preview.
        if name != self._ctrl.state.active_spectrum:
            self._ctrl.set_active_spectrum(name)

    def _on_active_changed(self, _payload: ActiveSpectrumChangedPayload) -> None:
        self._refresh_spectrum_choices()
        self._rebuild_editor()

    # --- editing area (stage-driven interactive widget) ------------------

    def _release_spectrum_editors(self) -> None:
        """Release the mounted spectrum's editors and remember each open context's view."""
        self._show_editor(None)
        for context_id, picker in tuple(self._pickers.items()):
            if isinstance(picker, FindPointsWidget):
                self._twotone_views[context_id] = picker.view_settings()
            else:
                self._picker_viewports[context_id] = picker.viewport()
            self._release_picker(context_id)
        self._editor_spectrum = None

    def _release_picker(self, context_id: int) -> None:
        picker = self._pickers.get(context_id)
        if picker is not None:
            picker.teardown()
            self._editor_stack.removeWidget(picker)
            picker.deleteLater()
            del self._pickers[context_id]

    def _show_after_closed_context(self) -> None:
        """Refill an editing area a closed context left empty, opening no input.

        It runs after the closing event has returned, so the rebuild's inspect
        never re-enters the owner during retirement. A view mounted meanwhile
        (a successor picker or a stage advance) stays, and a window that is
        shutting down stays empty.
        """
        if self._close_requested or self._current_editor is not None:
            return
        self._rebuild_editor()

    def _rebuild_editor(self, *, open_picker: bool = False) -> None:
        """Show the active spectrum's picker or published preview.

        With open_picker (window opening or Add), start at Align so the user can
        inspect the lines, even if alignment is already published. Otherwise,
        show the existing picker or preview without opening a picker session.
        """
        if self._close_requested:
            return
        name = self._ctrl.state.active_spectrum
        if name != self._editor_spectrum:
            self._release_spectrum_editors()
            self._editor_spectrum = name
        if name is not None:
            if (
                open_picker
                and self._ctrl.state.get_spectrum(name).picker_grid_issue is None
            ):
                self._mount_stage(name, "align")
            elif (active := self._ctrl.interactive.inspect(name)) is not None:
                if not isinstance(active.context, CrossSelectionContext):
                    self._mount_picker(active.context)
            else:
                self._show_editor(
                    ResultPreviewWidget(self._ctrl.state.get_spectrum(name))
                )
        self._refresh_stage_bar()

    def _show_editor(
        self, widget: QWidget | None, stage: _SpectrumStage | None = None
    ) -> None:
        previous = self._current_editor
        if previous is widget:
            return
        if isinstance(previous, (FindPointsWidget, LinePickerWidget)):
            previous.set_page_active(active=False)
        self._current_editor = widget
        self._editor_stage = stage
        page = widget if widget is not None else self._placeholder
        if self._editor_stack.indexOf(page) == -1:
            self._editor_stack.addWidget(page)
        # Honor the visible editor's minimum so its canvas can be laid out.
        self._editor_stack.setMinimumSize(
            page.minimumSizeHint().expandedTo(page.minimumSize())
        )
        self._editor_stack.setCurrentWidget(page)
        if isinstance(previous, ResultPreviewWidget):
            self._editor_stack.removeWidget(previous)
            previous.deleteLater()
        self._update_editor_visibility()

    def _update_editor_visibility(self) -> None:
        if isinstance(self._current_editor, (FindPointsWidget, LinePickerWidget)):
            self._current_editor.set_page_active(
                active=self._pages.currentWidget() is self._spectra_page,
            )

    def _mount_stage(self, name: str, stage: _SpectrumStage) -> None:
        """Begin (or reuse) name's picker for stage and mount it as the editor."""
        if stage == "align":
            self._mount_picker(self._ctrl.interactive.begin_line_pick(name))
        else:
            self._mount_picker(self._ctrl.interactive.begin_sample_pick(name))

    def _mount_picker(
        self, context: LinePickContext | OneTonePickContext | TwoTonePickContext
    ) -> None:
        active = self._ctrl.interactive.inspect(context.spectrum_name)
        if active is None or active.context is not context:
            raise RuntimeError("picker context changed while attaching its view")
        context_id = active.context_id
        widget = self._pickers.get(context_id)
        if widget is None:
            widget = self._build_picker(context)
            self._restore_picker_view(widget, context_id)
            self._pickers[context_id] = widget
        if isinstance(widget, LinePickerWidget):
            self._show_line_sources(widget, context.spectrum_name)
            self._show_flux_jump(widget, context.spectrum_name)
        self._show_editor(
            widget, "align" if isinstance(widget, LinePickerWidget) else "sample"
        )

    def _build_picker(
        self, context: LinePickContext | OneTonePickContext | TwoTonePickContext
    ) -> _PickerWidget:
        if isinstance(context, LinePickContext):
            name = context.spectrum_name
            entry = self._ctrl.state.spectrums[name]
            widget = LinePickerWidget(context, onetone=entry.spec_type == "OneTone")
            widget.bind_alignment_source(
                lambda source: self._ctrl.interactive.select_alignment_source(
                    name, source
                )
            )
            widget.bind_flux_jump(
                lambda checked: self._ctrl.set_flux_jump(name, flux_jump=checked)
            )
            return widget
        if isinstance(context, OneTonePickContext):
            entry = self._ctrl.state.get_spectrum(context.spectrum_name)
            return OneToneWidget(context, saved_points=entry.restored_points)
        return FindPointsWidget(
            context,
            read_saved_points=lambda: self._ctrl.interactive.restored_twotone_points(
                context
            ),
        )

    def _restore_picker_view(self, widget: _PickerWidget, context_id: int) -> None:
        if isinstance(widget, FindPointsWidget):
            settings = self._twotone_views.pop(context_id, None)
            if settings is not None:
                widget.restore_view_settings(settings)
        elif (viewport := self._picker_viewports.pop(context_id, None)) is not None:
            widget.restore_viewport(viewport)

    def _refresh_publication_controls(self) -> None:
        busy = self._ctrl.interactive.computing()
        self._pages.setTabEnabled(self._pages.indexOf(self._fit_page), not busy)
        self._stage_bar.setEnabled(not busy)
        self._spectrum_choice.setEnabled(not busy and self._spectrum_choice.count() > 0)
        self._edit_button.setEnabled(not busy and self._spectrum_choice.count() > 0)
        for button in (self._add_spectrum, self._open_button, self._save_button):
            button.setEnabled(not busy)

    def _refresh_stage_bar(self) -> None:
        """Show published stage status and project any current J3 calculation."""
        self._refresh_publication_controls()
        name = self._ctrl.state.active_spectrum
        self._stage_bar.setVisible(name is not None)
        if name is None:
            self._grid_notice.hide()
            return
        entry = self._ctrl.state.spectrums[name]
        notice = entry.grid_notice
        self._grid_notice.setText(notice or "")
        self._grid_notice.setVisible(notice is not None)
        status = self._ctrl.interactive.page_status(name)
        align = self._ctrl.interactive.page_status(name, page="align")
        grid_issue = entry.picker_grid_issue
        self._stage_bar.set_status(
            "align",
            stage_status(
                done=entry.aligned,
                locked=grid_issue is not None,
                computing=False,
                unpublished=align.unpublished_reason is not None,
            ),
            reason=grid_issue or align.unpublished_reason,
        )
        self._stage_bar.set_status(
            "sample",
            stage_status(
                done=entry.points_completed,
                locked=grid_issue is not None,
                computing=status.computing,
                unpublished=status.unpublished_reason is not None,
            ),
            reason=grid_issue or status.unpublished_reason,
        )
        self._stage_bar.set_current(self._editor_stage)

    def _on_stage_clicked(self, stage: _SpectrumStage) -> None:
        name = self._ctrl.state.active_spectrum
        if name is None or self._ctrl.interactive.computing():
            return
        self._mount_stage(name, stage)
        self._refresh_stage_bar()

    # --- pages -----------------------------------------------------------

    def _on_page_changed(self, _index: int) -> None:
        """Resume the visible page; hidden editors keep their widgets and state."""
        if self._close_requested:
            return
        self._update_editor_visibility()
        if self._pages.currentWidget() is self._fit_page:
            if self._analyze_panel is None:
                from .analyze_panel import AnalyzePanelWidget

                self._analyze_panel = AnalyzePanelWidget(
                    self._ctrl,
                    preview_runner=self._interactive_runner,
                    export_box=self._export_box,
                )
                self._fit_layout.addWidget(self._analyze_panel)
            self._analyze_panel.activate()
        elif self._analyze_panel is not None:
            self._analyze_panel.detach()

    def _show_spectra_page(self) -> None:
        self._pages.setCurrentWidget(self._spectra_page)

    def _on_load_clicked(self) -> None:
        from zcu_tools.gui.app.analysis_project.native_dialog import DeviceChoices

        from .load_dialog import LoadSpectrumDialog, SpectrumTypeChoices

        spectrums = self._ctrl.state.spectrums
        devices = [entry.device for entry in spectrums.values()]
        dialog = LoadSpectrumDialog(
            {
                name: (spectrums[name].flux_half, spectrums[name].flux_int)
                for name in self._ctrl.alignment_source_candidates(None)
            },
            DeviceChoices(
                tuple(dict.fromkeys(devices)),
                default=devices[-1] if devices else "unnamed_device",
                closed=False,
            ),
            parent=self,
            types=SpectrumTypeChoices(
                self._load_lab.experiment_types, self._last_load_type
            ),
            recorded_device=self._load_lab.recorded_device,
            location=self._load_location,
        )
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)

        def _on_accepted() -> None:
            req = dialog.result_request()
            if req is None:
                return
            self._last_load_type = req.spec_type
            try:
                name = self._ctrl.load_spectrum(
                    req.filepath,
                    req.spec_type,
                    req.device,
                    alignment_source=req.alignment_source,
                    transpose_axes=req.transpose_axes,
                    selection=req.selection,
                )
                self._ctrl.set_active_spectrum(name)
            except Exception as exc:
                logger.exception("load_spectrum failed")
                self._show_io_error("Load", req.filepath, exc)
                return
            self._show_spectra_page()
            self._rebuild_editor(open_picker=True)

        scope = LifetimeScope(dialog)

        def _on_finished() -> None:
            self._load_location = dialog.load_location()
            self._load_dialog = None
            scope.close()

        scope.connect(dialog.accepted, _on_accepted)
        scope.connect(dialog.finished, _on_finished)
        # Hold a reference so open()'s immediate return doesn't let the dialog be GC'd.
        self._load_dialog = dialog
        dialog.open()

    def _on_edit_clicked(self) -> None:
        dialog = EditSpectraDialog(self, self._ctrl, self._dialogs)
        self._edit_dialogs.open_named("edit_spectra", dialog)

    def _close_edit_dialog(self) -> None:
        if (dialog := self._edit_dialogs.get("edit_spectra")) is not None:
            dialog.reject()

    # --- dialogs ---------------------------------------------------------

    def _show_error(self, title: str, message: str) -> None:
        from qtpy.QtWidgets import QMessageBox

        QMessageBox.critical(self, title, message)

    def _show_io_error(self, action: str, filepath: str, exc: Exception) -> None:
        """Show a friendly message for a file I/O failure."""
        from .error_messages import friendly_io_message

        self._show_error(f"{action} failed", friendly_io_message(action, filepath, exc))

    # --- close path --------------------------------------------------------

    def force_exit_pending(self) -> bool:
        """Report whether explicit force left work that would block Qt destruction.

        Query on the Qt owner thread after the event loop ends. This does not
        pump events, wait, or terminate the process itself.
        """
        return self._force_close_selected and not self._drained()

    def _runners(self) -> tuple[BackgroundRunner, ...]:
        return tuple(
            runner
            for runner in (self._interactive_runner, self._search_runner)
            if runner is not None
        )

    def _drained(self) -> bool:
        return self._ctrl.search.active_token is None and all(
            runner.quiesce(timeout_ms=0) for runner in self._runners()
        )

    def _perform_close(self, event: QCloseEvent | None = None) -> None:
        if self._search_runner is not None:
            self._search_runner.stop_accepting()
        if self._drain_background():
            self._teardown(event)
        else:
            self._present_drain_timeout()

    def _drain_background(self) -> bool:
        deadline = QDeadlineTimer(self._close_timeout_ms)
        return (
            all(
                runner.quiesce(timeout_ms=deadline.remainingTime())
                for runner in self._runners()
            )
            and self._ctrl.search.active_token is None
        )

    def _present_drain_timeout(self) -> None:
        seconds = self._close_timeout_ms / 1000
        self._dialogs.destructive_confirm(
            self,
            DestructiveConfirmation(
                title="背景工作仍在執行",
                message=(
                    f"背景計算還沒完成，要再等 {seconds:g} 秒嗎？\n"
                    "強制關閉會立刻結束程式，還沒算完的結果會丟掉。"
                ),
                action_text="強制關閉",
                cancel_text="再等一下",
            ),
            on_decision=self._event_scope.callback(
                lambda force: self._on_drain_decision(force=force)
            ),
        )

    def _on_drain_decision(self, *, force: bool) -> None:
        # Let the presenter finish closing the modal before retry or teardown.
        self._force_close_selected = force
        callback = self._teardown if force else self._perform_close
        QTimer.singleShot(0, self._event_scope.callback(callback))

    def dispose(self) -> None:
        """Retire the window and interactive owner without waiting for workers."""
        if self._disposed:
            return
        self._shutting_down = True
        self._dispose_view()
        self._ctrl.interactive.dispose()
        self._disposed = True

    def _dispose_view(self) -> None:
        """Close scopes of resident views before Qt can delete their widgets."""
        self._close_edit_dialog()
        self._event_scope.close()
        self._release_spectrum_editors()
        self._picker_viewports.clear()
        self._twotone_views.clear()
        if self._analyze_panel is not None:
            self._analyze_panel.dispose()
            self._analyze_panel = None

    def _teardown(self, event: QCloseEvent | None = None) -> None:
        self.dispose()
        if event is None:
            self.close()
        else:
            super().closeEvent(event)

    def _freeze_editor_input(self) -> None:
        for picker in self._pickers.values():
            if isinstance(picker, FindPointsWidget):
                picker.stop_input()
        if self._analyze_panel is not None:
            self._analyze_panel.stop_input()
        central = self.centralWidget()
        if central is not None:
            central.setEnabled(False)
        for dialog in self.findChildren(QDialog):
            if dialog.isVisible():
                dialog.reject()

    def closeEvent(self, a0: QCloseEvent | None) -> None:
        """Resolve unsaved changes before freezing input and draining work."""
        if self._shutting_down:
            super().closeEvent(a0)
            return
        if a0 is not None:
            a0.ignore()
        if self._close_requested or self._session_commands.awaiting_decision:
            return
        if self._ctrl.has_unsaved_changes:
            self._session_commands.confirm_close(self._begin_close)
        else:
            self._begin_close(a0)

    def _begin_close(self, event: QCloseEvent | None = None) -> None:
        self._close_requested = True
        self._freeze_editor_input()
        self._interactive_runner.stop_accepting()
        self._ctrl.search.begin_close()
        if not self._drained():
            status = self.statusBar()
            if status is not None:
                status.showMessage("正在等待背景工作…")
        if self._ctrl.search.active_token is not None and (
            self._search_runner is None or self._search_runner.quiesce(timeout_ms=0)
        ):
            # A startup notification can request close before the accepted
            # search has submitted its worker. Let that command return first.
            QTimer.singleShot(0, self._event_scope.callback(self._perform_close))
        else:
            self._perform_close(event)
