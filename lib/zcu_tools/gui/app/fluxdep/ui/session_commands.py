"""Fluxdep session dialogs and their Open, Save and close continuations."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from qtpy.QtCore import Qt
from qtpy.QtWidgets import QDialog, QFileDialog, QMainWindow, QMessageBox

from zcu_tools.gui.app.analysis_project import default_output_name
from zcu_tools.gui.app.fluxdep.controller import Controller
from zcu_tools.gui.expected_error import FailedPreconditionError
from zcu_tools.gui.lifetime import LifetimeScope
from zcu_tools.gui.widgets.dialog_presenter import (
    DestructiveConfirmation,
    DialogPresenter,
)

logger = logging.getLogger(__name__)


class SessionCommands:
    """Own the file chooser and the unsaved and overwrite decisions for Fluxdep."""

    def __init__(
        self,
        parent: QMainWindow,
        ctrl: Controller,
        *,
        dialogs: DialogPresenter,
        scope: LifetimeScope,
        show_io_error: Callable[[str, str, Exception], None],
    ) -> None:
        """Bind UI decisions to the controller's owner thread and the window lifetime.

        parent owns the dialogs and displays the saved path. dialogs presents
        overwrite confirmations. scope retires the callbacks when the window
        closes. show_io_error presents an action, path and exception; a failed
        file command never runs its continuation.
        """
        self._parent = parent
        self._ctrl = ctrl
        self._dialogs = dialogs
        self._scope = scope
        self._show_io_error = show_io_error
        self._session_dialog: QDialog | None = None
        self._confirming_replace = False

    @property
    def awaiting_decision(self) -> bool:
        """Report a pending session confirmation or file choice on the owner."""
        return self._session_dialog is not None or self._confirming_replace

    def confirm_close(self, close: Callable[[], None]) -> None:
        """For unsaved work, call close only after a successful Save or Don't save."""
        self._confirm_unsaved("Close", close)

    def open(self) -> None:
        """Ask when needed, then choose a v3 file to replace the current work."""
        if self._ctrl.has_unsaved_changes:
            self._confirm_unsaved(
                "Open",
                self._choose_open_path,
                discard=lambda: self._choose_session_path("Open", self._open_path),
            )
        else:
            self._choose_open_path()

    def _choose_open_path(self) -> None:
        self._choose_session_path("Open", self._confirm_open_path)

    def _confirm_open_path(self, filepath: str) -> None:
        # A running Search can publish a fit while the file chooser is open.
        if self._ctrl.has_unsaved_changes:
            self._confirm_unsaved("Open", lambda: self._open_path(filepath))
        else:
            self._open_path(filepath)

    def _open_path(self, filepath: str) -> None:
        try:
            self._ctrl.open_session(filepath)
        except (OSError, ValueError) as exc:
            logger.exception("open session failed")
            self._show_io_error("Open", filepath, exc)

    def save(self) -> None:
        """Choose a v3 destination; write only on acceptance and after overwrite consent."""
        self._choose_save_path()

    def _choose_save_path(self, saved: Callable[[], None] | None = None) -> None:
        self._choose_session_path("Save", lambda path: self._save_path(path, saved))

    def _confirm_unsaved(
        self,
        action: Literal["Open", "Close"],
        proceed: Callable[[], None],
        *,
        discard: Callable[[], None] | None = None,
    ) -> None:
        box = QMessageBox(self._parent)
        box.setWindowTitle("Unsaved changes")
        box.setIcon(QMessageBox.Icon.Warning)
        next_action = "opening another file" if action == "Open" else "closing"
        box.setText(
            f"Save changes to the current Fluxdep session before {next_action}?"
        )
        save = box.addButton("Save", QMessageBox.ButtonRole.AcceptRole)
        skip = box.addButton("Don't save", QMessageBox.ButtonRole.DestructiveRole)
        cancel = box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
        if save is None or skip is None or cancel is None:
            raise RuntimeError("Qt did not create the session confirmation buttons")
        if self._ctrl.interactive.computing():
            save.setEnabled(False)
            box.setInformativeText(
                "Cancel and wait for Sample to finish before saving."
            )
        box.setDefaultButton(cancel)
        box.setEscapeButton(cancel)

        def finished(_result: int) -> None:
            chosen = box.clickedButton()
            if chosen is save:
                self._choose_save_path(proceed)
            elif chosen is skip:
                (discard if discard is not None else proceed)()

        self._open_session_dialog(box, finished)

    def _choose_session_path(
        self, action: Literal["Open", "Save"], selected: Callable[[str], None]
    ) -> None:
        saving = action == "Save"
        dialog = QFileDialog(self._parent, f"{action} Fluxdep session")
        dialog.setOption(QFileDialog.Option.DontUseNativeDialog)
        dialog.setOption(QFileDialog.Option.DontConfirmOverwrite)
        dialog.setNameFilters(["HDF5 (*.hdf5 *.h5)", "All files (*)"])
        dialog.setAcceptMode(
            QFileDialog.AcceptMode.AcceptSave
            if saving
            else QFileDialog.AcceptMode.AcceptOpen
        )
        dialog.setFileMode(
            QFileDialog.FileMode.AnyFile
            if saving
            else QFileDialog.FileMode.ExistingFile
        )
        if previous := self._ctrl.session_path:
            dialog.setDirectory(str(Path(previous).parent))
            dialog.selectFile(Path(previous).name)
        elif saving:
            source = next(iter(self._ctrl.state.spectrums), "")
            if name := default_output_name(source, "_fluxdep.hdf5"):
                dialog.selectFile(name)

        def finished(result: int) -> None:
            if result == QDialog.DialogCode.Accepted:
                (path,) = dialog.selectedFiles()
                selected(path)

        self._open_session_dialog(dialog, finished)

    def _open_session_dialog(
        self, dialog: QDialog, on_finished: Callable[[int], None]
    ) -> None:
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        scope = LifetimeScope(dialog)
        self._scope.add_cleanup(scope.close)

        def finished(result: int) -> None:
            self._session_dialog = None
            scope.close()
            on_finished(result)

        scope.connect(dialog.finished, finished)
        self._session_dialog = dialog
        dialog.open()

    def _save_path(
        self,
        filepath: str,
        on_saved: Callable[[], None] | None,
        *,
        replace: bool = False,
    ) -> None:
        try:
            saved = self._ctrl.save_session(filepath, replace=replace)
        except FileExistsError:
            self._confirming_replace = True

            def replace_decision(*, confirmed: bool) -> None:
                self._confirming_replace = False
                if confirmed:
                    self._save_path(filepath, on_saved, replace=True)

            self._dialogs.destructive_confirm(
                self._parent,
                DestructiveConfirmation(
                    title="Replace session?",
                    message=f"Replace the existing file?\n{filepath}",
                    action_text="Replace",
                ),
                on_decision=self._scope.callback(
                    lambda confirmed: replace_decision(confirmed=confirmed)
                ),
            )
        except (OSError, ValueError, FailedPreconditionError) as exc:
            logger.exception("save session failed")
            self._show_io_error("Save", filepath, exc)
        else:
            if (status := self._parent.statusBar()) is not None:
                status.showMessage(f"Saved {saved}")
            if on_saved is not None:
                on_saved()
