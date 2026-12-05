from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from qtpy.QtCore import QEvent, QObject, Qt
from qtpy.QtWidgets import (
    QDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from zcu_tools.gui.expected_error import ExpectedError
from zcu_tools.gui.form import FormErrors, FormInputRejected, FormModel, WriteRejected
from zcu_tools.gui.lifetime import LifetimeScope
from zcu_tools.gui.widgets import error_colour, secondary_colour
from zcu_tools.gui.widgets.form import FormEditor, FormHostCommands
from zcu_tools.gui.widgets.module_metadata import ModuleMetadataBlock
from zcu_tools.gui.widgets.selectable_text import make_label_selectable

from ._presentation import display_unit
from .foregrounds import ThemedForegrounds
from .items import ModuleWriteback, ParameterWriteback

if TYPE_CHECKING:
    from zcu_tools.cfg_model import ModuleMetadata
    from zcu_tools.gui.app.measure.controller import Controller
    from zcu_tools.gui.session.library_entry import ModuleEntryForm

    from .contracts import WritebackValues
    from .control import WritebackPane

logger = logging.getLogger(__name__)


class WritebackEditDialogs:
    """Own transient writeback editors for one pane without owning its draft.

    The parent owns Qt lifetime; ctrl admits all writes for tab_id and pane.
    Module dialogs are reused until finished and discard their local copy on cancel.
    """

    def __init__(
        self, parent: QWidget, ctrl: Controller, tab_id: str, pane: WritebackPane
    ) -> None:
        self._parent = parent
        self._ctrl = ctrl
        self._tab_id = tab_id
        self._pane: WritebackPane = pane
        self._module_dialogs: dict[str, QDialog] = {}
        self._scope = LifetimeScope(parent)
        self._dialogs: set[_EditDialog] = set()
        self._scope.add_cleanup(self._close_dialogs)

    def close(self) -> None:
        """Retire every open editor without committing pending input."""
        self._scope.close()

    def _track(self, dialog: _EditDialog) -> None:
        self._dialogs.add(dialog)
        dialog.scope.add_cleanup(lambda: self._dialogs.discard(dialog))

    def _close_dialogs(self) -> None:
        for dialog in tuple(self._dialogs):
            dialog.detach()

    def open_module_ids(self) -> tuple[str, ...]:
        """Return stable item IDs whose module editors still hold local input."""
        return tuple(self._module_dialogs)

    def edit_value(
        self,
        item: ParameterWriteback,
        values: WritebackValues,
        refresh: Callable[[], None],
    ) -> None:
        """Open a transactional scalar editor using captured preview facts.

        A successful pane-qualified write updates the persistent item and calls
        refresh. Validation and controller refusals stay in the open dialog.
        """

        def save(name: str, value: Any) -> None:
            self._ctrl.writeback_control.set_writeback_item_for_pane(
                self._tab_id,
                self._pane,
                item.session_id,
                target_name=name,
                proposed_value=value,
            )
            item.target_name = name
            item.proposed_value = value
            refresh()

        dialog = _ValueDialog(self._parent, item, values, save)
        self._track(dialog)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.open()

    def _edit_module_form(
        self, session_id: str, edit: Callable[[ModuleEntryForm], None]
    ) -> None:
        """Re-admit a write or option command and translate only expected refusals."""
        try:
            form = self._ctrl.writeback_control.get_writeback_item_form_for_pane(
                self._tab_id, self._pane, session_id
            )
            edit(form)
        except ExpectedError as exc:
            raise WriteRejected(str(exc)) from exc

    def edit_module(
        self,
        item: ModuleWriteback,
        refresh: Callable[[bool], None],
    ) -> None:
        """Edit a detached copy; Save admits input installation, then a rename.

        Cancel leaves the shared draft untouched. If a synchronous handler changes
        admission between install and rename, input stays installed; the inline
        error leaves the dialog open so Save can retry the rename.
        """
        try:
            form = self._ctrl.writeback_control.get_writeback_item_form_for_pane(
                self._tab_id, self._pane, item.session_id
            )
        except Exception as exc:
            logger.exception(
                "failed to resolve writeback draft item %s", item.session_id
            )
            _show_module_refusal(self._parent, item, str(exc))
            return
        existing = self._module_dialogs.get(item.session_id)
        if existing is not None:
            existing.raise_()
            existing.activateWindow()
            return

        copy = form.detached_copy()

        def install_draft(form: ModuleEntryForm) -> None:
            form.state.install_input(copy.state.input)
            form.replace_metadata(copy.metadata())

        def save(name: str) -> None:
            self._edit_module_form(item.session_id, install_draft)
            if name != item.target_name:
                self._ctrl.writeback_control.set_writeback_item_for_pane(
                    self._tab_id, self._pane, item.session_id, target_name=name
                )
                item.target_name = name

        def preview() -> WritebackValues:
            return self._ctrl.writeback_control.get_writeback_values_for_pane(
                self._tab_id, self._pane, session_id=item.session_id
            )[item.session_id]

        editor = FormEditor(
            copy.state,
            copy.env,
            commands=FormHostCommands(
                write=lambda batch: copy.state.write(batch, copy.env),
                select=lambda path, selection: copy.state.select(
                    path, selection, copy.env
                ),
                run_command=lambda path, name: copy.state.run_command(
                    path, name, copy.env
                ),
            ),
        )
        dialog = _ModuleDialog(self._parent, item, editor, copy, save)
        self._track(dialog)

        def refresh_preview(*_: object) -> None:
            valid = editor.errors() is None and not isinstance(
                copy.result(), FormErrors
            )
            values = None if isinstance(form.result(), FormErrors) else preview()
            dialog.refresh_feedback(
                values, copy.spec().model_dump(mode="python") if valid else None
            )

        scope = LifetimeScope(dialog)
        scope.add_cleanup(editor.detach)
        scope.connect(editor.errors_changed, refresh_preview)
        scope.add_cleanup(copy.state.subscribe(scope.callback(refresh_preview)))
        scope.add_cleanup(copy.subscribe_metadata(scope.callback(refresh_preview)))
        self._module_dialogs[item.session_id] = dialog

        def on_finished(*_: object) -> None:
            # Ignore late/duplicate finished delivery after this editor was removed.
            if self._module_dialogs.get(item.session_id) is not dialog:
                return
            scope.close()
            self._module_dialogs.pop(item.session_id)
            if not self._scope.closed:
                refresh(not isinstance(form.result(), FormErrors))

        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.scope.add_cleanup(on_finished)
        refresh_preview()
        dialog.adjustSize()
        dialog.open()


class _EditDialog(QDialog):
    """Shared palette-aware text feedback for the two draft editors."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.scope = LifetimeScope(self)
        self.foregrounds = ThemedForegrounds(self)
        # A styled parent does not propagate its explicit palette to Qt windows.
        self._palette_owner = parent
        self.setPalette(parent.palette())
        self.scope.install_event_filter(parent, self._on_palette_event)

    def detach(self) -> None:
        """Release input without committing a name or value during owner retirement."""
        active = not self.scope.closed
        self.scope.close()
        if active:
            self.hide()

    def done(self, a0: int) -> None:
        """Retire signals, filters and form borrows before dialog completion."""
        self.scope.close()
        super().done(a0)

    def _on_palette_event(self, a0: QObject | None, a1: QEvent | None) -> bool:
        if (
            a0 is self._palette_owner
            and a1 is not None
            and a1.type() == QEvent.Type.PaletteChange
        ):
            self.setPalette(self._palette_owner.palette())
        return False

    def changeEvent(self, a0: QEvent | None) -> None:
        super().changeEvent(a0)
        if a0 is not None and a0.type() == QEvent.Type.PaletteChange:
            self.foregrounds.refresh()

    def context_label(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setTextFormat(Qt.TextFormat.PlainText)
        label.setWordWrap(True)
        make_label_selectable(label)
        return label


@dataclass(frozen=True)
class ModuleChange:
    """One changed JSON-like leaf, formatted for library comparison views.

    path is a field/key/index path with dotted keys quoted in brackets.
    current and proposed are display strings (full numeric precision); an
    absent leaf is shown as an em dash.
    """

    path: str
    current: str
    proposed: str

    def text(self) -> str:
        """Return the shared dialog/ledger change line."""
        return f"{self.path}  {self.current} → {self.proposed}"


def _module_leaves(
    value: object, path: tuple[str, ...] = ()
) -> dict[tuple[str, ...], object]:
    if isinstance(value, dict) and value:
        leaves: dict[tuple[str, ...], object] = {}
        for key, child in value.items():
            leaves.update(_module_leaves(child, (*path, str(key))))
        return leaves
    if isinstance(value, (list, tuple)) and value:
        leaves = {}
        for index, child in enumerate(value):
            leaves.update(_module_leaves(child, (*path, str(index))))
        return leaves
    return {path: value}


def _module_path(path: tuple[str, ...]) -> str:
    text = ""
    for segment in path:
        if "." in segment:
            text += f"[{json.dumps(segment, ensure_ascii=False)}]"
        elif text:
            text += f".{segment}"
        else:
            text = segment
    return text


def module_changes(current: object, proposed: object) -> list[ModuleChange]:
    """Compare JSON-like library entry previews by leaf, in sorted path order.

    Paths use dots except for keys that themselves contain dots. Empty containers
    are leaves; additions/removals display an em dash. Equal values are omitted,
    but JSON booleans are distinct from numbers.
    A missing library entry (current=None) is reported by the caller separately.
    No preview lookup, draft mutation, or unit conversion occurs here.
    """
    before = {} if current is None else _module_leaves(current)
    after = _module_leaves(proposed)
    changes: list[ModuleChange] = []
    for path in sorted(before.keys() | after.keys()):
        if (
            path in before
            and path in after
            and isinstance(before[path], bool) == isinstance(after[path], bool)
            and before[path] == after[path]
        ):
            continue
        changes.append(
            ModuleChange(
                _module_path(path),
                repr(before[path]) if path in before else "—",
                repr(after[path]) if path in after else "—",
            )
        )
    return sorted(changes, key=lambda change: change.path)


def _bounded_lines(lines: list[str], limit: int) -> str:
    shown = lines[:limit]
    if len(lines) > limit:
        shown.append(f"… and {len(lines) - limit} more")
    return "\n".join(shown)


def _show_module_refusal(parent: QWidget, item: ModuleWriteback, message: str) -> None:
    dialog = _EditDialog(parent)
    dialog.setWindowTitle(f"Edit module — {item.target_name}")
    dialog.setMinimumWidth(520)
    layout = QVBoxLayout(dialog)
    layout.addWidget(dialog.context_label(item.description))
    error = dialog.context_label(message)
    error.setObjectName("writebackEditError")
    dialog.foregrounds.set(error, error_colour)
    layout.addWidget(error)
    buttons = QHBoxLayout()
    buttons.addStretch(1)
    done = QPushButton("Done")
    dialog.scope.connect(done.clicked, lambda: dialog.accept())
    buttons.addWidget(done)
    layout.addLayout(buttons)
    dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    dialog.open()


class _ModuleDialog(_EditDialog):
    def __init__(
        self,
        parent: QWidget,
        item: ModuleWriteback,
        editor: FormEditor[FormModel],
        draft: ModuleEntryForm,
        save: Callable[[str], None],
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Edit module — {item.target_name}")
        self.setMinimumSize(520, 420)
        self._item = item
        self._editor = editor
        self._save = save
        self._save_error = ""
        layout = QVBoxLayout(self)
        layout.setSpacing(8)
        layout.addWidget(self.context_label(item.description))
        self._path = self.context_label("")
        self.foregrounds.set(self._path, secondary_colour)
        layout.addWidget(self._path)
        name_row = QFormLayout()
        name_row.setFieldGrowthPolicy(
            QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow
        )
        self._name = QLineEdit(item.target_name)
        self._name.setObjectName("writebackApplyAs")
        name_row.addRow("Apply as", self._name)
        layout.addLayout(name_row)
        self._changes_group = QGroupBox()
        changes_layout = QVBoxLayout(self._changes_group)
        self._changes_title = QLabel("Changes from library")
        font = self._changes_title.font()
        font.setBold(True)
        self._changes_title.setFont(font)
        changes_layout.addWidget(self._changes_title)
        self._changes = self.context_label("")
        self._changes.setObjectName("writebackModuleChanges")
        changes_layout.addWidget(self._changes)
        layout.addWidget(self._changes_group)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(editor)
        layout.addWidget(scroll, stretch=1)

        def replace_metadata(metadata: ModuleMetadata) -> None:
            draft.replace_metadata(metadata)

        metadata = ModuleMetadataBlock(self, replace_metadata)
        metadata.show_entry(item.target_name, draft.metadata())

        def close_metadata() -> None:
            metadata.close()

        self.scope.add_cleanup(close_metadata)
        layout.addWidget(metadata)
        self._error = self.context_label("")
        self._error.setObjectName("writebackEditError")
        self.foregrounds.set(self._error, error_colour)
        layout.addWidget(self._error)
        self._add_actions(layout)
        self.scope.connect(self._name.textChanged, self._refresh_errors)
        self.scope.connect(editor.errors_changed, self._refresh_errors)

    def _add_actions(self, layout: QVBoxLayout) -> None:
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel = QPushButton("Cancel")
        cancel.setAutoDefault(False)
        self.scope.connect(cancel.clicked, lambda: self.reject())
        buttons.addWidget(cancel)
        self._save_button = QPushButton("Save")
        # Enter finishes a field, not the dialog, like the shared FormEditor.
        self._save_button.setAutoDefault(False)
        self.scope.connect(self._save_button.clicked, self._commit)
        buttons.addWidget(self._save_button)
        layout.addLayout(buttons)

    def detach(self) -> None:
        """Reject the local copy when its ledger retires."""
        self.reject()

    def _commit(self) -> None:
        try:
            name = _require_target_name(self._name.text())
            self._save(name)
        except (ExpectedError, WriteRejected, FormInputRejected) as exc:
            self._save_error = str(exc)
            self._refresh_errors()
            return
        self.accept()

    def refresh_feedback(
        self, values: WritebackValues | None, proposed: object | None
    ) -> None:
        """Show unavailable previews until the shared draft has a valid result."""
        path = (
            "Unavailable while the shared configuration is invalid"
            if values is None
            else values.actual_path
        )
        self._path.setText(f"Writes to library  {path}")
        if values is None or proposed is None:
            self._changes_title.setText("Changes from library")
            self._changes.setText("Unavailable while the configuration is invalid")
            self._changes.setToolTip("")
        else:
            changes = module_changes(values.current, proposed)
            self._changes_title.setText(f"Changes from library ({len(changes)})")
            lines = [change.text() for change in changes]
            if values.current is None:
                text = "New library entry"
            elif lines:
                text = _bounded_lines(lines, 8)
            else:
                text = "No changes"
            self._changes.setText(text)
            self._changes.setToolTip("\n".join(lines))
        self._refresh_errors()

    def _refresh_errors(self) -> None:
        errors = self._editor.errors()
        lines = (
            []
            if errors is None
            else [
                f"{'.'.join(map(str, path)) or 'Configuration'}: {message}"
                for path, message in errors.messages.items()
            ]
        )
        text = _bounded_lines(lines, 5)
        if not self._name.text().strip():
            text = "\n".join(filter(None, [text, "Apply-as name must not be empty"]))
        self._save_button.setEnabled(not text)
        if self._save_error:
            text = "\n".join(filter(None, [self._save_error, text]))
        self._error.setText(text)
        self._error.setToolTip("\n".join(lines))
        self._error.setVisible(bool(text))


class _ValueDialog(_EditDialog):
    def __init__(
        self,
        parent: QWidget,
        item: ParameterWriteback,
        values: WritebackValues,
        save: Callable[[str, Any], None],
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Edit value — {item.target_name}")
        self.setMinimumWidth(420)
        self.resize(520, self.sizeHint().height())
        self._item = item
        self._unit = values.unit
        unit = display_unit(values.unit)
        self._save = save
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        layout.addWidget(self.context_label(item.description))
        path = self.context_label(f"Writes to  {values.actual_path}")
        self.foregrounds.set(path, secondary_colour)
        layout.addWidget(path)
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        current = "—" if values.current is None else str(values.current)
        if values.current is not None and unit:
            current += f" {unit}"
        current_label = self.context_label(current)
        current_label.setObjectName("writebackCurrentReadonly")
        self.foregrounds.set(current_label, secondary_colour)
        form.addRow("Current", current_label)
        self._value = QLineEdit(str(item.proposed_value), self)
        self._value.setObjectName("writebackValue")
        proposal = QHBoxLayout()
        proposal.addWidget(self._value, stretch=1)
        if unit:
            proposal.addWidget(QLabel(unit))
        form.addRow("Proposed", proposal)
        if item.stderr is not None:
            stderr = format(item.stderr, ".6g")
            if unit:
                stderr += f" {unit}"
            stderr_label = self.context_label(f"± {stderr} (fit stderr)")
            self.foregrounds.set(stderr_label, secondary_colour)
            form.addRow("", stderr_label)
        self._name = QLineEdit(item.target_name, self)
        self._name.setObjectName("writebackApplyAs")
        form.addRow("Apply as", self._name)
        layout.addLayout(form)
        self._error = self.context_label("")
        self._error.setObjectName("writebackEditError")
        self.foregrounds.set(self._error, error_colour)
        layout.addWidget(self._error)
        self._add_actions(layout)
        self.scope.connect(self._name.textChanged, self._validate)
        self.scope.connect(self._value.textChanged, self._validate)
        self._validate()

    def _add_actions(self, layout: QVBoxLayout) -> None:
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel = QPushButton("Cancel")
        cancel.setAutoDefault(False)
        self.scope.connect(cancel.clicked, lambda: self.reject())
        self._save_button = QPushButton("Save")
        self._save_button.setDefault(True)
        self.scope.connect(self._save_button.clicked, self._commit)
        buttons.addWidget(cancel)
        buttons.addWidget(self._save_button)
        layout.addLayout(buttons)

    def _parsed(self) -> tuple[str, Any]:
        name = _require_target_name(self._name.text())
        text = self._value.text()
        original = self._item.proposed_value
        if (
            isinstance(original, (int, float, complex))
            and not isinstance(original, bool)
            and self._unit
            and text.rstrip().endswith(self._unit)
        ):
            number = text.rstrip()[: -len(self._unit)]
            if number and (number[-1].isdigit() or number[-1].isspace()):
                text = number.rstrip()
        return name, _coerce_scalar_input(text, original)

    def _show_error(self, text: str) -> None:
        self._error.setText(text)
        self._error.setVisible(bool(text))

    def _validate(self) -> None:
        try:
            self._parsed()
        except ValueError as exc:
            self._show_error(str(exc))
            self._save_button.setEnabled(False)
        else:
            self._show_error("")
            self._save_button.setEnabled(True)

    def _commit(self) -> None:
        try:
            name, value = self._parsed()
            self._save(name, value)
        except Exception as exc:
            logger.exception("failed to edit writeback value %s", self._item.session_id)
            self._show_error(str(exc))
            return
        self.accept()


def is_scalar_value(value: object) -> bool:
    """Return whether value can be hand-edited in the scalar value dialog.

    True for bool, int, float, complex, str and None; False for containers and
    other objects, which the writeback view presents as read-only values.
    """
    return value is None or isinstance(value, (bool, int, float, complex, str))


def _require_target_name(text: str) -> str:
    """Validate an apply-destination name before editing the draft."""
    name = text.strip()
    if not name:
        raise ValueError("Apply-as name must not be empty")
    return name


def _parse_bool(text: str) -> bool:
    lowered = text.strip().lower()
    if lowered in {"true", "1", "yes", "on"}:
        return True
    if lowered in {"false", "0", "no", "off"}:
        return False
    raise ValueError("Enter true or false")


# bool precedes int because bool is an int subclass.
_SCALAR_PARSERS: dict[type, tuple[Callable[[str], object], str]] = {
    bool: (_parse_bool, "Enter true or false"),
    int: (int, "Enter an integer"),
    complex: (complex, "Enter a complex number, e.g. 1+2j"),
    float: (float, "Enter a number, e.g. 6012.35"),
}


def _coerce_scalar_input(text: str, original: object) -> object:
    for kind, (parse, message) in _SCALAR_PARSERS.items():
        if isinstance(original, kind):
            try:
                return parse(text.strip())
            except ValueError as exc:
                raise ValueError(message) from exc
    return text
