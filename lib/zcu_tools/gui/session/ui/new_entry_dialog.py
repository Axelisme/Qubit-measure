"""NewEntryDialog — create one library entry from a persistent template."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import TYPE_CHECKING

from qtpy.QtWidgets import (
    QComboBox,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from zcu_tools.cfg_model import Template, TemplateDef
from zcu_tools.gui.expected_error import FailedPreconditionError, InvalidInputError
from zcu_tools.gui.lifetime import LifetimeScope
from zcu_tools.gui.session.aliases import scalar_alias_bindings
from zcu_tools.gui.session.library_entry import (
    LIBRARY_WRITE_ERRORS,
    LibraryEntryInvalid,
    LibraryKind,
    ModuleEntryForm,
    WaveformEntryForm,
    library_entry_kind,
    new_library_entry,
)
from zcu_tools.gui.widgets.form import FormEditor

if TYPE_CHECKING:
    from zcu_tools.gui.form import FormModel
    from zcu_tools.gui.session.arb_waveform import ArbWaveformKeys
    from zcu_tools.gui.session.context_control import ContextControlPort
    from zcu_tools.gui.widgets.dialog_presenter import DialogPresenter

logger = logging.getLogger(__name__)


class NewEntryDialog(QDialog):
    """Create a library entry from one persistent template, editing it first.

    Public child object names: the dialog itself is inspect.new_entry;
    inspect.new_entry.template is the QComboBox of templates, modules first
    and then waveforms, each shown as "<label>  (<kind>)" with the template
    id as item data; inspect.new_entry.name is the Name QLineEdit;
    inspect.new_entry.scroll is the QScrollArea holding the FormEditor of the
    selected template; inspect.new_entry.error is a QLabel shown only when no
    form can be built (for example, no entry is opened). The
    buttons are "Create" and "Cancel".

    Choosing a template reads one fixed capture from ctrl and builds a fresh
    entry form and FormEditor from it: fields hold the template's initial
    values, folds are the editor defaults and the scroll is at the top. The
    Name is the key the template suggests, such as Q1.pi_amp, with _2, _3, ...
    appended while a module or waveform has that name; it is blank when an alias
    in the suggestion is unset. Once the user types in the Name field, a
    template change keeps the typed Name. Nothing else is carried
    over between templates.

    Create writes the form's Spec at Name through ctrl.apply_library_change
    at that capture, then accepts the dialog with created set to (kind,
    name). An empty Name, a Name taken by any module or waveform, invalid
    form input or a rejected write is reported through dialog_presenter and
    writes nothing; the dialog stays open. The caller chooses the modality;
    InspectDialog opens it window-modal with open().
    """

    def __init__(
        self,
        ctrl: ContextControlPort,
        templates: Mapping[str, TemplateDef],
        *,
        arb_waveforms: ArbWaveformKeys,
        dialog_presenter: DialogPresenter,
        point: str | None = None,
        parent: QWidget | None = None,
    ) -> None:
        """Build the dialog and the form of the first template.

        point=None fixes template capture and Create to global documents;
        a label selects the focused point document set. Selection changes never redirect an
        already captured draft. ctrl supplies captures and the library write;
        templates is the
        persistent catalog by template id; arb_waveforms lists the arb asset
        names offered to arb data fields at each capture. Template placeholders
        bind to resolved targets of same-named aliases in that capture. Missing
        or unresolved aliases show a binding error and disable Create; choosing
        another template rebuilds the form. ctrl must provide a readable capture;
        FailedPreconditionError from read_context is shown in the dialog.
        Other capture and arb_waveforms provider failures
        propagate. dialog_presenter shows Create failures. A template whose
        module is not a persistent module or waveform Spec raises TypeError.
        """
        super().__init__(parent)
        self._ctrl = ctrl
        self._point = point
        self._templates = templates
        self._arb_waveforms = arb_waveforms
        self._presenter = dialog_presenter
        self._scope = LifetimeScope(self)
        self._editor_scope = LifetimeScope(self)
        self._scope.add_cleanup(self._detach_editor)
        self._entry: ModuleEntryForm | WaveformEntryForm | None = None
        self._editor: FormEditor[FormModel] | None = None
        # Set by the first keystroke in Name; programmatic setText never sets it.
        self._name_typed = False
        # (kind, name) of a successful Create; None until then.
        self.created: tuple[LibraryKind, str] | None = None
        self.setObjectName("inspect.new_entry")
        self.setWindowTitle("Create ModuleLibrary entry")
        self.resize(520, 560)

        layout = QVBoxLayout(self)
        form = QFormLayout()
        self._template_combo = QComboBox()
        self._template_combo.setObjectName("inspect.new_entry.template")
        kinds = {
            template_id: library_entry_kind(definition.module)
            for template_id, definition in templates.items()
        }
        for family in ("module", "waveform"):
            for template_id, definition in templates.items():
                if kinds[template_id] == family:
                    self._template_combo.addItem(
                        f"{definition.label}  ({family})", userData=template_id
                    )
        form.addRow("Template:", self._template_combo)
        self._name_edit = QLineEdit()
        self._name_edit.setObjectName("inspect.new_entry.name")
        form.addRow("Name:", self._name_edit)
        layout.addLayout(form)

        self._error = QLabel()
        self._error.setObjectName("inspect.new_entry.error")
        self._error.setWordWrap(True)
        self._error.hide()
        layout.addWidget(self._error)
        self._scroll = QScrollArea()
        self._scroll.setObjectName("inspect.new_entry.scroll")
        self._scroll.setWidgetResizable(True)
        layout.addWidget(self._scroll, stretch=1)

        buttons = QHBoxLayout()
        buttons.addStretch()
        self._create_btn = QPushButton("Create")
        cancel_btn = QPushButton("Cancel")
        buttons.addWidget(self._create_btn)
        buttons.addWidget(cancel_btn)
        layout.addLayout(buttons)

        self._scope.connect(self._name_edit.textEdited, self._on_name_typed)
        self._scope.connect(
            self._template_combo.currentIndexChanged, self._on_template_changed
        )
        self._scope.connect(self._create_btn.clicked, self._on_create)
        self._scope.connect(cancel_btn.clicked, lambda: self.reject())
        self._load_template()

    def _on_name_typed(self, _text: str) -> None:
        self._name_typed = True

    def _on_template_changed(self, _index: int) -> None:
        self._load_template()

    def _load_template(self) -> None:
        """Replace the form with a fresh one for the selected template."""
        self._detach_editor()
        self._entry = None
        if not self._name_typed:
            self._name_edit.clear()
        template_id = self._template_combo.currentData()
        if not isinstance(template_id, str):
            self._show_error("No templates are available.")
            return
        try:
            parameters = self._ctrl.read_context(point=self._point)
        except FailedPreconditionError as exc:
            self._show_error(str(exc))
            return
        try:
            bindings = scalar_alias_bindings(
                parameters.resolved_aliases(),
                self._templates[template_id].placeholder_names(),
                missing_message=lambda missing: (
                    f"template 需要綁定 {'、'.join(f'{{{name}}}' for name in sorted(missing))}，"
                    "請先在 Aliases 設定同名 alias"
                ),
            )
        except InvalidInputError as exc:
            self._show_error(str(exc))
            return
        entry = new_library_entry(
            parameters,
            Template(template_id, bindings=bindings),
            self._templates,
            arb_names=self._arb_waveforms.list_data_keys(),
        )
        editor = FormEditor(entry.state, entry.env)
        # setWidget deletes the previous form, so folds and scroll start fresh.
        self._scroll.setWidget(editor)
        self._entry = entry
        self._editor = editor
        self._editor_scope.add_cleanup(editor.detach)
        self._error.hide()
        self._create_btn.setEnabled(True)
        if not self._name_typed:
            self._name_edit.setText(self._suggest_name(entry))

    def _show_error(self, message: str) -> None:
        self._scroll.setWidget(QWidget())
        self._error.setText(message)
        self._error.show()
        self._create_btn.setEnabled(False)

    def done(self, a0: int) -> None:
        """Retire input before accepted/rejected observers can run."""
        self._scope.close()
        super().done(a0)

    def _detach_editor(self) -> None:
        self._editor_scope.close()
        self._editor_scope = LifetimeScope(self)
        self._editor = None

    @staticmethod
    def _suggest_name(entry: ModuleEntryForm | WaveformEntryForm) -> str:
        """Return default_name, suffixed _2, _3, ... while that name is taken."""
        base = entry.default_name
        if not base:
            return ""
        library = entry.parameters.library
        taken = (*library.module_keys(), *library.waveform_keys())
        name = base
        suffix = 2
        while name in taken:
            name = f"{base}_{suffix}"
            suffix += 1
        return name

    def _on_create(self) -> None:
        entry, editor = self._entry, self._editor
        if entry is None or editor is None:
            return
        name = self._name_edit.text().strip()
        if not name:
            self._presenter.warning(
                self, "Invalid name", "Entry name must not be empty."
            )
            return
        library = entry.parameters.library
        for kind, keys in (
            ("module", library.module_keys()),
            ("waveform", library.waveform_keys()),
        ):
            if name in keys:
                self._presenter.warning(
                    self, "Create failed", f"A {kind} named {name!r} already exists."
                )
                return
        try:
            local_errors = editor.local_parse_errors()
            if local_errors is not None:
                raise LibraryEntryInvalid(entry.kind, local_errors)
            self._ctrl.apply_library_change(entry.parameters, entry.put(name))
        except LIBRARY_WRITE_ERRORS as exc:
            logger.info("Library entry create failed: %s", exc)
            self._presenter.warning(self, "Create failed", str(exc))
            return
        self.created = (entry.kind, name)
        self.accept()


__all__ = ["NewEntryDialog"]
