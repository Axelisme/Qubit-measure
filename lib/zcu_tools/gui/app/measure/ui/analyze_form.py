from __future__ import annotations

import dataclasses
from typing import Any, get_type_hints

from pydantic import ValidationError

# tolerated: QtPy exports the selected binding Signal dynamically.
from qtpy.QtCore import Signal  # pyright: ignore[reportPrivateImportUsage]
from qtpy.QtWidgets import (
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from zcu_tools.gui.widgets import error_colour, secondary_colour, set_foreground
from zcu_tools.gui.widgets.form.value_widgets import (
    connect_committed_value_widget,
    make_value_widget,
    read_value_widget,
    write_value_widget,
)
from zcu_tools.gui.widgets.selectable_text import make_label_selectable

from ..adapter.analyze_params import (
    AnalyzeField,
    reconstruct_params,
    resolve_field_info,
)


def _shown(field: AnalyzeField, value: object) -> object:
    """Return the name shown for a choice, or any other value unchanged."""
    if field.choices is None or field.choice_labels is None:
        return value
    return field.choice_labels[field.choices.index(value)]


class AnalyzeFormWidget(QWidget):
    """Edit dataclass parameters without publishing invalid input.

    ``params_changed`` carries a valid dataclass instance on committed edits.
    ``validity_changed`` carries a bool on every committed edit, including invalid
    input, so hosts can refresh action gates without reusing the last valid params.
    Hydration does not emit either signal. A declared unit follows its input, and
    the name and input carry the declared description as their tooltip. Invalid
    text stays editable; its reason appears below the fields and leads that tooltip.
    """

    params_changed: Signal = Signal(object)
    validity_changed: Signal = Signal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._params_cls: type[Any] | None = None
        self._fields: tuple[AnalyzeField, ...] = ()
        self._labels: dict[str, QLabel] = {}
        self._widgets: dict[str, QWidget] = {}
        self._hydrating = False

        # 13 px single-column aligned ledger per spec.
        font = self.font()
        font.setPixelSize(13)
        self.setFont(font)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self._form = QFormLayout()
        self._form.setContentsMargins(0, 0, 0, 0)
        self._form.setSpacing(4)
        self._form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.DontWrapRows)
        layout.addLayout(self._form)
        self._error_hint = QLabel()
        self._error_hint.setObjectName("analysisParameterError")
        self._error_hint.setWordWrap(True)
        make_label_selectable(self._error_hint)
        self._error_hint.hide()
        layout.addWidget(self._error_hint)
        self._empty_hint = QLabel("This analysis has no parameters.")
        self._empty_hint.setObjectName("analysisNoParameters")
        set_foreground(self._empty_hint, secondary_colour(self))
        self._empty_hint.setWordWrap(True)
        self._empty_hint.setVisible(False)
        layout.addWidget(self._empty_hint)

    def sync(self, params_instance: object | None) -> None:
        """Clear, rebuild, or hydrate the form to match ``params_instance``."""
        if params_instance is None:
            self.clear()
            self._params_cls = type(None)
            self._empty_hint.setVisible(True)
            return
        if not dataclasses.is_dataclass(params_instance) or isinstance(
            params_instance, type
        ):
            raise TypeError("AnalyzeFormWidget.sync expects a dataclass instance")

        if type(params_instance) is self._params_cls:
            self.populate_values(params_instance)
            return

        self.clear()
        self._params_cls = type(params_instance)
        hints = get_type_hints(self._params_cls, include_extras=True)
        self._fields = tuple(
            resolve_field_info(field, hints)
            for field in dataclasses.fields(params_instance)
        )
        self._empty_hint.setVisible(not self._fields)

        for field in self._fields:
            widget = make_value_widget(
                field.bare_type,
                _shown(field, getattr(params_instance, field.name)),
                field.choice_labels or field.choices,
                editable=True,
                decimals=field.decimals,
                optional=field.optional,
            )
            if field.optional and isinstance(widget, QLineEdit):
                # Qt validators suppress editingFinished for partial text such as
                # '-'. The form parser must receive it to show errors on commit.
                widget.setValidator(None)
            self._add_row(field, widget)
            self._connect_widget(widget)

        # Refresh the parent's cached form size even while its pane is hidden.
        self.updateGeometry()

    def _add_row(self, field: AnalyzeField, widget: QWidget) -> None:
        """Lay out the name, the input, and the unit if one is declared."""
        label = QLabel(field.label + ":")
        label.setBuddy(widget)
        self._labels[field.name] = label
        self._widgets[field.name] = widget
        self._set_tooltip(field)
        if field.unit is None:
            self._form.addRow(label, widget)
            return
        unit = QLabel(field.unit)
        # Spare width belongs to the input.
        unit.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Preferred)
        row = QHBoxLayout()
        row.setSpacing(4)
        row.addWidget(widget)
        row.addWidget(unit)
        self._form.addRow(label, row)

    def _set_tooltip(self, field: AnalyzeField, error: str = "") -> None:
        """Show the error, then the description, on the field's name and input."""
        tooltip = "\n\n".join(filter(None, (error, field.description)))
        for part in (self._labels[field.name], self._widgets[field.name]):
            part.setToolTip(tooltip)

    def clear(self) -> None:
        """Remove every field and reset the form's dataclass contract."""
        while self._form.rowCount():
            self._form.removeRow(0)
        self._labels.clear()
        self._widgets.clear()
        self._fields = ()
        self._params_cls = None
        self._error_hint.clear()
        self._error_hint.hide()
        # Without a parameter contract the form makes no claim about parameters.
        self._empty_hint.setVisible(False)

    def show_unavailable(self, reason: str) -> None:
        """Replace the fields with why this analysis has no options to edit."""
        self.clear()
        self._show_errors(reason)
        # As in sync, a hidden pane would otherwise keep its previous height.
        self.updateGeometry()

    def read_params(self) -> object:
        """Parse current text, refresh errors, and return a dataclass instance.

        Only blank optional text means None. Nonblank unparseable text is retained
        and raises ValueError with a field-labelled reason; no params are returned.
        Constructor constraints also raise ValueError. Each appears below the fields
        as one line; a constraint on one field also leads that field's tooltip.
        An unpopulated form raises RuntimeError. Reading emits neither signal.
        """
        if self._params_cls is None:
            raise RuntimeError("Analyze form has not been populated")

        raw: dict[str, Any] = {}
        errors: list[str] = []
        for field in self._fields:
            widget = self._widgets[field.name]
            error = ""
            try:
                raw[field.name] = self._read_widget_value(widget, field)
            except (ValueError, TypeError):
                error = (
                    f"{field.label}: Enter a valid {field.bare_type.__name__} number."
                )
                errors.append(error)
            self._set_tooltip(field, error)
        message = "\n".join(errors)
        self._show_errors(message)
        if errors:
            raise ValueError(message)
        try:
            return reconstruct_params(self._params_cls, raw)
        except ValidationError as exc:
            self._show_errors("\n".join(self._mark_rejected_fields(exc)))
            raise
        except ValueError as exc:
            self._show_errors(str(exc))
            raise

    def _show_errors(self, message: str) -> None:
        """Show the message below the fields, or hide that line when it is empty."""
        self._error_hint.setText(message)
        set_foreground(self._error_hint, error_colour(self))
        self._error_hint.setVisible(bool(message))

    def _mark_rejected_fields(self, error: ValidationError) -> list[str]:
        """Put each reason in its field's tooltip and return one line per reason."""
        fields = {field.name: field for field in self._fields}
        lines: list[str] = []
        for item in error.errors():
            line = item["msg"].removeprefix("Value error, ")
            # A constraint across fields has no location and names no field.
            if item["loc"]:
                field = fields[str(item["loc"][0])]
                line = f"{field.label}: {line}"
                self._set_tooltip(field, line)
            lines.append(line)
        return lines

    def populate_values(self, instance: object) -> None:
        """Restore widget values from a dataclass instance of the same type."""
        if self._params_cls is None:
            raise RuntimeError("Analyze form has not been populated")
        if type(instance) is not self._params_cls:
            raise TypeError("Analyze params instance type does not match current form")

        self._hydrating = True
        try:
            for field in self._fields:
                write_value_widget(
                    self._widgets[field.name],
                    _shown(field, getattr(instance, field.name)),
                )
        finally:
            self._hydrating = False
        self.read_params()

    def is_valid(self) -> bool:
        """Return whether the current fields parse, refreshing visible errors."""
        if self._params_cls is None:
            return False
        try:
            self.read_params()
        # tolerated: User dataclass constructors may raise any error; project it as an invalid form.
        except Exception:  # noqa: BLE001
            return False
        return True

    def has_params(self) -> bool:
        """Return whether a dataclass form is built, independently of validity.

        Invalid edits keep the form populated. False means no parameter contract
        has been installed, not that the current text failed to parse.
        """
        return self._params_cls is not None

    def _connect_widget(self, widget: QWidget) -> None:
        connect_committed_value_widget(widget, self._emit_params_changed)

    def _emit_params_changed(self, *_: object) -> None:
        if self._hydrating:
            return
        try:
            params = self.read_params()
        except ValueError:
            self.validity_changed.emit(False)
            return
        self.params_changed.emit(params)
        self.validity_changed.emit(True)

    def _read_widget_value(self, widget: QWidget, field: AnalyzeField) -> Any:
        if field.choices is not None and isinstance(widget, QComboBox):
            current = widget.currentText()
            for choice in field.choices:
                if str(_shown(field, choice)) == current:
                    return choice
            raise RuntimeError(f"Unknown analyze param choice: {current!r}")
        if field.optional and isinstance(widget, QLineEdit):
            txt = widget.text().strip()
            if txt == "":
                return None
            return field.bare_type(txt)
        return read_value_widget(widget, field.bare_type, fallback=None)
